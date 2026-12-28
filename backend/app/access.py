"""Access code and usage limits, so a public link can't drain the Groq / Azure quotas.

The browser sends the code once (POST /api/access) and gets a cookie. Cookies are also sent with
WebSockets and <audio src>, so the same check covers every route. Counters live in memory, like
the sessions: they reset when the backend restarts.
"""

import hashlib
import hmac
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request
from starlette.requests import HTTPConnection

from .config import Settings

COOKIE = "babelogue_access"


class RateLimiter:
    """At most `limit` hits per `window_s` seconds for each key."""

    def __init__(self, limit: int, window_s: float):
        self.limit = limit
        self.window_s = window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def _recent(self, key: str) -> deque[float]:
        now = time.monotonic()
        if len(self._hits) > 1000:  # forget visitors who left
            for k in [k for k, h in self._hits.items() if not h or now - h[-1] > self.window_s]:
                del self._hits[k]
        hits = self._hits[key]
        while hits and now - hits[0] > self.window_s:
            hits.popleft()
        return hits

    def blocked(self, key: str) -> bool:
        return len(self._recent(key)) >= self.limit

    def allow(self, key: str) -> bool:
        """Count one hit; False (and not counted) if the limit is reached."""
        hits = self._recent(key)
        if len(hits) >= self.limit:
            return False
        hits.append(time.monotonic())
        return True


class DailyBudget:
    """A total shared by all visitors, reset at midnight UTC."""

    def __init__(self, limit: float):
        self.limit = limit
        self._day = ""
        self._used = 0.0

    def spend(self, amount: float) -> bool:
        today = time.strftime("%Y-%m-%d", time.gmtime())
        if today != self._day:
            self._day, self._used = today, 0.0
        if self._used + amount > self.limit:
            return False
        self._used += amount
        return True


class AccessControl:
    def __init__(self, settings: Settings):
        if settings.require_access_code and not settings.access_code:
            raise RuntimeError("ACCESS_CODE is not set: refusing to start a public server without it")
        self._code = settings.access_code
        # Changing the code changes the cookie value, which signs everyone out.
        self._cookie = hmac.new(self._code.encode(), b"babelogue-access", hashlib.sha256).hexdigest()

        self.wrong_codes = RateLimiter(10, 600)  # per visitor
        self.new_sessions = RateLimiter(settings.max_new_sessions_per_hour, 3600)  # per visitor
        self.check_ins = RateLimiter(20, 600)  # per visitor
        self.tts_requests = RateLimiter(30, 60)  # per visitor
        self.chunks = RateLimiter(40, 60)  # per session; the mic sends 20 per minute
        self.texts = RateLimiter(20, 60)  # per session
        self.daily_audio_s = DailyBudget(settings.daily_audio_minutes * 60)
        self.daily_text_chars = DailyBudget(settings.daily_text_chars)
        self.daily_tts_chars = DailyBudget(settings.daily_tts_chars)

    @property
    def required(self) -> bool:
        return bool(self._code)

    def granted(self, conn: HTTPConnection) -> bool:
        """True if this request or WebSocket carries a valid cookie (or no code is configured)."""
        return not self.required or hmac.compare_digest(conn.cookies.get(COOKIE, "").encode(), self._cookie.encode())

    def code_matches(self, code: str) -> bool:
        return hmac.compare_digest(code.strip().encode(), self._code.encode())

    @property
    def cookie_value(self) -> str:
        return self._cookie


def visitor(conn: HTTPConnection) -> str:
    """Visitor's address. Cloudflare sets CF-Connecting-IP and overwrites any value sent by the client."""
    return conn.headers.get("cf-connecting-ip") or (conn.client.host if conn.client else "unknown")


def access_of(conn: HTTPConnection) -> AccessControl:
    return conn.app.state.access


def require_access(request: Request) -> None:
    """Dependency for the REST routes."""
    if not access_of(request).granted(request):
        raise HTTPException(401, "access code required")


def check_rate(limiter: RateLimiter, key: str) -> None:
    if not limiter.allow(key):
        raise HTTPException(429, "too many requests, please try again later")

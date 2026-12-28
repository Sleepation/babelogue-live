"""REST /api/access: exchange the access code for a cookie."""

from fastapi import APIRouter, HTTPException, Request, Response

from ..access import COOKIE, access_of, visitor
from ..schemas import AccessIn, AccessStatus

router = APIRouter(prefix="/api/access", tags=["access"])


@router.get("", response_model=AccessStatus)
async def status(request: Request):
    return AccessStatus(granted=access_of(request).granted(request))


@router.post("", response_model=AccessStatus)
async def enter_code(request: Request, response: Response, body: AccessIn):
    access = access_of(request)
    if not access.required:
        return AccessStatus(granted=True)
    who = visitor(request)
    if access.wrong_codes.blocked(who):
        raise HTTPException(429, "too many wrong codes, please try again in 10 minutes")
    if not access.code_matches(body.code):
        access.wrong_codes.allow(who)
        raise HTTPException(401, "wrong access code")
    response.set_cookie(COOKIE, access.cookie_value, max_age=30 * 24 * 3600, httponly=True, samesite="lax",
                        secure=request.url.hostname not in ("localhost", "127.0.0.1"))  # http only in local dev
    return AccessStatus(granted=True)

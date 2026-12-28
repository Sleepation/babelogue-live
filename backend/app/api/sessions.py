"""REST: create/end a session, voice check-in, transcript log."""

import uuid
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request, UploadFile #API router for managing sessions, participants, and transcripts in a FastAPI application. It provides endpoints for creating and ending sessions, checking in participants with voice samples, and retrieving the transcript log of finalized utterances.
#Router handles http requests related to sessions, participants, and transcripts. It provides endpoints for creating and ending sessions, checking in participants with voice samples, and retrieving the transcript log of finalized utterances.

from ..access import access_of, check_rate, visitor
from ..schemas import Participant, SessionCreated, Utterance
from ..services.audio_service import AudioServiceError
from ..services.audio_utils import decode_any, fit_duration, to_wav_bytes
from ..session import Session, SessionManager, TooManySessions

router = APIRouter(prefix="/api/sessions", tags=["sessions"])

MAX_UPLOAD_BYTES = 2_000_000  # a 10 s check-in .wav is about 320 KB
CHECKIN_SECONDS = 5.0  # the recording is padded/trimmed to exactly this length


def manager(request: Request) -> SessionManager:
    return request.app.state.sessions


#Gets session id from a Request
def get_session(request: Request, session_id: str) -> Session:
    session = manager(request).get(session_id)
    if session is None:
        raise HTTPException(404, "session not found")
    return session

#Posts the Request to create a session and returns the session id
@router.post("", response_model=SessionCreated)
async def create_session(request: Request):
    check_rate(access_of(request).new_sessions, visitor(request))
    try:
        session = await manager(request).create()
    except TooManySessions:
        raise HTTPException(503, "the demo is busy, please try again in a few minutes")
    except AudioServiceError as e:
        raise HTTPException(502, str(e))
    return SessionCreated(session_id=session.id)

# Deletes the session with the given session id
@router.delete("/{session_id}")
async def end_session(request: Request, session_id: str):
    if not await manager(request).end(session_id):
        raise HTTPException(404, "session not found")
    return {"session_id": session_id, "status": "ended"}

# Adds a participant to the session with the given session id, name, language, and audio file. The audio file is decoded and registered with the GPU audio service for speaker identification. The participant is assigned a color slot and their voice sample is saved on disk.
@router.post("/{session_id}/participants", response_model=Participant)
async def check_in(
    request: Request,
    session_id: str,
    name: str = Form(..., min_length=1, max_length=40),
    language: str = Form(..., min_length=2, max_length=10),
    audio_file: UploadFile = ...,
):
    """Voice check-in: ~5 s voice sample + preferred language. Assigns the participant a color slot."""
    check_rate(access_of(request).check_ins, visitor(request))
    session = get_session(request, session_id)
    slot = session.free_slot()
    if slot is None:
        raise HTTPException(409, "session is full (max 4 participants)")

    rate = session.services.settings.sample_rate
    raw = await audio_file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "recording is too large")
    try:
        audio = decode_any(raw, rate)
    except Exception as e:
        raise HTTPException(400, f"could not decode audio: {e}")

    participant = Participant(id=f"p{slot}-{uuid.uuid4().hex[:6]}", name=name, language=language, slot=slot)
    sample = fit_duration(audio, rate, CHECKIN_SECONDS)
    # Register the voice with the GPU audio service: it stores the voice embedding so the
    # mic chunks can be matched to this person (speaker_id = participant.id).
    try:
        await session.services.audio.register_speaker(session.conversation_id, participant.id, sample)
    except AudioServiceError as e:
        raise HTTPException(422, f"voice calibration failed: {e}")
    # The saving is not needed anywhere else. Therefore, the saving can be removed for privacy concerns in the long term. Mostly used for debugging and testing.
    # save_voice_sample(session, participant, raw, audio_file.filename, to_wav_bytes(sample, rate)) 
    await session.add_participant(participant)
    return participant


def save_voice_sample(session: Session, p: Participant, raw: bytes, filename: str | None, wav: bytes) -> None:
    """Keep the check-in recording on disk: voice_samples/<session>/<participant>.<ext> (as uploaded)
    and <participant>.wav (16 kHz mono, exactly 5 s: the format the speaker-ID model expects)."""
    folder = session.services.settings.voice_samples_dir / session.id
    folder.mkdir(parents=True, exist_ok=True)
    ext = Path(filename or "").suffix.lower() or ".bin"
    if ext != ".wav":  # don't overwrite the normalized WAV with the upload
        (folder / f"{p.id}{ext}").write_bytes(raw)
    (folder / f"{p.id}.wav").write_bytes(wav)


# Remove a participant from the session.
@router.delete("/{session_id}/participants/{participant_id}")
async def remove_participant(request: Request, session_id: str, participant_id: str):
    await get_session(request, session_id).remove_participant(participant_id)
    return {"participant_id": participant_id, "status": "removed"}

# Get the transcript of finalized utterances for the session.
@router.get("/{session_id}/transcript", response_model=list[Utterance])
async def transcript(request: Request, session_id: str):
    """Full conversation history (finalized messages only)."""
    session = get_session(request, session_id)
    return [u for u in session.utterances.values() if u.status == "final"]

"""WebSocket /ws/{session_id}: WAV chunks up (binary, see coordinator.py), chat events down (JSON). See schemas.py."""

import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import TypeAdapter, ValidationError

from ..access import access_of
from ..coordinator import ChunkError
from ..schemas import ClientMessage, ErrorOut, FlushIn, SpeakerReassignIn, TextMessageIn

router = APIRouter()
log = logging.getLogger(__name__)
_client_message = TypeAdapter(ClientMessage)


@router.websocket("/ws/{session_id}")
async def session_socket(ws: WebSocket, session_id: str):
    access = access_of(ws)
    if not access.granted(ws):
        await ws.accept()  # accept first, for the same reason as below
        await ws.close(code=4401, reason="access code required")
        return
    session = ws.app.state.sessions.get(session_id)
    if session is None:
        # Accept first: a close before accepting reaches the browser as a plain 403/1006,
        # and the page couldn't tell "session gone (backend restarted)" from a network blip.
        await ws.accept()
        await ws.close(code=4404, reason="session not found")
        return

    await ws.accept()

    settings = session.services.settings
    total = sum(len(s.clients) for s in ws.app.state.sessions.sessions.values())
    if len(session.clients) >= settings.max_ws_per_session or total >= settings.max_ws_total:
        await ws.close(code=4429, reason="too many connections")
        return
    session.clients.add(ws)

    session.clients.add(ws)
    await ws.send_text(session.state().model_dump_json())
    try:
        while True:
            frame = await ws.receive()
            if frame["type"] == "websocket.disconnect":
                break
            if (data := frame.get("bytes")) is not None:
                try:
                    if not access.chunks.allow(session.id):
                        raise ChunkError("too much audio at once, please slow down")
                    if not access.daily_audio_s.spend(settings.hop_seconds):  # new audio per chunk
                        raise ChunkError("the daily speech limit is reached, please come back tomorrow")
                    session.coordinator.handle(data)
                    session.touch()
                except ChunkError as e:
                    await ws.send_text(ErrorOut(message=str(e)).model_dump_json())
            elif (text := frame.get("text")) is not None:
                try:
                    msg = _client_message.validate_json(text)
                except ValidationError as e:
                    await ws.send_text(ErrorOut(message=f"bad message: {e.errors()[0]['msg']}").model_dump_json())
                    continue
                if isinstance(msg, TextMessageIn):
                    if not access.texts.allow(session.id) or not access.daily_text_chars.spend(len(msg.text)):
                        await ws.send_text(ErrorOut(message="message limit reached, please try again later").model_dump_json())
                        continue
                    session.touch()
                    await session.add_text_message(msg.participant_id, msg.text)
                elif isinstance(msg, SpeakerReassignIn):
                    await session.reassign(msg.utterance_id, msg.participant_id)
                elif isinstance(msg, FlushIn):
                    session.coordinator.mic_stopped()
    except WebSocketDisconnect:
        pass
    finally:
        session.clients.discard(ws)

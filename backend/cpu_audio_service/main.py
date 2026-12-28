"""CPU version of the audio processing service. Same API as the GPU service (API_PCGPU.md).

    chunk ─▶ Silero VAD (where is speech?) ─▶ split where the speaker changes
          ─▶ ECAPA-TDNN voice embedding ─▶ closest registered participant, or "unknown"

Made for people taking turns: overlapping voices are NOT separated (see `streams` in process()).
Everything lives in RAM: run a single worker.

    uvicorn main:app --port 8001
"""

import base64
import io
import os
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from math import gcd

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from silero_vad import get_speech_timestamps, load_silero_vad
from speechbrain.lobes.features import Fbank
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN

RATE = 16_000
THREADS = int(os.getenv("CPU_THREADS", "6"))
# Minimum cosine similarity to accept a speaker. Lower = fewer "unknown", but more mix-ups.
THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.25"))
MAX_CHUNK_S = 10.0
MIN_SEGMENT_S = 0.6  # shorter segments are too short to recognise: "unknown"
WINDOW_S, HOP_S = 1.5, 0.5  # sliding window used to find a speaker change inside continuous speech
MIN_TURN_WINDOWS = 2  # a new speaker must win this many windows in a row


# ---------- models ----------

class Models:
    def __init__(self):
        path = hf_hub_download("speechbrain/spkrec-ecapa-voxceleb", "embedding_model.ckpt")
        self.ecapa = ECAPA_TDNN(80, lin_neurons=192, channels=[1024, 1024, 1024, 1024, 3072],
                                kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1], attention_channels=128)
        self.ecapa.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.ecapa.eval()
        self.fbank = Fbank(n_mels=80)
        self.vad = load_silero_vad(onnx=True)

    def speech_regions(self, audio: np.ndarray) -> list[tuple[int, int]]:
        found = get_speech_timestamps(torch.from_numpy(audio), self.vad, sampling_rate=RATE,
                                      min_silence_duration_ms=300, speech_pad_ms=100)
        return [(t["start"], t["end"]) for t in found]

    @torch.inference_mode()
    def embed(self, clips: list[np.ndarray]) -> np.ndarray:
        """Equal-length clips -> one normalised 192-d voice embedding per row."""
        feats = self.fbank(torch.from_numpy(np.stack(clips)))
        e = self.ecapa(feats - feats.mean(dim=1, keepdim=True)).squeeze(1)
        return torch.nn.functional.normalize(e, dim=-1).numpy()


def use_fast_cores() -> None:
    """Windows may move background programs to the slow power-saving cores (about 4x slower here)."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("version", wintypes.ULONG), ("control", wintypes.ULONG), ("state", wintypes.ULONG)]

    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = PowerThrottling(1, 1, 0)
    k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))


models: Models | None = None
lock = threading.Lock()  # one inference at a time
conversations: dict[str, dict[str, np.ndarray]] = {}  # conversation id -> speaker id -> embedding


@asynccontextmanager
async def lifespan(app: FastAPI):
    global models
    use_fast_cores()
    torch.set_num_threads(THREADS)
    models = Models()
    models.embed([np.zeros(RATE, dtype=np.float32)])  # warm-up
    yield
    conversations.clear()


app = FastAPI(title="Babelogue audio service (CPU)", lifespan=lifespan)


# ---------- audio ----------

def read_audio(file: UploadFile) -> np.ndarray:
    try:
        audio, rate = sf.read(io.BytesIO(file.file.read()), dtype="float32", always_2d=True)
    except Exception as e:
        raise HTTPException(400, f"could not decode audio: {e}")
    audio = audio.mean(axis=1)
    if rate != RATE:
        g = gcd(rate, RATE)
        audio = resample_poly(audio, RATE // g, rate // g)
    return np.ascontiguousarray(audio, dtype=np.float32)


def wav_base64(audio: np.ndarray) -> str:
    buf = io.BytesIO()
    sf.write(buf, np.clip(audio, -1.0, 1.0), RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


# ---------- speaker identification ----------

def identify(clip: np.ndarray, ids: list[str], voices: np.ndarray) -> tuple[str, float | None]:
    if not ids or len(clip) < MIN_SEGMENT_S * RATE:
        return "unknown", None
    sims = voices @ models.embed([clip])[0]
    best = int(sims.argmax())
    return (ids[best] if sims[best] >= THRESHOLD else "unknown"), float(sims[best])


def split_turns(audio: np.ndarray, start: int, end: int, voices: np.ndarray) -> list[tuple[int, int]]:
    """Cut a speech region where one participant takes over from another without a pause."""
    win, hop = int(WINDOW_S * RATE), int(HOP_S * RATE)
    if len(voices) < 2 or end - start < win + MIN_TURN_WINDOWS * hop:
        return [(start, end)]
    at = list(range(start, end - win + 1, hop))
    sims = models.embed([audio[i:i + win] for i in at]) @ voices.T
    best = [int(s.argmax()) if s.max() >= THRESHOLD else -1 for s in sims]  # -1 = not sure

    cuts, current, i = [], None, 0
    while i < len(best):
        j = i
        while j < len(best) and best[j] == best[i]:
            j += 1
        if best[i] != -1 and j - i >= MIN_TURN_WINDOWS:
            if current is not None and best[i] != current:
                cuts.append(at[i] + win // 2 - hop // 2)  # between the centres of the two windows
            current = best[i]
        i = j
    edges = [start, *cuts, end]
    return list(zip(edges, edges[1:]))


def process(audio: np.ndarray, speakers: dict[str, np.ndarray]) -> list[dict]:
    ids = list(speakers)
    voices = np.stack([speakers[i] for i in ids]) if ids else np.zeros((0, 192), dtype=np.float32)
    # One stream = the microphone as it is. To support overlapping voices, run a separation
    # model here and return one array per voice; the rest of the pipeline stays the same.
    streams = [audio]
    segments = []
    for index, stream in enumerate(streams):
        for r0, r1 in models.speech_regions(stream):
            for s0, s1 in split_turns(stream, r0, r1, voices):
                speaker, similarity = identify(stream[s0:s1], ids, voices)
                segments.append({
                    "segment_id": str(uuid.uuid4()),
                    "speaker_id": speaker,
                    "similarity": similarity,
                    "start": s0 / RATE,
                    "end": s1 / RATE,
                    "duration": (s1 - s0) / RATE,
                    "stream_index": index,
                    "source": "vad",
                    "sample_rate": RATE,
                    "audio_format": "wav",
                    "audio_wav_base64": wav_base64(stream[s0:s1]),
                })
    return segments


# ---------- API (plain `def`: FastAPI runs these in threads, so /health stays responsive) ----------

def get_conversation(conversation_id: str) -> dict[str, np.ndarray]:
    if conversation_id not in conversations:
        raise HTTPException(404, "conversation not found")
    return conversations[conversation_id]


@app.get("/")
def root():
    return {"service": "Babelogue audio service (CPU)", "status": "running"}


@app.get("/health")
def health():
    return {"status": "ready", "models_loaded": models is not None, "gpu_available": False, "gpu_name": None,
            "active_conversations": len(conversations)}


@app.post("/conversations")
def create_conversation():
    cid = str(uuid.uuid4())
    conversations[cid] = {}
    return {"conversation_id": cid, "status": "created"}


@app.delete("/conversations/{conversation_id}")
def end_conversation(conversation_id: str):
    get_conversation(conversation_id)
    conversations.pop(conversation_id, None)
    return {"conversation_id": conversation_id, "status": "ended"}


@app.post("/conversations/{conversation_id}/speakers")
def register_speaker(conversation_id: str, speaker_id: str = Form(..., min_length=1, max_length=100),
                     audio_file: UploadFile = File(...)):
    speakers = get_conversation(conversation_id)
    audio = read_audio(audio_file)
    duration = len(audio) / RATE
    if not 4.5 <= duration <= 5.5:
        raise HTTPException(400, f"recording must last 4.5 to 5.5 seconds (got {duration:.1f})")
    with lock:
        regions = models.speech_regions(audio)
        speech = sum(b - a for a, b in regions) / RATE
        if speech < 3.0:
            raise HTTPException(400, f"at least 3 seconds of speech are needed (heard {speech:.1f})")
        speakers[speaker_id] = models.embed([np.concatenate([audio[a:b] for a, b in regions])])[0]
    return {"conversation_id": conversation_id, "speaker_id": speaker_id, "status": "registered",
            "recording_duration": duration, "speech_duration": speech}


@app.post("/conversations/{conversation_id}/chunks")
@app.post("/conversations/{conversation_id}/identify", include_in_schema=False)
@app.post("/conversations/{conversation_id}/separate", include_in_schema=False)
def process_chunk(conversation_id: str, audio_file: UploadFile = File(...)):
    speakers = get_conversation(conversation_id)
    audio = read_audio(audio_file)
    duration = len(audio) / RATE
    if duration > MAX_CHUNK_S:
        raise HTTPException(400, f"chunk is too long ({duration:.1f} s, maximum {MAX_CHUNK_S:.0f})")
    with lock:
        segments = process(audio, dict(speakers))
    return {"conversation_id": conversation_id, "chunk_duration": duration,
            "segment_count": len(segments), "segments": segments}

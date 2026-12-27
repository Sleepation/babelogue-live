## Inspiration

Translation apps work well when two people pass a phone back and forth. A real group conversation is messier: four friends at a table, two languages, everyone talking in turn, and no one wants to wait for a button press. We wanted something like Google Translate for a live group chat. You put one device in the middle of the table and everyone reads the conversation in their own language as it happens.

We also wanted it to help people *learn* each other's language, not just get by. So every message can be read aloud in the speaker's original words or in your own language.

## What it does

Babelogue is a real-time translator for up to **four people sharing one microphone**.

1. **Voice check-in:** each person records a short voice sample and picks their preferred language. They get their own color (red, blue, yellow or green) and their own chat box on the screen.
2. **Live speech:** while someone talks, a "speaking…" bubble appears in their color.
3. **Speaker identification by voice, not by language:** Babelogue tells apart two people who speak the *same* language by matching their voice against the check-in samples.
4. **Transcription and translation:** when the speaker pauses, the speech is transcribed, its language is detected automatically, and it's translated into every participant's language in a single request.
5. **Personal chat boxes:** each person's box shows the whole conversation translated into their language, colored by who said what. The boxes can be dragged, layered, and rotated on mobile so people around a table can each read theirs.
6. **Listen to any message:** clicking a message plays it with text-to-speech, either the original or the translation, which turns the conversation into a language lesson.
7. **Transcript log and typing fallback:** the full history is kept, and anyone can type a message when the room is too noisy to speak.

## How we built it

- **Frontend: React, TypeScript, Vite and Tailwind CSS.** The browser captures the microphone through an AudioWorklet, resamples it to 16 kHz mono, and cuts it into overlapping 5-second WAV chunks (a new one every 3 seconds) so no word falls between two chunks. The chunks stream over a WebSocket, and chat events come back the same way.
- **Backend: Python and FastAPI.** A coordinator receives the chunks, stitches each mic session onto one continuous timeline, and runs the pipeline:
  - **GPU audio service** (on an RTX 3060, reached privately over Tailscale): voice activity detection, speech separation, and speaker identification by comparing ECAPA-TDNN voice embeddings against the check-in samples.
  - **Utterance builder:** merges the overlapping chunk results into one bubble per speaker, removes the duplicates that overlap creates, and closes a bubble once its speaker goes quiet.
  - **Groq Whisper (large-v3-turbo):** speech-to-text and language detection.
  - **Azure AI Translator:** one request per message covers every target language, and each distinct language is translated only once.
  - **Azure AI Speech:** text-to-speech on click, proxied and cached by the backend so the keys never reach the browser.
- **Deployment:** Docker Compose with an nginx gateway, published through a Cloudflare Tunnel. The WebSocket and REST contract is defined once in Python (Pydantic) and mirrored in TypeScript, so the frontend and backend could be built in parallel.

## Challenges we ran into

- **Speaker identification on a shared mic is hard.** Recognising a speaker from a clean check-in recording worked well (similarity scores of 0.70 to 0.78 against a threshold of 0.40). Real conversation is noisier, though. After separation, live speech often scored below the threshold, and unrecognised segments were being dropped entirely. Tracking this down meant replaying recorded sessions through the GPU piece by piece until we could show that the audio was intact and the speech was there, and that the loss happened in the separation and matching step.
- **Overlapping chunks.** Sending 5-second windows every 3 seconds means every word arrives twice. We had to merge results across chunks, avoid duplicate bubbles, and let a recognised speaker take over a bubble that started as "unknown".
- **The latency budget.** Our target was under 5 seconds from speaking to the translated message appearing. That ruled out translating partial speech and pushed us to Groq for fast transcription, with one translation call per message.
- **Browser audio.** Getting clean 16 kHz mono WAV out of the browser meant writing our own AudioWorklet, resampler and WAV encoder, and keeping chunks in order while they're encoded off the audio thread.
- **Integration across three machines.** The frontend, the API server and the GPU box all run separately. Sessions live in memory, so a backend restart left open pages reconnecting to sessions that no longer existed. We added a dedicated close code so the page can recover on its own.

## Accomplishments that we're proud of

- A complete pipeline from microphone to translated chat: browser, then GPU speaker identification, then Groq transcription, then Azure translation, then back to every person's chat box.
- The GPU correctly splits a clip with two people speaking back to back and labels each one, in about one second per chunk.
- Chunks process on the GPU in 0.5 to 1 second, leaving most of the 5-second budget for transcription and translation.
- A single-screen UI built for one shared device: colored, draggable and rotatable chat boxes, light and dark themes, and a mobile layout.
- A clean shared contract between frontend and backend that let us work in parallel and integrate quickly.

## What we learned

- Speaker identification works well on clean samples, but real rooms are a different problem. Separation, background noise and microphone distance all change the voice embedding. We should have tested with live recordings much earlier instead of check-in samples.
- Define the interface first. Writing the WebSocket message schema before any feature let the frontend, backend and GPU work move independently.
- Overlapping windows are a simple trick for streaming audio, but they move the complexity into reconciling the results.
- Measure each stage separately. Replaying saved audio through each service on its own is what finally told us where speech was getting lost.

## What's next for Babelogue

- **More robust speaker identification:** skip separation when only one person is talking, keep unrecognised speech as "unknown" instead of dropping it, and let people fix a misattributed bubble with one tap.
- **Live partial transcripts,** so the "speaking…" bubble fills in word by word.
- **Simultaneous speakers,** using the stretch-goal separation models (Multi-Decoder DPRNN / SepTDA) for overlapping speech.
- **Language-learning mode:** word-by-word highlighting while text-to-speech plays, and a saved vocabulary from past conversations.
- **Production readiness:** session authentication, rate limits, and persistent sessions that survive a server restart.

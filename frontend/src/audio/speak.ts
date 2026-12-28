// Reads a message aloud with Azure TTS (through the backend). One message at a time.
import { ttsUrl } from '../api/protocol'

let current: HTMLAudioElement | null = null

/** Resolves when playback ends or is replaced by another message; rejects if it can't play. */
export function speak(text: string, language: string): Promise<void> {
  current?.pause()
  const audio = new Audio(ttsUrl(text, language))
  current = audio
  return new Promise((resolve, reject) => {
    audio.onended = audio.onpause = () => resolve()
    audio.onerror = () => reject(new Error("Couldn't play the audio. Try again in a moment."))
    audio.play().catch((e: Error) => (e.name === 'AbortError' ? resolve() : reject(e)))
  })
}

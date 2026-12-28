import { useEffect, useState, type FormEvent, type ReactNode } from 'react'
import { enterCode, hasAccess } from '../api/rest'

type State = 'checking' | 'locked' | 'open' | 'offline'

/** Code from a shared link (?code=...), removed from the address bar once read. */
function takeCodeFromUrl(): string | null {
  const url = new URL(location.href)
  const code = url.searchParams.get('code')
  if (code !== null) {
    url.searchParams.delete('code')
    history.replaceState(null, '', url)
  }
  return code
}

// Outside React so StrictMode's double-run of effects doesn't lose the code
const linkCode = takeCodeFromUrl()

/** Shows the app only once the backend has accepted the access code. Styles: .modal (index.css). */
export function AccessGate({ children }: { children: ReactNode }) {
  const [state, setState] = useState<State>('checking')
  const [code, setCode] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    const check = async () => {
      if (await hasAccess()) return setState('open')
      if (linkCode) {
        try {
          await enterCode(linkCode)
          return setState('open')
        } catch (e) {
          setError((e as Error).message)
        }
      }
      setState('locked')
    }
    check().catch(() => setState('offline'))
  }, [])

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await enterCode(code)
      setState('open')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  if (state === 'open') return children
  if (state === 'checking') return <div className="screen-shell" />
  return (
    <div className="screen-shell items-center justify-center p-4">
      <form className="modal" onSubmit={submit}>
        <h1 className="text-2xl font-bold">Babelogue</h1>
        <p className="text-sm text-app-muted">Live conversation translator for up to four people sharing one microphone.</p>
        {state === 'offline' ? (
          <>
            <p className="text-sm">The demo is offline right now. Please try again later.</p>
            <button type="button" className="modal-button modal-button-primary" onClick={() => location.reload()}>
              Try again
            </button>
          </>
        ) : (
          <>
            <input
              className="modal-select"
              value={code}
              onChange={(e) => setCode(e.target.value)}
              placeholder="Access code"
              aria-label="Access code"
              autoCapitalize="none"
              autoComplete="off"
              autoFocus
            />
            <p className="min-h-5 text-sm" role="alert">{error}</p>
            <button type="submit" className="modal-button modal-button-primary" disabled={busy || !code.trim()}>
              {busy ? 'Checking…' : 'Enter'}
            </button>
          </>
        )}
      </form>
    </div>
  )
}

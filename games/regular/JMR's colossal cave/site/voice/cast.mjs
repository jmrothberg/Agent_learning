// Voice, delivery speed and playback pitch, adapted from browser_adventure.
export const cast = {
  guide: ['bf_emma', 0.97, 1.04],
  bird: ['bf_alice', 1.08, 1.16],
  snake: ['af_heart', 0.89, 0.92],
  troll: ['am_onyx', 0.94, 0.89],
  dragon: ['am_fenrir', 0.85, 0.80],
  bear: ['bm_lewis', 0.87, 0.86],
  dwarf: ['bm_george', 0.99, 1],
}
let worker,
  loading,
  serial = 0
const pending = new Map()
function request(kind, args = {}) {
  return new Promise((resolve, reject) => {
    const id = ++serial
    pending.set(id, { resolve, reject })
    worker.postMessage({ kind, id, ...args })
  })
}
export function warmVoices() {
  if (!loading) {
    worker = new Worker(
      new URL('./kokoro_tts_worker.mjs', import.meta.url),
      { type: 'module' },
    )
    worker.onmessage = ({ data: d }) => {
      const job = pending.get(d.id)
      if (!job || d.type !== 'result') return
      pending.delete(d.id)
      if (d.ok) job.resolve(d.audio)
      else job.reject(new Error(d.error || 'Speech interrupted'))
    }
    worker.onerror = (e) => {
      for (const j of pending.values()) j.reject(Error(e.message))
      pending.clear()
      loading = null
    }
    loading = request('load').catch((e) => {
      worker.terminate()
      loading = null
      throw e
    })
  }
  return loading
}
export async function synthesize(role, text) {
  const [voice, speed, pitch] = cast[role]
  if (location.hostname === '127.0.0.1' && location.port === '18777') {
    const result = await fetch('/voice', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({voice,speed,text})
    })
    if (!result.ok) throw Error('Kokoro MLX unavailable (' + result.status + ')')
    return {blob:await result.blob(), pitch}
  }
  await warmVoices()
  const bytes = await request('generate', { voice, speed, text })
  return { blob: new Blob([bytes], { type: 'audio/wav' }), pitch }
}

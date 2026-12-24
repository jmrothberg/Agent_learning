import config from './settings.mjs'

let worker, loading, details, serial = 0
const pending = new Map()
const listeners = new Set()
const aborted = () => new DOMException('Request cancelled', 'AbortError')

function stop(error) {
  worker?.terminate()
  worker = loading = details = undefined
  for (const job of [...pending.values()]) job.reject(error)
}

function send(payload, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(aborted())
    const id = ++serial
    const finish = fn => value => {
      pending.delete(id)
      signal?.removeEventListener('abort', cancel)
      fn(value)
    }
    const cancel = () => {
      pending.get(id)?.reject(aborted())
      worker?.postMessage({cancel:id})
    }
    pending.set(id, {resolve:finish(resolve), reject:finish(reject)})
    signal?.addEventListener('abort', cancel, {once:true})
    try { worker.postMessage({id, ...payload}) }
    catch (error) { pending.get(id).reject(error) }
  })
}

function start() {
  if (new URL(location.href).searchParams.get('agent_ai') === 'offline') throw Error('Offline playtest')
  if (!globalThis.isSecureContext || !navigator.gpu) throw Error('WebGPU unavailable')
  worker = new Worker(new URL('./inference.mjs', import.meta.url), {type:'module'})
  worker.onerror = event => stop(Error(event.message || 'AI worker failed'))
  worker.onmessage = ({data}) => {
    if (!data.id) {
      for (const notify of listeners) notify(data)
      return
    }
    const job = pending.get(data.id)
    if (data.error) job?.reject(Error(data.error))
    else job?.resolve(data.value)
  }
  return send({model:config.model})
}

export function decodeChoice(text, actions) {
  if (!/^\d+$/.test(text)) return null
  const index = Number(text) - 1
  return index >= 0 && index < actions.length ? actions[index] : null
}

let notice
function showFailure(message) {
  if (typeof document === 'undefined' || !document.body || new URL(location.href).searchParams.get('agent_ai') === 'offline') return
  notice?.remove()
  notice = document.createElement('button')
  notice.type = 'button'
  notice.style.cssText = 'position:fixed;bottom:1rem;left:1rem;z-index:2147483647;max-width:90vw;max-height:30vh;overflow:auto;background:#301818;color:white;padding:1em;white-space:pre-wrap'
  notice.textContent = 'Local AI: ' + message + ' (dismiss)'
  notice.onclick = () => notice.remove()
  document.body.append(notice)
}

export class GameAI extends EventTarget {
  #jobs = new Set()
  get ready() { return Boolean(details) }
  get info() { return details }
  async load(onProgress) {
    const notify = progress => {
      this.dispatchEvent(new CustomEvent('progress', {detail:progress}))
      onProgress?.(progress)
    }
    listeners.add(notify)
    try {
      loading ??= start()
      details = await loading
      notice?.remove()
      this.error = null
      return true
    } catch (error) {
      this.error = String(error)
      if (!details && loading) stop(error)
      showFailure(this.error)
      return false
    } finally {
      listeners.delete(notify)
    }
  }
  cancel() {
    for (const job of this.#jobs) job.abort()
  }
  reset() { this.cancel() }
  static unload() { stop(aborted()) }

  async #complete(kind, messages, signal, grammar) {
    if (!this.ready || !config.capabilities.includes(kind)) return ''
    const job = new AbortController()
    this.#jobs.add(job)
    const cancel = () => job.abort()
    if (signal?.aborted) cancel()
    signal?.addEventListener('abort', cancel, {once:true})
    try {
      const request = {messages, temperature:kind === 'choose' ? 0 : 0.6,
                       extra_body:{enable_thinking:false}}
      if (grammar) request.response_format = {type:'grammar', grammar}
      const text = await send({request}, job.signal)
      this.error = null
      return text
    } catch (error) {
      if (error.name === 'AbortError') throw error
      this.error = String(error)
      showFailure(this.error)
      return ''
    } finally {
      signal?.removeEventListener('abort', cancel)
      this.#jobs.delete(job)
    }
  }
  async choose({input, actions, aliases = [], context = {}, signal}) {
    if (!Array.isArray(actions) || !actions.length || !input?.trim()) return null
    const options = [...actions]
    if (new Set(options).size !== options.length || options.some(a =>
      typeof a !== 'string' || !a.trim() || a !== a.trim() || /[\r\n]/.test(a))) return null
    let none = 'NONE'
    while (options.includes(none)) none += '_'
    // Match the action words directly. Quote each literal in the grammar and
    // recheck the exact result before returning anything to game code.
    const grammar = 'root ::= ' + [none, ...options].map(a => JSON.stringify(a)).join(' | ')
    const lines = options.map((a,i) => [a,...(aliases[i] || [])].join(' / '))
    const text = await this.#complete('choose', [
      {role:'system',content:'Interpret one player request in this room. Each line starts with a permitted action, followed by alternate names after slashes. Match ordinary language and paraphrases. Name a destination using the exit that leads there. Return exactly the action label, without aliases. Never substitute a different object or a different verb. If ambiguous, negated, unrelated or impossible return ' + none + '.'},
      {role:'user',content:'Allowed actions:\nNONE\nInspect parcel\nTake parcel\nPlayer: Do not collect the parcel\nEquivalent action:'},
      {role:'assistant',content:'NONE'},
      {role:'user',content:'Context: '+JSON.stringify(context)+'\nAllowed actions:\n'+none+'\n'+lines.join('\n')+'\nPlayer: '+input+'\nEquivalent action:'}
    ], signal, grammar)
    return options.includes(text) ? text : null
  }
  async dialogue({character = 'Narrator', personality, message, context = {}, fallback = '', signal}) {
    // Replay only lines the player actually saw, including after a restore.
    const {recent = [], ...memory} = context.memory || {}
    const history = config.memoryTurns ? recent.slice(-config.memoryTurns).flatMap(t => [
      {role:'user',content:t.player}, {role:'assistant',content:t.reply}
    ]) : []
    context = {...context,memory}
    const user = {role:'user',content:message}
    const answer = await this.#complete('dialogue', [
      {role:'system',content:'You are '+character+' in Colossal Cave. '+personality+'\nScene and private recollections: '+JSON.stringify(context)+'\nGive one spoken line in your own voice. No narration, headings, or player actions.'},
      ...history, user
    ], signal)
    if (!answer) return fallback
    return answer
  }
}

// Share the same worker and pending load with the game's own GameAI instance.
if (typeof document !== 'undefined' && location.hostname === '127.0.0.1' && location.port === '18777'
    && new URL(location.href).searchParams.get('agent_ai') !== 'offline') {
  void new GameAI().load()
}

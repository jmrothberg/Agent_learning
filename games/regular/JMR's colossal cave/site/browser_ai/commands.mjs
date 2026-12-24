// The game owns the action registry and all mutations. The model only selects.
const normalize = text => text.trim().toLowerCase().replace(/\s+/gu, ' ').replace(/[.!?]+$/u, '')

// If the request repeats an object and a distinguishing word from a
// different action, ask for clarification rather than executing a guess.
function contradicts(text, picked, options) {
  const words = s => new Set(s.match(/[\p{L}\p{N}]+/gu) || [])
  const input = words(text)
  const hits = action => [...words(action.names.join(' '))].filter(word => input.has(word))
  const selected = hits(picked)
  return options.some(other => {
    if (other === picked) return false
    const evidence = hits(other)
    return evidence.length >= 2 && evidence.length > selected.length &&
      selected.every(word => evidence.includes(word))
  })
}

export function createCommandRouter({ai, actions, context, revision, apply}) {
  let pending
  function cancel() {
    pending?.abort()
    pending = undefined
  }
  function list() {
    const options = actions().map(({id, label, aliases = []}) => {
      if (typeof id !== 'string' || !id.trim() || typeof label !== 'string' || !normalize(label)
          || !Array.isArray(aliases) || aliases.some(a => typeof a !== 'string' || !normalize(a))) {
        throw new TypeError('Each action needs an id, label and optional text aliases')
      }
      const names = [label, ...aliases]
      return {id, label, aliases, names: names.map(normalize), description: names.join(' / ')}
    })
    if (new Set(options.map(a => a.id)).size !== options.length ||
        new Set(options.map(a => normalize(a.label))).size !== options.length) {
      throw new Error('Action IDs and labels must be unique in the current state')
    }
    return options
  }
  function select(id) {
    cancel()
    if (!list().some(a => a.id === id)) return null
    apply(id)
    return id
  }
  async function submit(input) {
    cancel()
    const text = normalize(input)
    if (!text) return null
    const version = revision()
    const options = list()
    const matches = options.filter(a => a.names.includes(text))
    if (matches.length === 1) return select(matches[0].id)
    if (matches.length || !options.length || !ai.ready) return null
    if (/\b(?:not|never|don['’]?t|do not)\b/u.test(text)) return null
    const job = new AbortController()
    pending = job
    try {
      const answer = await ai.choose({input, actions: options.map(a => a.label), aliases: options.map(a => a.aliases),
                                      context: context(), signal: job.signal})
      if (job.signal.aborted || revision() !== version) return null
      const picked = options.find(a => a.label === answer)
      if (!picked || contradicts(text, picked, options) || !list().some(a => a.id === picked.id && a.description === picked.description)) return null
      pending = undefined
      apply(picked.id)
      return picked.id
    } catch (error) {
      if (error.name === 'AbortError') return null
      throw error
    } finally {
      if (pending === job) pending = undefined
    }
  }
  return {submit, select, cancel}
}

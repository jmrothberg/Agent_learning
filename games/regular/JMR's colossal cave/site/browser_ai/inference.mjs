// A single generation queue keeps the shared chat engine from interleaving turns.
let engine, active
let queue = Promise.resolve()
const cancelled = new Set()
const pending = new Set()

async function init(model) {
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) throw Error('No WebGPU adapter available in the worker')
  const missing = model.features.filter(feature => !adapter.features.has(feature))
  if (missing.length) throw Error('WebGPU missing features: ' + missing.join(', '))
  let source = 'https://huggingface.co/' + model.repo + '/resolve/' + model.revision + '/'
  if (location.hostname === '127.0.0.1' && location.port === '18777') {
    const mirror = new URL('/__browser_models/' + model.id + '/resolve/main/', location.origin)
    const ready = await fetch(new URL('ready', mirror), {cache:'no-store'})
    if (!ready.ok) throw Error('Local model ' + model.id + ' marker HTTP ' + ready.status + ' at ' + mirror.href)
    if ((await ready.text()).trim() !== model.revision) throw Error('Local model revision mismatch for ' + model.id)
    source = mirror.href
    postMessage({progress:0, text:'Loading local ' + model.id})
  }
  const { CreateMLCEngine } = await import('./webllm.js')
  const entry = {
    model_id: model.id, model: source,
    model_lib: new URL(model.wasm, import.meta.url).href,
    required_features: model.features, overrides: {context_window_size: model.context}
  }
  engine = await CreateMLCEngine(model.id, {
    appConfig: {model_list: [entry], cacheBackend: 'opfs'},
    initProgressCallback: ({progress, text}) => postMessage({progress, text})
  })
  return {model: model.id, source}
}

async function run({id, model, request}) {
  try {
    if (cancelled.has(id)) return
    active = id
    if (model) {
      postMessage({id, value: await init(model)})
    } else {
      const answer = await engine.chat.completions.create(request)
      if (answer.choices[0].finish_reason === 'length') throw Error('Incomplete generation')
      const text = answer.choices[0].message.content.replace(/<think>[\s\S]*?<\/think>/g, '').trim()
      postMessage({id, value:text})
    }
  } catch (error) {
    postMessage({id, error:error instanceof Error ? error.message : String(error)})
  } finally {
    pending.delete(id)
    cancelled.delete(id)
    active = undefined
  }
}

onmessage = ({data}) => {
  if (data.cancel) {
    if (pending.has(data.cancel)) cancelled.add(data.cancel)
    if (active === data.cancel) engine?.interruptGenerate()
    return
  }
  pending.add(data.id)
  queue = queue.then(() => run(data))
}

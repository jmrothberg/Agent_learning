// Keep microphone audio inside this worker. Only the bundled model is allowed.
import { pipeline, env } from './transformers.min.js'
env.allowLocalModels = true
env.allowRemoteModels = false
env.localModelPath = new URL('./speech/', import.meta.url).href
env.useBrowserCache = false
env.backends.onnx.wasm.wasmPaths = new URL('./', import.meta.url).href
env.backends.onnx.wasm.numThreads = 1
let model
self.onmessage = async ({ data: { id, clip } }) => {
  try {
    model ??= await pipeline('automatic-speech-recognition', 'Xenova/whisper-tiny.en',
      { dtype: 'q8', device: 'wasm' })
    const text = clip ? (await model(clip)).text : ''
    self.postMessage({ id, text })
  } catch (error) {
    self.postMessage({ id, error: error.message })
  }
}

// Adapted from browser_adventure's Kokoro worker. Use the bundled runtime.
import { KokoroTTS, env } from './kokoro.web.js'
import { rawAudioToBlob } from './kokoro_shared.mjs'
env.wasmPaths = new URL('./', import.meta.url).href
let tts
self.onmessage = async ({data:{id, kind, voice, speed, text}}) => {
  try {
    if (kind === 'load') {
      tts = await KokoroTTS.from_pretrained('onnx-community/Kokoro-82M-v1.0-ONNX',
        {dtype:'q8',device:'wasm'})
      self.postMessage({type:'result',id,ok:true})
    } else if (kind === 'generate') {
      const line = await tts.generate(text, {voice,speed})
      const audio = await rawAudioToBlob(line).arrayBuffer()
      self.postMessage({type:'result',id,ok:true,audio},[audio])
    }
  } catch (e) {
    self.postMessage({type:'result',id,ok:false,error:e.message})
  }
}

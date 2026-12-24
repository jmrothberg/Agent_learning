import { cast as characters, voiceActor } from '../speakers.js'
import { synthesize } from './cast.mjs'

const synth = window.speechSynthesis
const preference = 'jmr-colossal-cave-speech'
const button = document.getElementById('speech')
const status = document.getElementById('voiceStatus')
const english = () => synth?.getVoices().filter(v => v.localService && /^en([-_]|$)/i.test(v.lang)) || []
let current, audio, last, enabled = false, mutedUntil = 0
try { enabled = localStorage.getItem(preference) === 'on' } catch {}
english()
export function useAudio(context) { audio = context }
function render() {
  button.textContent = enabled ? 'Speech on' : 'Speech off'
  button.setAttribute('aria-pressed', String(enabled))
}
render()
export function narrating() {
  return !!current || performance.now() < mutedUntil
}
function finish(entry) {
  if (entry !== current) return
  current = null
  render()
  delete button.parentElement.dataset.talking
  delete button.dataset.voice
  voiceActor('')
  mutedUntil = performance.now() + 350
}
export function silence() {
  if (!current) return
  const entry = current
  finish(entry)
  if (entry.source) entry.source.stop()
  if (entry.utterance) synth.cancel()
}
function narrate(entry) {
  const voices = english()
  const voice = voices.find(v => v.name.includes('Karen')) ||
    voices.find(v => v.default) || voices.find(v => /Samantha|Alex|Daniel|Zira|David/.test(v.name)) || voices[0]
  if (!voice) {
    finish(entry)
    status.textContent = 'No local English narrator. Install one in system settings.'
    return
  }
  const line = entry.utterance = new SpeechSynthesisUtterance(entry.text.replace(/^✓\s*/, ''))
  line.voice = voice
  line.lang = voice.lang
  line.pitch = ({bird:1.43,dragon:0.58,bear:0.65,snake:0.73,troll:0.79,dwarf:1.12})[entry.role] ?? 1
  line.rate = entry.role === 'bird' ? 1.14 : 0.97
  line.onend = line.onerror = event => {
    if (current !== entry) return
    if (event.error) status.textContent = 'Speech unavailable · ' + event.error
    finish(entry)
  }
  button.dataset.voice = 'narrator'
  voiceActor(entry.role)
  synth.speak(line)
}
async function character(entry) {
  const {role,text} = entry
  const lines = role==='guide'
    ? ['The well house is east. Gather the keys and lamp, then follow the water south.']
    : characters[role].lines
  const index = lines.indexOf(text)
  let bytes, pitch = 1
  if (index >= 0) {
    const url = new URL('./clips/' + role + '-' + index + '.mp3', import.meta.url)
    const response = await fetch(url)
    if (response.ok) bytes = await response.arrayBuffer()
  }
  if (!bytes) {
    button.textContent = 'Voicing…'
    const result = await synthesize(role,text)
    bytes = await result.blob.arrayBuffer()
    pitch = result.pitch
  }
  if (current !== entry) return
  const buffer = await audio.decodeAudioData(bytes)
  if (current !== entry) return
  const source = entry.source = audio.createBufferSource()
  source.buffer = buffer
  source.playbackRate.value = pitch
  source.connect(audio.destination)
  source.onended = () => finish(entry)
  render()
  button.dataset.voice = 'kokoro-' + role
  voiceActor(role)
  source.start()
}
export function say(text, role = '') {
  last = {text,role}
  silence()
  render()
  if (!enabled || !text) return
  const entry = current = {text,role}
  button.parentElement.dataset.talking = ''
  if (!role) return narrate(entry)
  character(entry).catch(error => {
    if (current !== entry) return
    render()
    console.warn('Kokoro',error)
    status.textContent = 'Kokoro unavailable · Using system voice'
    narrate(entry)
  })
}
button.onclick = () => {
  button.blur()
  enabled = !enabled
  render()
  if (enabled && last) {
    audio?.resume()
    say(last.text,last.role)
  } else silence()
  try { localStorage.setItem(preference,enabled ? 'on' : 'off') } catch {}
}

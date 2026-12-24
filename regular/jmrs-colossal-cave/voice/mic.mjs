let transcriber, recording
let loading
function samples(frames) {
  const clip = new Float32Array(frames.length * 320)
  frames.forEach((frame, i) => clip.set(frame, i * 320))
  return clip
}
function words(result) {
  const text = result.text.trim()
  return /^\[.*\]$/.test(text) ? '' : text
}
async function recognizer() {
  const worker = new Worker(new URL('./transcribe.mjs', import.meta.url), {
    type: 'module',
  })
  let count = 0
  const pending = new Map()
  worker.onmessage = ({ data: { id, error, text } }) => {
    const job = pending.get(id)
    if (!job) return
    pending.delete(id)
    if (error) job.reject(new Error(error))
    else job.resolve({ text })
  }
  worker.onerror = (e) => {
    for (const job of pending.values()) job.reject(new Error(e.message))
    pending.clear()
    loading = transcriber = null
    worker.terminate()
  }
  // Whisper has one decoder. Serialize requests even across rapid mic restarts.
  let tail = Promise.resolve()
  function submit(clip) {
    const job = tail.then(() => decode(clip))
    tail = job.catch(() => {})
    return job
  }
  function decode(clip) {
    const id = ++count
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject })
      worker.postMessage({ id, clip }, clip ? [clip.buffer] : [])
    })
  }
  try {
    await submit()
    return submit
  } catch (e) {
    worker.terminate()
    throw e
  }
}
export function stopListening() {
  recording?.stop()
}
export async function listen(button, report, send, paused, revision, caption, cancelPreview) {
  if (recording) {
    stopListening()
    return
  }
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    report('Microphone access requires HTTPS or localhost.')
    return
  }
  const ctx = new AudioContext()
  let stream,
    node,
    processing = false,
    frames = [],
    speech = 0,
    quiet = 0,
    previewing = false,
    nextPreview = 0,
    noise = 0.001,
    turn
  const session = (recording = {
    stop() {
      if (recording !== session) return
      recording = null
      cancelPreview()
      stream?.getTracks().forEach((t) => t.stop())
      node?.disconnect()
      ctx.close()
      button.classList.remove('active', 'hearing')
      button.setAttribute('aria-pressed', 'false')
      button.textContent = 'Mic off'
      report('')
    },
  })
  const active = () => recording === session
  const reset = () => {
    if (speech >= 5) button.classList.remove('hearing')
    frames = []
    nextPreview = 0
    speech = quiet = 0
  }
  button.classList.add('active')
  button.setAttribute('aria-pressed', 'true')
  button.textContent = 'Mic on'
  report('Loading Whisper…')
  try {
    await ctx.resume()
    if (!transcriber) {
      loading ??= recognizer().catch((e) => {
        loading = null
        throw e
      })
      transcriber = await loading
    }
    if (!active()) return
    await ctx.audioWorklet.addModule(new URL('./capture.mjs', import.meta.url))
    if (!active()) return
    report('Allow microphone access to speak')
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    })
    if (!active()) {
      stream.getTracks().forEach((t) => t.stop())
      return
    }
    stream.getAudioTracks()[0].onended = session.stop
    node = new AudioWorkletNode(ctx, 'capture')
    ctx.createMediaStreamSource(stream).connect(node).connect(ctx.destination)
    report('Listening · Pause to send')
    node.port.onmessage = async ({ data }) => {
      if (!active() || processing) return
      if (paused()) {
        if (speech) cancelPreview()
        reset()
        return
      }
      let sum = 0
      for (const v of data) sum += v * v
      const rms = Math.sqrt(sum / data.length)
      frames.push(data)
      if (rms > Math.max(0.006, noise * 3)) {
        if (!speech) {
          turn = revision()
          nextPreview = frames.length + 44
        }
        speech++
        quiet = 0
      } else if (!speech) {
        noise = noise * 0.96 + rms * 0.04
        if (frames.length > 14) frames.shift()
      } else quiet++
      if (speech === 5 && quiet === 0) {
        button.classList.add('hearing')
        report('Speaking · Pause to send')
      }
      // Preview the growing utterance roughly every 700 ms. Never queue
      // multiple previews or send an incomplete phrase to the game.
      if (quiet < 38 && frames.length < 1450) {
        if (speech >= 5 && !previewing && frames.length >= nextPreview && quiet < 12) {
          const segment = frames
          previewing = true
          nextPreview = frames.length + 35
          try {
            const text = words(await transcriber(samples(segment)))
            if (text && active() && frames === segment && !paused() && turn === revision())
              caption(text, true)
          } catch (error) {
            console.warn('Whisper preview', error)
          } finally {
            previewing = false
          }
        }
        return
      }
      if (speech < 5) {
        reset()
        return
      }
      const clip = samples(frames)
      reset()
      processing = true
      report('Transcribing…')
      try {
        const result = await transcriber(clip)
        if (!active()) return
        const text = words(result)
        if (!text) {
          cancelPreview()
          report('Listening · Please repeat')
          return
        }
        caption(text)
        if (paused() || turn !== revision()) {
          report('Command skipped · Listening')
          return
        }
        report('')
        await send(text)
        if (active()) report('Listening')
      } catch (e) {
        if (active()) { cancelPreview(); report('Speech: ' + e.message) }
      } finally {
        processing = false
      }
    }
  } catch (e) {
    if (active()) {
      session.stop()
      report('Microphone: ' + e.message)
    }
  }
}

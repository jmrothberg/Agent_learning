// Collect 20 ms mono blocks on the audio thread, independent of render rate.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.block = new Float32Array(320)
    this.n = 0
    this.phase = this.sum = this.count = 0
  }
  process(inputs) {
    const channel = inputs[0][0]
    if (channel)
      for (const value of channel) {
        // Average native-rate microphone samples into Whisper's 16 kHz stream.
        this.sum += value
        this.count++
        this.phase += 16000
        if (this.phase < sampleRate) continue
        this.phase -= sampleRate
        this.block[this.n++] = this.sum / this.count
        this.sum = this.count = 0
        if (this.n === 320) {
          this.port.postMessage(this.block)
          this.n = 0
        }
      }
    return true
  }
}
registerProcessor('capture', Capture)

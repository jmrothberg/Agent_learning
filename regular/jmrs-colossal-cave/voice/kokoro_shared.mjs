/** Encode mono float32 [-1,1] samples as WAV blob. */
export function float32ToWavBlob(samples, sampleRate) {
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);
  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

/** Convert kokoro-js RawAudio to WAV blob. */
export function rawAudioToBlob(audio) {
  if (audio && typeof audio.toBlob === "function") return audio.toBlob();
  if (audio && typeof audio.save === "function" && audio.audio) {
    const a = audio.audio;
    return float32ToWavBlob(a.data || a, a.sampling_rate || 24000);
  }
  const rate = audio?.sampling_rate || audio?.sampleRate || 24000;
  let data = audio?.audio?.data ?? audio?.data ?? audio;
  if (data && typeof data === "object" && data.data) data = data.data;
  if (!(data instanceof Float32Array) && Array.isArray(data)) data = Float32Array.from(data);
  if (!(data instanceof Float32Array)) throw new Error("Unknown audio format from Kokoro");
  return float32ToWavBlob(data, rate);
}

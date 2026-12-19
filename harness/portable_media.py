"""Local Apple Silicon models. Never select a partial download."""
import os
from pathlib import Path
import re
import sys
import tempfile


def verified(name):
    if sys.platform != "darwin" or os.getenv("AGENT_PORTABLE_MLX") != "1":
        return None
    root = Path(os.getenv("DIFFUSION_MODELS_DIR") or "~/Diffusion_Models").expanduser()
    path = root / name
    return path if (path / ".verified-mlx").is_file() else None


def audio_path(prompt, kind="auto"):
    music = re.search(r"\b(music|soundtrack|melody|instrumental|musical|theme song|bpm)\b", prompt, re.I)
    names = ("medium",) if kind == "music" or (kind == "auto" and music) else ("small-sfx",)
    for name in names:
        path = verified("audio/stable-audio-3-" + name)
        if path:
            return path


class LocalAudio:
    def __init__(self, path):
        self.model_path = str(path)
        self._pipeline = None
        self._last_error = None
        self._device = "mlx"

    def _lazy_init(self):
        if self._pipeline is None:
            from mlx_audio.music import load
            self._pipeline = load(self.model_path)
        return True

    def cleanup(self):
        self._pipeline = None

    def generate(self, prompt, duration_s):
        import numpy as np
        import soundfile as sf
        self._lazy_init()
        result = next(self._pipeline.generate(text=prompt, duration=duration_s, seed=42))
        samples = np.asarray(result.audio, dtype=np.float32)
        if not np.isfinite(samples).all() or not samples.any():
            raise ValueError("Invalid Stable Audio 3 output")
        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as out:
            sf.write(out, samples, result.sample_rate, format="OGG", subtype="VORBIS")
            return out.name

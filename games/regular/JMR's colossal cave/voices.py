"""Synthesize dialogue using the existing Apple Silicon Kokoro installation."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
import io
import os
import sys

root = Path(os.environ.get('DIFFUSION_MODELS_DIR') or '~/Diffusion_Models').expanduser() / 'audio/Kokoro-82M-bf16'
mutex = Lock()


@lru_cache(maxsize=1)
def load():
    if sys.platform != 'darwin' or not (root / 'kokoro-v1_0.safetensors').is_file():
        raise RuntimeError('Kokoro MLX is unavailable')
    from mlx_audio.tts.utils import load_model
    return load_model(str(root))


def synthesize(text, voice, speed):
    if not (root / 'voices' / (voice + '.safetensors')).is_file():
        voice = 'af_heart'
    if not (root / 'voices' / (voice + '.safetensors')).is_file():
        raise RuntimeError('Missing Kokoro voice')
    with mutex:
        model = load()
        import numpy as np
        import soundfile as sf
        chunks = [np.asarray(item.audio) for item in model.generate(
            text=text, voice=voice, speed=speed, lang_code=voice[0])]
        output = io.BytesIO()
        sf.write(output, np.concatenate(chunks), model.sample_rate, format='WAV')
        return output.getvalue()

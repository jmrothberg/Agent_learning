"""One isolated FLUX model per art pass. Import GPU libraries only in the child."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def render_side(size, *, detailed, texture, scene, board):
    # Small sprites still get at least 8x supersampling. Preserve native detail
    # for painted art, scenes, board graphics, and anything over 128 pixels.
    if detailed or texture or scene or board or max(size) > 128:
        return 768
    return 512 if max(size) <= 64 else 640


def worker():
    # Keep progress bars and model diagnostics out of the response pipe.
    with os.fdopen(os.dup(1), "w", buffering=1) as replies:
        os.dup2(2, 1)
        from mflux.models.common.config.model_config import ModelConfig
        if Path(sys.argv[1]).name == "flux-3-image-klein":
            from mflux.models.flux3.variants import Flux3Klein
            model = Flux3Klein(model_config=ModelConfig.flux3_image_klein(), model_path=sys.argv[1])
        else:
            from mflux.models.flux2.variants import Flux2Klein
            model = Flux2Klein(model_config=ModelConfig.flux2_klein_9b(), model_path=sys.argv[1])
        for line in sys.stdin:
            request = json.loads(line)
            path = request.pop("path")
            image = model.generate_image(seed=42, guidance=1.0, **request)
            image.save(path=path, export_json_metadata=False)
            del image
            print("ready", file=replies)


@contextmanager
def flux_renderer(generator):
    """Lazy start so all-cache-hit runs allocate no Metal resources."""
    process = None
    failed = False
    with tempfile.TemporaryDirectory(prefix="sprite-pass-") as directory:
        def render(prompt, side):
            nonlocal process, failed
            if failed:
                return None
            output = Path(directory) / "frame.png"
            try:
                if process is None:
                    process = subprocess.Popen(
                        [sys.executable, __file__, str(generator.model_path)],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                        env=dict(os.environ, HF_HUB_OFFLINE="1"))
                output.unlink(missing_ok=True)
                print(json.dumps(dict(path=str(output), prompt=prompt, width=side, height=side,
                                      num_inference_steps=int(generator._steps()))),
                      file=process.stdin, flush=True)
                if process.stdout.readline().strip() == "ready" and output.is_file():
                    return str(output)
            except OSError:
                pass
            failed = True
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait()
            return None  # Caller retries on the existing command-line path.

        try:
            yield render
        finally:
            if process is not None:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
                process.wait()
                process.stdout.close()


if __name__ == "__main__":
    worker()

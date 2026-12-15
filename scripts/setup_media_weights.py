"""Install the media weights used by chat.py into the configured model directories."""
import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv, set_key
from huggingface_hub import login, snapshot_download
from huggingface_hub.errors import GatedRepoError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "harness"))


def complete(path, mlx=False):
    if not path.is_dir():
        return False
    try:
        if mlx:
            components = ["transformer", "text_encoder", "vae", "tokenizer"]
        else:
            config = json.loads((path / "model_index.json").read_text())
            components = [key for key, value in config.items()
                          if isinstance(value, list) and len(value) == 2 and value[0]]
        for name in components:
            folder = path / name
            if not folder.is_dir() or not any(folder.iterdir()):
                return False
            if name not in {"tokenizer", "tokenizer_2", "scheduler", "feature_extractor"}:
                if not any(folder.glob("*.safetensors")) and not any(folder.glob("*.bin")):
                    return False
            for index in folder.glob("*.index.json"):
                shards = json.loads(index.read_text()).get("weight_map", {}).values()
                if any(not (folder / shard).is_file() for shard in set(shards)):
                    return False
        return bool(components)
    except (OSError, ValueError):
        return False


def install(repo, target, *, mlx=False, interactive=True):
    if complete(target, mlx):
        print(f"Using {target}", flush=True)
        return
    print(f"Downloading {repo} into {target}", flush=True)
    options = dict(repo_id=repo, local_dir=target,
                   ignore_patterns=["*.md", "*.csv", "*.png", "model.ckpt", "model.safetensors"])
    try:
        snapshot_download(**options)
    except GatedRepoError:
        message = f"Grant your account access at https://huggingface.co/{repo}"
        if not interactive or not sys.stdin.isatty():
            raise SystemExit(message + " and rerun setup with HF_TOKEN set.")
        print(message + ", then enter that account's Hugging Face read token.", flush=True)
        login()
        snapshot_download(**options)
    if not complete(target, mlx):
        raise SystemExit(f"Incomplete weights in {target}. Rerun setup to resume.")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--no-video", action="store_true")
    args.add_argument("--non-interactive", action="store_true")
    options = args.parse_args()
    env = ROOT / ".env"
    load_dotenv(env)
    import assets
    import sounds
    import videos

    mac = sys.platform == "darwin"
    roots = os.environ.get("DIFFUSION_MODELS_DIR", "").split(os.pathsep)
    root = Path(roots[0]).expanduser() if roots[0] else Path.home() / "Diffusion_Models"
    sprite = assets._resolve_flux2_path() if mac else assets._resolve_zimage_path()
    if mac and assets._resolve_qwen21_path():
        qwen = Path(assets._resolve_qwen21_path())
        if complete(qwen, mlx=True):
            sprite = str(qwen)
    if sprite and complete(Path(sprite), mlx=mac):
        print(f"Using {sprite}")
    else:
        repo, name = (("mflux-community/flux2-klein-9b-mflux-q8", "FLUX2-klein-9B-mlx-8bit")
                      if mac else ("Tongyi-MAI/Z-Image-Turbo", "Z-Image-Turbo"))
        install(repo, root / name, mlx=mac, interactive=not options.non_interactive)
    if not roots[0]:
        set_key(str(env), "DIFFUSION_MODELS_DIR", str(root), quote_mode="auto")
    audio = sounds._resolve_stable_audio_path()
    audio_root = Path(os.environ.get("AUDIO_MODELS_DIR") or root / "audio").expanduser()
    install(sounds._HF_FALLBACK_MODEL_ID, Path(audio) if audio else audio_root / "stable-audio-open-1.0",
            interactive=not options.non_interactive)
    if options.no_video or (videos.resolve_video_engine() == "ltx" and videos.ltx_is_ready()):
        return
    model = videos.default_video_model_id()
    repo = videos._MLX_MODEL_ID if mac else videos._DIFFUSERS_MODEL_ID
    path = Path(model).expanduser()
    if path.is_absolute() or path.is_dir():
        target = path
        if not complete(target) and target.name.lower() != repo.split("/")[-1].lower():
            raise SystemExit(f"Configured VIDEO_MODEL is incomplete: {target}")
    else:
        repo = model
        base = os.environ.get("VIDEO_MODELS_DIR", "").split(os.pathsep)[0]
        target = (Path(base).expanduser() if base else root.parent / "Video_Models") / repo.split("/")[-1]
    install(repo, target, interactive=not options.non_interactive)
    if os.getenv("VIDEO_MODEL") != str(target):
        set_key(str(env), "VIDEO_MODEL", str(target), quote_mode="auto")


if __name__ == "__main__":
    main()

"""Start the DeepSeek web harness with a private, local Qwen4 provider."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(os.environ["LOCAL_MCP_ROOT"]).expanduser().resolve()
sys.path.insert(0, str(TOOLS))
from codex_local import model_window
from single_mac import serve

MODEL = Path(os.getenv("MLX_MODELS_DIR") or "~/MLX_Models").expanduser().resolve() / "Qwen4-35B-A3B-OpenUncensored-oQ8e-mtp"
HOME = Path.home() / ".dsh-qwen4-openuncensored"


def profile(base, window):
    provider = dict(displayName="Local MLX", apiKeyEnv="DSH_QWEN_LOCAL_TOKEN",
                    api="openai-completions", baseURL=base + "/v1",
                    models=[dict(id=str(MODEL), name="Qwen4 35B OpenUncensored · This Mac",
                                 contextWindow=window, maxTokens=window)])
    studio = dict(transport="stdio", command=sys.executable,
                  args=[str(TOOLS / "server.py")], env=dict(STUDIO_PROJECT=str(ROOT)))
    return [
        dict(id="working-directory", config=dict(defaultDirectory=str(ROOT))),
        dict(id="workspace-controller", config=dict(documentsDirectory=str(HOME))),
        dict(id="agent-default-model", config=dict(provider="localmlx", model=str(MODEL))),
        dict(id="llm-pi-ai", config=dict(providers=dict(localmlx=provider))),
        dict(id="mcp-manager", config=dict(servers=dict(studio=studio))),
        dict(id="system-prompt", config=dict(personaPrefix=(
            "Write requested code yourself. Use Studio MCP tools when useful. "
            "Do not delegate to other coding agents. Work in Agent_learning. "
            "Save browser games under games/regular/title/ and board projects under games/p800/title/."
        ))),
    ]


def launch():
    os.umask(0o077)
    if not (MODEL / "config.json").is_file():
        raise RuntimeError(f"Missing local Qwen4 OpenUncensored checkpoint: {MODEL}")
    # The web profile appends this fixed suffix during first-use workspace creation.
    workspace = HOME / "deepseek-harness" / "default-workspace"
    workspace.parent.mkdir(parents=True, exist_ok=True)
    if not workspace.is_symlink() and not workspace.exists():
        workspace.symlink_to(ROOT, target_is_directory=True)
    if workspace.resolve() != ROOT:
        raise RuntimeError(f"{workspace} already points elsewhere. Expected {ROOT}.")
    window = model_window(MODEL)
    with serve(MODEL, max_tokens=window) as (base, token), tempfile.TemporaryDirectory(dir=HOME) as tmp:
        patch = Path(tmp) / "local.yml"
        patch.write_text(yaml.safe_dump(profile(base, window)), encoding="utf-8")
        env = dict(os.environ, DSH_HOME=str(HOME), DSH_TELEMETRY_MODE="DISABLED",
                   DSH_QWEN_LOCAL_TOKEN=token)
        cmd = ["dsh", "web", "--patch", str(patch), "--host", "127.0.0.1", "--port", "3080"]
        if "--no-open" in sys.argv:
            cmd.append("--no-open")
        print(f"DeepSeek · {MODEL.name} · {ROOT}", flush=True)
        with subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True) as app:
            try:
                return app.wait()
            finally:
                if app.poll() is None:
                    app.terminate()
                    try:
                        app.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        app.kill()


if __name__ == "__main__":
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, lambda *_: sys.exit(0))
    try:
        sys.exit(launch())
    except RuntimeError as exc:
        sys.exit(str(exc))

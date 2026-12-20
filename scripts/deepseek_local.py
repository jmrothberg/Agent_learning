"""Start the DeepSeek web harness with the host Studio coding provider."""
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
from deepseek_provider import provider
from game_exports import track

# Keep existing workspaces and sessions across model changes.
HOME = Path.home() / ".dsh-qwen4-openuncensored"


def game_instructions():
    guide = (TOOLS / "instructions.md").read_text()
    workflow = next(line for line in guide.splitlines() if "studio_install_browser_ai" in line)
    return ("Write requested code yourself. Do not delegate to another coding agent. "
            "Your workspace is Agent_learning. Write browser projects under games/regular/<title>/ "
            "and board projects under games/p800/<title>/. Studio paths are relative to games/. "
            "Call mcp__studio__game_brief with the exact game request and target web or p800.\n"
            + workflow.replace("studio_", "mcp__studio__"))


def profile(base, model, label, window):
    entry = dict(id=model, name=label)
    if window:
        entry.update(contextWindow=window, maxTokens=window)
    local = dict(displayName="Local Studio", apiKeyEnv="DSH_QWEN_LOCAL_TOKEN",
                 api="openai-completions", baseURL=base, models=[entry])
    studio = dict(transport="stdio", command=str(TOOLS / ".venv/bin/python"),
                  args=[str(TOOLS / "server.py")], env=dict(STUDIO_PROJECT=str(ROOT / "games")))
    return [
        dict(id="working-directory", config=dict(defaultDirectory=str(ROOT))),
        dict(id="workspace-controller", config=dict(documentsDirectory=str(HOME))),
        dict(id="agent-default-model", config=dict(provider="localmlx", model=model)),
        dict(id="llm-pi-ai", config=dict(providers=dict(localmlx=local))),
        dict(id="mcp-manager", config=dict(servers=dict(studio=studio))),
        dict(id="system-prompt", config=dict(personaPrefix=game_instructions())),
    ]


def launch():
    os.umask(0o077)
    child_env = os.environ.copy()
    # The web profile appends this fixed suffix during first-use workspace creation.
    workspace = HOME / "deepseek-harness" / "default-workspace"
    workspace.parent.mkdir(parents=True, exist_ok=True)
    if not workspace.is_symlink() and not workspace.exists():
        workspace.symlink_to(ROOT, target_is_directory=True)
    if workspace.resolve() != ROOT:
        raise RuntimeError(f"{workspace} already points elsewhere. Expected {ROOT}.")
    with provider(ROOT) as (base, token, model, label, window), tempfile.TemporaryDirectory(dir=HOME) as tmp:
        patch = Path(tmp) / "local.yml"
        patch.write_text(yaml.safe_dump(profile(base, model, label, window)), encoding="utf-8")
        env = dict(child_env, DSH_HOME=str(HOME), DSH_TELEMETRY_MODE="DISABLED",
                   DSH_QWEN_LOCAL_TOKEN=token)
        cmd = ["dsh", "web", "--patch", str(patch), "--host", "127.0.0.1", "--port", "3080"]
        if "--no-open" in sys.argv:
            cmd.append("--no-open")
        print(f"DeepSeek · {label} · {ROOT}", flush=True)
        with track(ROOT / "games", "DeepSeek", lambda: label, agent=ROOT), \
                subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True) as app:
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

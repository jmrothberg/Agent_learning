"""Optional browser language features, independent of host model and game genre."""
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys

MEMORY = Path(__file__).resolve().parents[1] / "memory"


@lru_cache(maxsize=1)
def rules():
    return json.loads((MEMORY / "browser_ai.json").read_text())


def requested(goal):
    try:
        text = " ".join(goal.split())
        return (not re.search(rules()["exclude"], text, re.I)
                and any(re.search(p, text, re.I) for p in rules()["intent"]))
    except (OSError, ValueError, re.error, KeyError):
        return False


def rows(name, key):
    return [json.loads(line)[key] for line in (MEMORY / name).read_text().splitlines() if line.strip()]


def input_rules():
    patterns = (MEMORY / "browser_ai_patterns.jsonl").read_text().splitlines()
    return " ".join(row["advice"] for row in map(json.loads, patterns)
                    if row["id"] in {"intent", "dispatch"})


def planning():
    return [rules()["planning"], input_rules(), *rows("browser_ai_playtests.jsonl", "check")]


def prepare(game):
    """Stage trusted support files only. Never import or run a generated game's scripts."""
    tools = Path(os.getenv("LOCAL_MCP_ROOT") or "~/local_MCP_tools").expanduser().resolve()
    if not (tools / "browser_ai/__main__.py").is_file():
        raise RuntimeError("Update ~/local_MCP_tools and run ./setup.sh for browser AI.")
    result = subprocess.run([sys.executable, "-m", "browser_ai", "install", str(game.resolve())],
                            cwd=tools, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Browser AI installation failed")
    if (game / "browser_ai/commands.mjs").is_file():
        commands = (
            "For free-text commands use const {createCommandRouter}=await import('./browser_ai/commands.mjs'); "
            "const router=createCommandRouter({ai, actions:()=>legalActions(), context:()=>publicFacts(), "
            "revision:()=>actionRevision, apply:id=>applyLegalAction(id)}). "
            "legalActions() returns [{id,label,aliases:[]}]. Use a stable revision counter that changes on "
            "meaningful interaction state changes, never every frame. Call await router.submit(text) once, "
            "router.select(id) for buttons and router.cancel() on reset. It returns the applied ID or null. "
            "Do not apply the returned ID again. Ask for clarification on null."
        )
    else:
        commands = (
            "For existing bundles use await ai.choose({input,actions,context}) for unmatched text. "
            "Map unique labels to IDs. Recheck the action list and revision after awaiting. "
            "On null ask for clarification. Never import a missing helper."
        )
    return "\n".join([rules()["integration"], commands, *rows("browser_ai_patterns.jsonl", "advice"),
                      *rows("browser_ai_playtests.jsonl", "check")])


def verify_local(game):
    """Test a trusted copy in a fresh browser. Never execute the game HTML."""
    tools = Path(os.getenv("LOCAL_MCP_ROOT") or "~/local_MCP_tools").expanduser().resolve()
    script = """
import json, sys
from pathlib import Path
sys.path.insert(1, sys.argv[2])
from browser_ai.probe import check
from browser_game_host import webgpu_launch_args
# Older Studio probes launch Chromium internally with no launch-options
# parameter. Supply defaults only in this disposable diagnostic process.
if args := webgpu_launch_args():
    from functools import partialmethod
    from playwright.sync_api import BrowserType
    BrowserType.launch = partialmethod(BrowserType.launch, args=args + ["--use-angle=vulkan"])
try:
    result = check(Path(sys.argv[1]), real=True)
    if not result['ok']:
        raise RuntimeError(f"Local inference checks failed: {result}")
    print(json.dumps(dict(ok=True, commands=result.get("commands"), **result["info"])))
except Exception as exc:
    print(json.dumps(dict(ok=False, error=str(exc) or type(exc).__name__)))
"""
    try:
        proc = subprocess.run([sys.executable, "-c", script, str(game.resolve()),
                               str(Path(__file__).resolve().parent)],
                              cwd=tools, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr.strip() or f"Probe exited {proc.returncode}")
        return json.loads(proc.stdout)
    except (OSError, RuntimeError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}

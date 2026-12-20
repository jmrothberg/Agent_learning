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


def planning():
    return [rules()["planning"], *rows("browser_ai_playtests.jsonl", "check")]


def prepare(game):
    """Stage trusted support files only. Never import or run a generated game's scripts."""
    tools = Path(os.getenv("LOCAL_MCP_ROOT") or "~/local_MCP_tools").expanduser().resolve()
    if not (tools / "browser_ai/__main__.py").is_file():
        raise RuntimeError("Update ~/local_MCP_tools and run ./setup.sh for browser AI.")
    result = subprocess.run([sys.executable, "-m", "browser_ai", "install", str(game.resolve())],
                            cwd=tools, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Browser AI installation failed")
    return "\n".join([rules()["integration"], *rows("browser_ai_patterns.jsonl", "advice"),
                      *rows("browser_ai_playtests.jsonl", "check")])

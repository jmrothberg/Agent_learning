"""Curated cross-session library of game-build prompts.

`memory/prompt_library.jsonl` holds one JSON object per line:

    {"n": 1, "name": "street-fighter", "title": "Street Fighter",
     "tags": [...], "prompt": "Build a …", "prompt_640": "Build a … TARGET=/640 …"}

`prompt` = complete shared gameplay, controls, progression and visual brief.
`browser_delivery` and `p800_delivery` = optional player-facing differences only.
`prompt_640` = JMR native single-file /640 path (pixel maps, no sidecars).
`/640png` = same JMR walls as `/640` (no three.js/CDN/WebGL) but art is
handled by the active target instructions, separately from the editable draft.

The TUI `/games` command lists them by number; `/games <N>` loads prompt #N
into the input box (press Enter to build). When `/640` or `/640png` is on,
`/games N` prefers the JMR-native wording. Hand-curated like
`memory/playbook.jsonl`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

_REL = Path("memory") / "prompt_library.jsonl"

# Only batch tools need the target marker. The editor already knows the mode.
_TARGET_640_RE = re.compile(r"\s*TARGET=/640(?:png)?\s*$")


def _resolve_path(path: str | Path | None) -> Path:
    if path is not None:
        return Path(path)
    # Match memory.py's convention: cwd-relative `memory/` for a normal run.
    cwd_path = _REL
    if cwd_path.exists():
        return cwd_path
    # Fallback: alongside this module, so it loads regardless of cwd.
    return Path(__file__).resolve().parents[1] / _REL


def load_prompt_library(path: str | Path | None = None) -> list[dict]:
    """Return the curated prompts sorted by number.

    Each entry is a dict with at least `n` (int) and `prompt` (str); `title`
    defaults to `name` then `#n`. Malformed lines are skipped, not fatal —
    a broken line never blocks the rest of the library.
    """
    p = _resolve_path(path)
    if not p.exists():
        return []
    out: list[dict] = []
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        if not isinstance(rec.get("n"), int) or not str(rec.get("prompt", "")).strip():
            continue
        rec.setdefault("title", rec.get("name") or f"#{rec['n']}")
        out.append(rec)
    out.sort(key=lambda r: r["n"])
    return out


def get_prompt(n: int, path: str | Path | None = None) -> dict | None:
    """Return the library entry numbered `n`, or None if absent."""
    for rec in load_prompt_library(path):
        if rec["n"] == n:
            return rec
    return None


def _prompt_640_to_640png(text: str) -> str:
    """Keep the art direction. The active system instructions handle sheet packing."""
    body = _TARGET_640_RE.sub("", text).rstrip()
    body = re.sub(r"\bFOR /640\b", "for /640png", body, flags=re.I)
    return body + " TARGET=/640png"


def _with_delivery(rec: dict, key: str) -> str:
    brief = rec["prompt"].strip()
    delivery = str(rec.get(key) or "").strip()
    # A saved brief may already end with its complete delivery instructions.
    if not delivery or brief == delivery or brief.endswith("\n" + delivery):
        return brief
    return brief + "\n" + delivery


def effective_prompt(
    rec: dict, *, simulator_mode: bool = False, jmr_png_mode: bool = False, p800_mode: bool = False,
) -> str:
    """Goal text for a library entry.

    `/640` (simulator): prefer `prompt_640` when present so arcade pixel-map
    goals replace video/CDN/asset-pipeline wording.
    `/640png`: same `prompt_640` base (no three.js / CDN / WebGL) with the
    target marker used by batch jobs. Tool choices stay in planner context.
    Browser and P800 start with the same complete brief. Only delivery differs.
    Browser-only entries must explicitly opt into P800.
    """
    if p800_mode:
        if rec.get("browser_only") and not rec.get("p800_enabled"):
            return ""
        return _with_delivery(rec, "p800_delivery")
    if rec.get("browser_only") and (simulator_mode or jmr_png_mode):
        return ""
    if jmr_png_mode:
        alt = rec.get("prompt_640")
        if isinstance(alt, str) and alt.strip():
            return _prompt_640_to_640png(alt)
        # No prompt_640: fall back to media prompt (system still enforces
        # JMR walls); prefer not inventing sheet goals from CDN wording.
        return str(rec.get("prompt") or "").strip()
    if simulator_mode:
        alt = rec.get("prompt_640")
        if isinstance(alt, str) and alt.strip():
            return alt.strip()
    return _with_delivery(rec, "browser_delivery")

def player_draft(rec: dict, **modes) -> str:
    """Keep batch routing metadata out of the editable request."""
    goal = effective_prompt(rec, **modes)
    if modes.get("simulator_mode") or modes.get("jmr_png_mode"):
        return _TARGET_640_RE.sub("", goal)
    return goal


def catalog_record(goal: str, *, p800_mode: bool = False) -> dict:
    """Recover planner metadata for an exact saved brief without guessing by title."""
    goal = goal.strip()
    if goal:
        for row in load_prompt_library():
            if effective_prompt(row, p800_mode=p800_mode) == goal:
                return row
    return {}

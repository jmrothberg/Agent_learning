"""Curated cross-session library of game-build prompts.

`memory/prompt_library.jsonl` holds one JSON object per line:

    {"n": 1, "name": "street-fighter", "title": "Street Fighter",
     "tags": [...], "prompt": "Build a …", "prompt_640": "Build a … TARGET=/640 …"}

`prompt` = complete shared gameplay, controls, progression and visual brief.
`browser_delivery` and `p800_delivery` = optional platform instructions only.
`prompt_640` = JMR native single-file /640 path (pixel maps, no sidecars).
`/640png` = same JMR walls as `/640` (no three.js/CDN/WebGL) but art is
generated STEM-N.png sheets via `jmr:spr:N` — derived from `prompt_640`.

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

# Shared TARGET footers on every prompt_640 line. /640png keeps the same
# JMR walls (no CDN/WebGL/three.js) but swaps pixel-map art for STEM-N sheets.
_TARGET_640_RE = re.compile(r"TARGET=/640\b.*$", re.S)
# The runtime and sheet addressing rules belong to the JMR support material.
_TARGET_640PNG = (
    "TARGET=/640png JMR native. Deliver one 640×480 HTML file with no CDN, "
    "fetch, WebGL or three.js. Supply <assets> for each pose, grouped into at "
    "most 16 STEM-N.png sheets. Give each pose its actual on-screen size. "
    "Keep the artwork crisp, show real characters instead of placeholder boxes "
    "and let them move smoothly across the edges of the screen. Keep the HUD "
    "readable on the canvas. Avoid black flashes. Leave out sound and video."
)
_TARGET_640PNG_WIREFRAME = (
    "TARGET=/640png JMR native. Deliver one 640×480 HTML file with no CDN, "
    "fetch, WebGL or three.js. Use crisp 2D wireframe lines and a readable "
    "HUD on the canvas. Leave out sprite sheets, sound and video."
)


def _resolve_path(path: str | Path | None) -> Path:
    if path is not None:
        return Path(path)
    # Match memory.py's convention: cwd-relative `memory/` for a normal run.
    cwd_path = _REL
    if cwd_path.exists():
        return cwd_path
    # Fallback: alongside this module, so it loads regardless of cwd.
    return Path(__file__).resolve().parent / _REL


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
    """Same /640 game rules; rewrite art contract to STEM-N.png sheets.

    Starts from `prompt_640` so Doom/Minecraft never pull the media
    three.js CDN wording. Softens in-body pixel-map language, then applies
    the sheet TARGET footer last so body rewrites cannot mangle it.
    """
    body = (text or "").strip()
    if not body:
        return body
    # Drop old /640 TARGET before body rewrites.
    body = _TARGET_640_RE.sub("", body).rstrip()
    body = re.sub(r"\bFOR /640\b", "FOR /640png", body, flags=re.I)
    # Vector-stroke class: PNG sheets + "Emit <assets>" contradict 2D line
    # art (BATTLE10). Keep strokes; do not rewrite to the sprite TARGET.
    if "wireframe" in body.lower():
        return (body + " " + _TARGET_640PNG_WIREFRAME).strip()
    replacements = (
        (r"\bpixel-map(?:s)?\b", "PNG-sheet"),
        (r"\bpixel maps?\b", "PNG sheets"),
        (r"\bPIXEL MAPS\b", "PNG SHEETS"),
        (r"\bpixel sprites?\b", "PNG sprites"),
        (r"\bpixel art\b", "sheet art"),
        (r"\bpixel poses?\b", "sheet poses"),
        (r"\bpixel tiles?\b", "sheet tiles"),
        (
            r"Do NOT emit assets, sounds, or videos tags",
            "Emit <assets> for sheets; do NOT emit sounds or videos tags",
        ),
        (
            r"do NOT emit assets, sounds, or videos tags",
            "emit <assets> for sheets; do NOT emit sounds or videos tags",
        ),
    )
    for pat, repl in replacements:
        body = re.sub(pat, repl, body, flags=re.I)
    return (body + " " + _TARGET_640PNG).strip()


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
    TARGET/art lines rewritten for STEM-N.png + jmr:spr:N sheets.
    Browser and P800 start with the same complete brief. Only delivery differs.
    Browser-only entries must explicitly opt into P800.
    """
    if p800_mode:
        if rec.get("browser_only") and not rec.get("p800_enabled"):
            return ""
        goal = _with_delivery(rec, "p800_delivery")
        if method := rec.get("p800_art_mode"):
            goal += f" Artwork method: {method}."
        if reference := rec.get("p800_art_reference"):
            goal += f" Art reference: {reference}."
        if outline := rec.get("p800_outline") or rec.get("expect", {}).get("outline"):
            goal += " Game class: " + outline.removeprefix("outline-") + "."
        return goal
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

"""Shared game-rendering-modality detection (single source of truth).

Both the planner (`prompts_v1.py`) and the memory retriever (`memory.py`)
need to classify a goal's rendering MODALITY (is this a 3D/first-person
game?). They used to keep two private copies of the 3D keyword set and the
`_detect_3d_intent` function, with a hand-written "keep in sync if either
side changes" comment — i.e. a drift hazard. If the two copies disagreed,
the planner and the skeleton/outline retrieval would classify the same goal
differently and the WRONG template could fire.

This module is the one shared copy so they cannot diverge. It is genre-free
per the repo standing rule: these tokens describe rendering SHAPE
(first-person, voxel, raycaster), never subject matter (no game titles).
Self-contained — imports nothing from prompts_v1 / memory, so there is no
import cycle.
"""
from __future__ import annotations

import re

# 3D rendering modality. Genre-free rendering-MODALITY tokens only — specific
# 3D game TITLES (doom, wolfenstein, minecraft) live in the data layer
# (memory/visual_playtests.jsonl strong_hooks), which routes them via
# _recipe_routed_skeleton. Project rule: no hardcoded genre/title lists.
THREE_D_KEYWORDS: frozenset[str] = frozenset({
    "3d", "three", "threejs",
    "first-person", "firstperson", "fps",
    "raycaster", "raycasting", "raycast",
    "voxel", "voxels",
    "perspective",
})

# Words that negate ANY 3D keyword right after them ("no three.js",
# "not first-person", "no 3d"). Generic token-level guard used inside
# detect_3d_intent; complements the phrase-level regex strip below.
_NEGATION_WORDS: frozenset[str] = frozenset({
    "no", "not", "without", "never", "non",
})

# DIGDUGD2 20260905_153855: /640png TARGET says "no three.js"; tokenize
# ("three" + join "three"+"js") hit _MODALITY_MIN_HITS and seeded the
# three.js skeleton. A prohibition is not 3D intent.
_NEGATED_THREEJS_RE = re.compile(
    r"\b(?:not|no|never|without)\s+three(?:\.js|js)?\b", re.I,
)
_NEGATED_WEBGL_RE = re.compile(
    r"\b(?:not|no|never|without)\s+webgl\b", re.I,
)


def strip_negated_webgl_threejs(goal: str) -> str:
    """Remove 'no/not/never/without three.js|webgl' so detectors see intent."""
    s = _NEGATED_THREEJS_RE.sub(" ", goal or "")
    return _NEGATED_WEBGL_RE.sub(" ", s)


def jmr_target_forbids_webgl(goal: str) -> bool:
    """True when the goal is a JMR /640 or /640png target (no WebGL)."""
    gl = (goal or "").lower()
    return "target=/640" in gl or "jmr native" in gl


def flat_view(goal: str) -> bool:
    """An explicit flat view takes priority over inferred genre or title."""
    text = re.sub(r"\b(?:no|not|without|avoid)\s+2d\b", "", goal or "", flags=re.I)
    return bool(re.search(r"\b(?:2d|two[- ]dimensional|no 3d|canvas 2d only)\b", text, re.I)
                and not re.search(r"\b(?:true 3d|3d (?:world|camera|scene|environment))\b", text, re.I))


def library_restricted(goal: str) -> bool:
    return bool(re.search(
        r"\b(?:(?:no|without|avoid|don['’]t use|do not use) (?:external |third.party |any |js |javascript )*"
        r"(?:libraries|libs|frameworks?|dependencies)|(?:pure|plain|vanilla) (?:js|javascript|canvas)|"
        r"canvas(?: 2d)? only|dependency[- ]free)\b", goal or "", re.I))


def allow_three(goal: str) -> bool:
    return not (flat_view(goal) or library_restricted(goal) or jmr_target_forbids_webgl(goal)
                or re.search(r"\b(?:(?:no|not|without|avoid|don['’]t use|do not use) (?:three[ .]?js|webgl)"
                             r"|phaser|pixi(?:\.?js)?|babylon[ .]?js|raw webgl)\b", goal or "", re.I))


def camera_brief(goal: str) -> str:
    """Visible depth cues for moving viewpoints. This never chooses a renderer."""
    text = strip_negated_webgl_threejs(goal or "").lower()
    if re.search(r"\b(?:fixed camera|top[- ]down|overhead view|side[- ]scroll(?:er|ing)|isometric)\b", text):
        return ""
    if re.search(r"\b(?:coast-road|road|track|circuit|traffic|drift|car|driving)\b", text) and re.search(
        r"\b(?:rac(?:e|er|ing)|mode 7|chase camera|receding|cockpit)\b", text
    ):
        return ("Keep the requested driving view. Show turns ahead, road markings sweeping past, "
                "and traffic growing on approach. The visible lane edges must match where I can drive.")
    if re.search(r"\b(?:no|without|avoid) (?:a )?(?:first|third)[- ]person\b", text):
        return ""
    if re.search(r"\b(?:first[- ]person|voxel sandbox|raycast(?:ing|er))\b", text) or (
        "pointer-lock" in text and re.search(r"\b(?:voxel|center-ray)\b", text)
    ):
        return ("Show the world from eye level. Turning reveals new scenery. Moving forward brings nearby "
                "edges past me faster than distant landmarks. Solid surfaces hide what is behind them.")
    if re.search(r"\b(?:third[- ]person|follow camera|chase camera)\b", text):
        return ("Keep the player and the next destination in view through turns. Show height and distance "
                "with ground contact, changing scale and nearby objects passing the camera.")
    return ""


def detect_3d_intent(goal: str) -> list[str]:
    """Return a list of 3D-modality keywords found in `goal`. Empty list
    means the goal is plain 2D / DOM-only and needs no 3D nudge.
    Single-token matches; multi-token phrases like "first person" are
    detected by joining adjacent words and checking the joined form.

    Tokenizer keeps digits so "3D" is matched as "3d" (not stripped to
    "d"). Lowercased so the keyword set can stay all-lowercase.
    """
    if not goal or flat_view(goal):
        return []
    goal = strip_negated_webgl_threejs(goal)
    words = [w.lower() for w in re.findall(r"[a-zA-Z0-9]+", goal)]
    # Negation guard (DIGDUGDI 20260910_162103): the /640png JMR suffix says
    # "no WebGL, no three.js" and that tokenized to three + threejs, routing
    # a 2D Dig Dug to canvas_3d_basic.html (sim=1.00) and tagging every
    # /640png retrieval with 3D modality tokens. A keyword directly after a
    # negation word is NOT a 3D request — skip it (and the join starting at it).
    negated = {
        i for i in range(1, len(words)) if words[i - 1] in _NEGATION_WORDS
    }
    out: list[str] = []
    seen: set[str] = set()
    # Single-word match.
    for i, w in enumerate(words):
        if i in negated:
            continue
        if w == "three" and (i + 1 == len(words) or words[i + 1] != "js"):
            continue
        if w in THREE_D_KEYWORDS and w not in seen:
            seen.add(w)
            out.append(w)
    # Two-word join match for "first person", "doom like", etc.
    for i in range(len(words) - 1):
        if i in negated:
            continue
        j = words[i] + words[i + 1]
        if j in THREE_D_KEYWORDS and j not in seen:
            seen.add(j)
            out.append(j)
        # And with hyphen variant
        jh = words[i] + "-" + words[i + 1]
        if jh in THREE_D_KEYWORDS and jh not in seen:
            seen.add(jh)
            out.append(jh)
    return out


# Wireframe-vector goal hooks — mirrors memory._detect_wireframe_vector_intent
# without importing memory (no cycle).
_WIREFRAME_VECTOR_PHRASES: frozenset[str] = frozenset({
    "vector line", "line art",
})


def detect_wireframe_navigation_intent(goal: str) -> bool:
    """True when goal describes 2D canvas wireframe FPS, not three.js WebGL."""
    if not goal:
        return False
    gl = goal.lower()
    if "wireframe" in gl:
        return True
    words = re.findall(r"[a-zA-Z]+", gl)
    for i in range(len(words) - 1):
        j = words[i] + " " + words[i + 1]
        if j in _WIREFRAME_VECTOR_PHRASES:
            return True
    if "line art" in gl and "vector" in gl:
        return True
    # Phase 3: battlezone/trench (+ tank) from recipe disambiguation_signals.
    from memory import recipe_disambiguation_signals

    wf_sigs = recipe_disambiguation_signals("canvas-vector-wireframe")
    if "tank" in gl and any(s in gl for s in wf_sigs):
        return True
    return False


def detect_fps_navigation_modality(
    *,
    goal: str = "",
    code: str = "",
    active_skeleton: str | None = None,
) -> str:
    """Classify first-person navigation basis for probes and playbook gating.

    Returns one of: ``threejs``, ``wireframe``, ``mode7``, or ``""``.
    """
    src = code or ""
    gl = (goal or "").lower()
    skel = (active_skeleton or "").lower()

    if (
        "strokeSeg" in src
        or "vector_wireframe" in skel
        or "wireframe" in skel
        or detect_wireframe_navigation_intent(goal)
    ):
        return "wireframe"

    if "mode7" in skel or "mode7" in src.lower() or "mode-7" in gl or "mode7" in gl:
        return "mode7"

    if (
        "canvas_3d" in skel
        or "voxel" in skel
        or "THREE." in src
        or "PerspectiveCamera" in src
    ):
        return "threejs"

    # A flat renderer can project a road, a board, or an arena in perspective.
    if set(detect_3d_intent(goal)) - {"perspective"}:
        return "threejs"

    return ""

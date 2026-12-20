"""Read-only game planning shared by the native harness and Studio.

The visual matcher supplies the mechanic. A presentation constraint can
change the renderer independently, e.g. a grid puzzle in a spatial world.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import browser_ai_support
from memory import GameMemory, VisualPlaytestRecipe, find_best_visual_playtest
from modality import allow_three, flat_view, library_restricted

ROOT = Path(__file__).resolve().parents[1] / "memory"
FRAMEWORK = re.compile(r"\b(?:phaser|pixi(?:\.?js)?|three[ .]?js|webgl|babylon[ .]?js|matter[ .]?js|rapier|p5\.js)\b", re.I)
MOTION = re.compile(r"\b(?:movement|motion|animated|timing|jump\w*|platform\w*|collis\w*|walk\w*|running|racing)\b", re.I)


@dataclass(frozen=True)
class Guidance:
    category: str = ""
    mechanic: str = ""
    advice: str = ""
    checks: tuple[str, ...] = ()
    helpers: tuple[str, ...] = ()
    spatial: bool = False
    motion: bool = False
    browser_ai: bool = False

    def notes(self, *, web=False):
        extra = browser_ai_support.planning() if self.browser_ai else []
        if self.browser_ai and web:
            extra.append("Use browser_ai_models, install_browser_ai and configure_browser_ai for this game folder. Run test_browser_ai and distinguish simulated from real checks.")
        if not self.category:
            return extra
        label = self.category
        if self.mechanic:
            label += " / " + self.mechanic.replace("-", " ")
        result = [f"Suggested approach ({label}). Follow the requested constraints and existing project first."]
        if self.advice:
            result.append(self.advice)
        result.extend(self.checks)
        if web and self.helpers:
            result.append("Optional reusable examples via studio_search_memory by exact ID: " + ", ".join(self.helpers))
        return result + extra


def select(goal: str, root: Path = ROOT) -> Guidance:
    """No model, title-to-solution table, expected results or generated files."""
    ai = browser_ai_support.requested(goal)
    try:
        groups = json.loads((root / "browser_tools.json").read_text(encoding="utf-8"))
        # Loading live memory bootstraps writable directories. Planning reads
        # only the shared catalog, even in a read-only installation.
        recipes = GameMemory(root)._load_opening_book_file(
            root / "visual_playtests.jsonl", source_tier="root", cls=VisualPlaytestRecipe)
        recipe, _ = find_best_visual_playtest(recipes, goal=goal)
        key = (recipe.recipe.get("outline_id") or "").removeprefix("outline-") if recipe else ""
        by_outline = {name: group for group in groups for name in group.get("outlines", {})}
        hits = [group for group in groups if any(
            re.search(r"\b(?:" + term + r")\b", goal, re.I) for term in group["patterns"])]
        primary = by_outline.get(key)
        spatial_group = by_outline.get("voxel-sandbox")
        vector = by_outline.get("vector-wireframe")
        flat = flat_view(goal)
        if flat or re.search(r"\b(?:no|avoid|without|not) 3d\b", goal, re.I):
            hits = [g for g in hits if g is not spatial_group]
        if primary is None or key == "controllable-canvas-game":
            primary = next(iter(hits), primary)
        if primary is None:
            return Guidance(browser_ai=ai)
        render = primary
        if vector in hits or key == "vector-wireframe":
            render = vector
        elif spatial_group in hits or (not flat and re.search(r"\bthree[ .]?js\b", goal, re.I)):
            render = spatial_group or primary
        elif flat and key in {"space-trading", "racing-perspective"}:
            render = by_outline["controllable-canvas-game"]
        spatial = render is spatial_group and allow_three(goal)
        advice = render["advice"]
        if library_restricted(goal):
            advice = "Use built-in browser APIs and keep the requested dependency limits."
        elif FRAMEWORK.search(goal):
            advice = "Honor the requested graphics stack and exclusions."
        checks = list(dict.fromkeys(g["check"] for g in (primary, render) if g.get("check")))
        helpers = list(primary.get("outlines", {}).get(key, ()))
        if re.search(r"\b(?:touch|phone|mobile|tablet|touchscreen)\b", goal, re.I):
            helpers.insert(0, "mobile-touch-dpad")
        if re.search(r"\b(?:rigid bodies|physics|bounc\w+|collisions?)\b", goal, re.I):
            helpers.append("fixed-timestep-game-loop")
            if spatial and not FRAMEWORK.search(goal):
                advice += " Consider Rapier for 3D rigid-body contacts."
        motion = bool(MOTION.search(goal)) or any(h in helpers for h in (
            "fixed-timestep-game-loop", "aabb-collision-resolve", "projectile-pool",
            "sprite-atlas-animator", "damped-smooth-follow", "circle-bounce-resolve"))
        return Guidance(render["category"], key, advice, tuple(checks),
                        tuple(dict.fromkeys(helpers))[:3], spatial, motion, ai)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, re.error):
        # Optional data may be absent during installation or updates.
        return Guidance(browser_ai=ai)

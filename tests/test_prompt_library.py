"""Tests for the curated /games prompt library (prompt_library.py + the
shipped memory/prompt_library.jsonl)."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from prompt_library import load_prompt_library, get_prompt, catalog_record, player_draft  # noqa: E402


def test_both_targets_keep_the_complete_shared_brief():
    from prompt_library import effective_prompt

    for row in load_prompt_library(_SHIPPED):
        assert "prompt_800" not in row
        brief = row["prompt"].strip()
        browser = effective_prompt(row)
        prompt = effective_prompt(row, p800_mode=True)
        browser_delivery = row.get("browser_delivery", "")
        if browser_delivery:
            assert browser.endswith("\n" + browser_delivery)
            assert browser.count(browser_delivery) == 1
            assert browser in (brief, brief + "\n" + browser_delivery)
        else:
            assert browser == brief
        if row.get("browser_only") and not row.get("p800_enabled"):
            assert prompt == ""
            continue
        assert prompt.startswith(brief), row["name"]
        assert prompt.count(brief) == browser.count(brief) == 1
        # Never remove wording from the saved brief. Check that the P800
        # renderer adds no browser directives, including a second copy.
        shared = brief.removesuffix("\n" + browser_delivery) if browser_delivery else brief
        checked = shared + prompt[len(brief):]
        assert not any(term in checked.lower() for term in (
            "three.js", "phaser", "pixijs", "webgl", "pointer-lock", "video", "cdn", "<sounds>",
        )), row["name"]
        if delivery := row.get("p800_delivery"):
            assert prompt.startswith(brief + "\n" + delivery)
            assert delivery not in browser
        # Art and evaluation metadata remain available to the agent outside the draft.
        assert catalog_record(prompt, p800_mode=True)["n"] == row["n"]
        assert "Game class:" not in prompt and "Art reference:" not in prompt
        assert "Artwork method:" not in prompt
        assert "<done/>" not in prompt
        if row["name"] == "asteroids":
            assert "deep, uneven notches" in prompt

_REPO = Path(__file__).parent.parent
_SHIPPED = _REPO / "memory" / "prompt_library.jsonl"


def test_shipped_library_loads_and_is_numbered_contiguously():
    games = load_prompt_library(_SHIPPED)
    assert len(games) == 68
    # Numbered 1..N with no gaps, sorted.
    assert [g["n"] for g in games] == list(range(1, len(games) + 1))


def test_showcase_genres_present():
    """Beyond the arcade classics, the library must cover the genres the
    agent has dedicated recipes+outlines+skeletons for (2026-05-31 audit)."""
    names = {g["name"] for g in load_prompt_library(_SHIPPED)}
    for genre in ("doom", "quake", "minecraft", "outrun", "chess", "zelda", "monkey-island"):
        assert genre in names, f"missing showcase genre: {genre}"
    assert "dragons-lair" in names
    for vector_game in ("battlezone", "star-wars"):
        assert vector_game in names, f"missing vector wireframe game: {vector_game}"


def test_first_three_are_the_named_games():
    games = load_prompt_library(_SHIPPED)
    by_n = {g["n"]: g for g in games}
    assert by_n[1]["name"] == "street-fighter"
    assert by_n[2]["name"] == "donkey-kong"
    assert by_n[3]["name"] == "centipede"


def test_every_entry_has_title_and_nonempty_prompt():
    for g in load_prompt_library(_SHIPPED):
        assert g.get("title")
        assert isinstance(g["prompt"], str) and len(g["prompt"]) > 40


def test_prompt_640_keeps_first_person_view_for_wireframe_games():
    """BATTLEZ2 20260905_112313: the /640 short prompt said only "2D
    wireframe vector tank"; the planner read "2D" literally ("top-down?")
    and built a top-down game (5/6 probes green). The full prompt's
    class-defining clause — FIRST-PERSON, horizon — must survive the /640
    (and therefore /640png) shortening for every first-person vector game.
    Doom/Minecraft deliberately switch to top-down for /640 and say so;
    they are not first-person in `prompt_640` by design.
    """
    for g in load_prompt_library(_SHIPPED):
        full = (g.get("prompt") or "").lower()
        short = (g.get("prompt_640") or "").lower()
        if not short or "wireframe" not in full or "first-person" not in full:
            continue
        assert "first-person" in short, f"{g['name']}: prompt_640 lost first-person"
        assert "top-down" in short or "horizon" in short or "ahead" in short, (
            f"{g['name']}: prompt_640 should spell out the 3D view (horizon/ahead) "
            "or forbid top-down"
        )


def test_character_prompts_name_action_poses():
    """The animation showcase prompts must enumerate the poses so the
    multi-frame planner generates a frame per named action up front."""
    by_name = {g["name"]: g for g in load_prompt_library(_SHIPPED)}
    sf = by_name["street-fighter"]["prompt"].lower()
    for pose in ("idle", "punch", "kick", "jump", "duck", "fireball"):
        assert pose in sf, f"street-fighter prompt missing '{pose}'"


def test_get_prompt_by_number():
    g = get_prompt(1, _SHIPPED)
    assert g is not None and g["name"] == "street-fighter"
    assert get_prompt(999, _SHIPPED) is None


def test_every_entry_has_prompt_640_for_simulator():
    """/640 mode needs a pixel-map variant for every curated game."""
    from prompt_library import effective_prompt

    for g in load_prompt_library(_SHIPPED):
        if g.get("browser_only"):
            continue
        p640 = g.get("prompt_640")
        assert isinstance(p640, str) and len(p640) > 40, g["name"]
        assert "TARGET=/640" in p640 or "pixel" in p640.lower(), g["name"]
        assert "image-to-video" not in p640.lower()
        # Forbid requiring media tags (footer says do NOT emit them).
        assert "emit <assets>" not in p640.lower()
        assert "generate video" not in p640.lower()
        # /640png blitSpr is 1:1 — each library goal states on-screen px sizes.
        assert "On-screen sizes:" in p640, g["name"]
        # Media prompt kept intact for non-/640 runs.
        assert g["prompt"].startswith(("Build a ", "Build an ", "Build the "))
        assert effective_prompt(g, simulator_mode=True) == p640.strip()
        assert effective_prompt(g, simulator_mode=False).startswith(g["prompt"].strip())


def test_all_editable_drafts_keep_tool_selection_out_of_player_text():
    import re
    from prompt_library import effective_prompt

    tool = re.compile(r"\b(?:three[ .]?js|phaser|pixi(?:\.?js)?|webgl|webgpu|rapier|blender|cdn|"
                      r"jmr|ku5p|canvas|pngs?|harness|javascript|html|ogg)\b|"
                      r"TARGET=/|<(?:assets|sounds|videos|patch)>|Game class:|Artwork method:", re.I)
    for row in load_prompt_library(_SHIPPED):
        for modes in ({}, {"p800_mode": True}, {"simulator_mode": True}, {"jmr_png_mode": True}):
            draft = player_draft(row, **modes)
            assert not tool.search(draft), (row["n"], modes, tool.search(draft))
            if modes.get("jmr_png_mode") and draft:
                assert effective_prompt(row, **modes).endswith("TARGET=/640png")
            if modes.get("simulator_mode") and draft:
                assert effective_prompt(row, **modes).endswith("TARGET=/640")
    assert catalog_record("My own game with a similar name", p800_mode=True) == {}


def test_prompt_640_fieldrunners_demands_pixel_sprites_not_boxes():
    by_name = {g["name"]: g for g in load_prompt_library(_SHIPPED)}
    p = by_name["tower-defense-openfield"]["prompt_640"].lower()
    assert "pixel" in p
    assert "colored squares" in p or "not colored" in p
    assert "generate <assets>" not in p
    # 2026-08-29: avoid PAL2/PAL3 clone loops on local first builds.
    assert "one shared palette" in p or "pal2" in p
    assert "angle sheets" not in p or "do not emit" in p


def test_chess_prompts_require_2d_and_ply_keys():
    by_name = {g["name"]: g for g in load_prompt_library(_SHIPPED)}
    chess = by_name["chess"]
    for key in ("prompt", "prompt_640"):
        p = chess[key].lower()
        assert "2d" in p, key
        assert "ply" in p, key
        assert "[" in chess[key] or "bracket" in p, key
    assert "default" in chess["prompt"].lower() or "default" in chess["prompt_640"].lower()


def test_prompt_640_strips_video_pipeline_from_fighters():
    by_name = {g["name"]: g for g in load_prompt_library(_SHIPPED)}
    for name in ("street-fighter", "mortal-kombat", "super-mario"):
        p = by_name[name]["prompt_640"]
        assert "image-to-video" not in p.lower()
        assert "generate video cutscenes" not in p.lower()


def test_malformed_lines_are_skipped(tmp_path: Path):
    p = tmp_path / "lib.jsonl"
    p.write_text(
        '{"n": 1, "name": "a", "prompt": "build a"}\n'
        "not json at all\n"
        '{"n": 2, "prompt": ""}\n'              # empty prompt -> skipped
        '{"name": "c", "prompt": "no number"}\n'  # missing n -> skipped
        '{"n": 3, "name": "c", "prompt": "build c"}\n',
        encoding="utf-8",
    )
    games = load_prompt_library(p)
    assert [g["n"] for g in games] == [1, 3]
    assert games[0]["title"] == "a"  # title defaults to name


def test_missing_file_returns_empty(tmp_path: Path):
    assert load_prompt_library(tmp_path / "nope.jsonl") == []


def test_prompts_use_direct_openers_no_style_hedging():
    """The menu sends a direct build request for each target."""
    hedging_tokens = ("should", "try to", "strongly prefer")
    for g in load_prompt_library(_SHIPPED):
        for key in ("prompt", "prompt_640", "p800_delivery", "browser_delivery"):
            text = g.get(key, "").lower()
            assert "inspired" not in text and "-style" not in text, (g["name"], key)
        prompt = g["prompt"]
        assert prompt.startswith(("Build ", "Make ")), g["name"]
        first_sentence = prompt.split(".")[0]
        low_first = first_sentence.lower()
        assert "-style" not in low_first, (
            f"#{g['n']} {g['name']}: first sentence contains '-style'"
        )
        assert " style " not in low_first, (
            f"#{g['n']} {g['name']}: first sentence contains ' style '"
        )
        head = prompt[:120].lower()
        for tok in hedging_tokens:
            assert tok not in head, (
                f"#{g['n']} {g['name']}: hedging token {tok!r} in first 120 chars"
            )


def test_named_games_lead_with_their_titles_across_targets():
    from prompt_library import effective_prompt

    rows = load_prompt_library(_SHIPPED)
    assert len({r["name"] for r in rows}) == len(rows)
    titles = {
        18: "Super Mario", 23: "OutRun", 25: "Zelda", 26: "Monkey Island",
        27: "Dragon's Lair", 34: "Klondike Solitaire", 47: "Bejeweled",
        49: "Fieldrunners", 50: "Prince of Persia", 51: "Metal Slug",
        52: "Mortal Kombat", 53: "Rampage", 55: "Doom", 56: "Minecraft",
        57: "Ridge Racer", 58: "Super Mario 64", 59: "Donkey Kong", 60: "Pac-Man",
        61: "Super Mario Bros.", 62: "Street Fighter", 63: "OutRun", 64: "Gauntlet",
        65: "Quake", 66: "Quake", 67: "Star Wars",
    }
    for row in rows:
        title = titles.get(row["n"])
        if not title:
            continue
        if row["n"] >= 55 and row["n"] != 65:
            assert row["title"] == title
        for mode in ({}, {"p800_mode": True}, {"simulator_mode": True}, {"jmr_png_mode": True}):
            goal = effective_prompt(row, **mode)
            if goal:
                assert title.rstrip(".") in goal.split(". ", 1)[0], (row["n"], mode)
                assert "Build an original game" not in goal and "Reference game:" not in goal


def test_png_conversion_preserves_game_specific_controls_and_rules():
    from prompt_library import effective_prompt

    for n, requirement in (
        (3, "Scatter mushrooms across the whole mushroom field"),
        (7, "each death loses exactly one life"),
        (12, "2–3 tiles/s"),
        (25, "left-facing walk frames"),
        (28, "Space MUST fire"),
    ):
        assert requirement in effective_prompt(get_prompt(n), jmr_png_mode=True)
    qte = effective_prompt(get_prompt(27), jmr_png_mode=True)
    assert "fair reaction window" in qte and "data:image" not in qte
    assert "NO <videos>/<assets>" not in qte


def test_player_briefs_do_not_supply_level_layouts():
    import re
    from prompt_library import effective_prompt

    rows = re.compile(r"(?m)^(?:[.#oPDH]{8,}\n){3,}")
    ramps = re.compile(r"\[\s*[.0-9]+,\s*[.0-9]+,\s*[.0-9]+,\s*(?:left|right)\]")
    for row in load_prompt_library(_SHIPPED):
        for mode in ({}, {"simulator_mode": True}, {"jmr_png_mode": True}, {"p800_mode": True}):
            goal = effective_prompt(row, **mode)
            assert not rows.search(goal) and not ramps.search(goal), (row["name"], mode)
            if row["n"] == 4:
                for requirement in ("19×15", "reach every dot", "one clearly visible door",
                                    "staggered timers", "return through the door", "tile center"):
                    assert requirement in goal, (mode, requirement)
                assert "board below" not in goal and "through D" not in goal


def test_category_helpers_allow_examples_without_reusing_the_original_levels():
    import hashlib
    import json
    import re

    # Fingerprint only the two removed answers. Other examples may use the same
    # format, dimensions or number of platforms without being the same level.
    removed = (
        (r"(?m)^[.#oPDH]{19}$", 15, "87d293231a9c8e882ea105ee4be627762f91a300066e5f6546539bd42a4000b4"),
        (r"\[[.0-9]+,[.0-9]+,[.0-9]+,(?:left|right)\]", 5, "dbb2baa10439370086d230fe0e32665347e54aed54f4d5df7e31c7494b3a209f"),
    )
    for line in (_SHIPPED.parent / "playbook.jsonl").read_text().splitlines():
        helper = json.loads(line)
        for pattern, size, digest in removed:
            matches = re.findall(pattern, helper["content"])
            for start in range(len(matches) - size + 1):
                level = "".join(matches[start:start + size])
                assert hashlib.sha256(level.encode()).hexdigest() != digest, helper["id"]


def test_player_briefs_leave_the_solution_to_the_model():
    import re
    from prompt_library import effective_prompt

    implementation = re.compile(
        r"\b(?:negamax|alpha[- ]beta|BFS|DFS|raycast(?:ing)?|lerp|scaleX|drawX|drawY|charCode|"
        r"floorTrail|rollFrame|frame counter|history trail|scissored viewport|instanced geometry)\b"
        r"|[+-]cos\b|ctx\.rotate|(?:king|man|P|Q)\s*=\s*\d|palette-index arrays", re.I)
    for row in load_prompt_library(_SHIPPED):
        for mode in ({}, {"simulator_mode": True}, {"jmr_png_mode": True}, {"p800_mode": True}):
            match = implementation.search(effective_prompt(row, **mode))
            assert not match, (row["n"], mode, match.group())


def test_quake_uses_explicit_p800_prompt_without_browser_dependencies():
    from prompt_library import effective_prompt

    quake = get_prompt(66, _SHIPPED)
    assert quake["title"] == "Quake"
    goal = effective_prompt(quake, p800_mode=True)
    assert goal.startswith(quake["prompt"])
    metadata = catalog_record(goal, p800_mode=True)
    assert metadata["p800_art_mode"] == "generated PNGs"
    assert metadata["expect"]["outline"] == "outline-3d-first-person"
    assert "disappear behind walls" in goal
    assert "local Three.js helper" not in goal
    assert not effective_prompt(quake, jmr_png_mode=True)
    assert not effective_prompt(quake, simulator_mode=True)
    assert "mouse" in effective_prompt(quake) and "fullscreen" in effective_prompt(quake)


def test_heading_game_prompts_use_arrow_turn_and_forward_backward():
    from prompt_library import effective_prompt

    mapping = "left and right arrows to turn, up to move forward, and down to move backward"
    for number in (21, 22, 28, 55, 56, 65, 66):
        row = get_prompt(number, _SHIPPED)
        native = effective_prompt(row, p800_mode=True).lower()
        browser = effective_prompt(row).lower()
        assert mapping in native, number
        assert "wasd" not in native + browser, number
        if number != 28:
            assert mapping in browser, number
    for number in (21, 28, 55, 65):
        row = get_prompt(number, _SHIPPED)
        assert mapping in effective_prompt(row, jmr_png_mode=True).lower(), number
    for number in (22, 56):
        row = get_prompt(number, _SHIPPED)
        assert "wasd" not in effective_prompt(row, jmr_png_mode=True).lower(), number


def test_gameplay_cannot_disappear_from_both_targets_together():
    from prompt_library import effective_prompt
    from prompts_v1 import build_system_prompt

    # Independent checks for rules that previously appeared in just one version.
    requirements = {
        2: ("five-floor", "every 2–3 seconds", "lands on the next floor", "scores once"),
        3: ("two live chains", "one fewer segment", "mushroom at the hit tile"),
        4: ("staggered timers", "return through the door", "leave through the door again", "tile center"),
        6: ("deep, uneven notches", "momentum", "saucer fires back"),
        23: ("time runs out", "scenery slows you down", "speed, time, and distance"),
        27: ("eight playable peril scenes", "elapsed time", "retry and deduct one life"),
        34: ("alternating colors", "empty column", "auto-flip"),
        42: ("R is a normal letter", "clickable restart", "results screen"),
        43: ("Space launches", "operate independently", "last ball drains"),
        47: ("Invalid swaps revert", "one move per valid swap", "all cascades"),
        48: ("mandatory jumps", "multi-jump chains", "king promotion"),
        49: ("128 cells", "upgrade or sell", "leaks cost lives"),
        52: ("both health bars and the timer reset",),
        56: ("inside my character", "reload", "ask before clearing"),
        57: ("checkpoints in order", "three-lap finish", "clean score and lap count"),
        58: ("moving lift that carries", "six Power Stars", "last checkpoint"),
        63: ("patch of road", "grow naturally", "steering poses"),
        65: ("L-shaped", "stop at a wall", "each Scrag once"),
        66: ("keycard", "E interacts", "defeat", "entering the next"),
        67: ("Death Star trench run", "A New Hope", "X-wing", "TIE fighters",
             "rear display", "thermal exhaust port", "proton torpedoes", "checkpoint retry"),
    }
    for row in load_prompt_library(_SHIPPED):
        for clause in requirements.get(row["n"], ()):
            assert clause in row["prompt"], (row["n"], clause)
        for size in ("small", "mid", "large"):
            system = build_system_prompt(effective_prompt(row), model_class=size)
            assert row["prompt"] in system, (row["n"], size)


def test_shared_brief_edits_reach_both_targets_without_overrides():
    from prompt_library import effective_prompt

    row = {"prompt": "Carry two lanterns across the bridge.\nRing the bell to finish.",
           "browser_delivery": "Use web rendering.", "p800_delivery": "Use native drawing."}
    for ending in ("Restart at the bridge.", "Restart at the last lit lantern."):
        row["prompt"] = row["prompt"].split(" Restart")[0] + " " + ending
        for native in (False, True):
            assert effective_prompt(row, p800_mode=native).startswith(row["prompt"] + "\n")
    row["browser_only"] = True
    assert not effective_prompt(row, p800_mode=True)


def test_cave_bundled_reference_and_manual_attachment(tmp_path):
    from types import SimpleNamespace
    import document_refs
    import prompt_references
    from prompt_library import get_prompt, player_draft

    prompt = player_draft(get_prompt(68))
    assert "without asking for a file" in prompt
    files = prompt_references.files_for(prompt)
    assert files["adventure.yaml"].parent.name == "open-adventure-1.20"
    assert "COPYING" in files
    assert "reference.json" in prompt_references.stage(prompt, tmp_path)
    path = tmp_path / "adventure.yaml"
    path.write_text("locations: [road]")
    agent = SimpleNamespace(_document_paths=document_refs.collect([path], {}))
    assert "locations: [road]" in document_refs.preview(agent)
    assert "road" in document_refs.read(agent, file="attached/adventure.yaml")["text"]


def test_source_attachment(tmp_path, monkeypatch):
    import asyncio
    import json
    from types import SimpleNamespace

    import pytest

    import prompt_references
    import studio_workflow
    from browser_ai_support import requested
    from prompt_library import get_prompt, player_draft

    prompt = player_draft(get_prompt(68))
    assert requested(prompt)
    assert not prompt_references.stage("a different goal", tmp_path)
    reference = {"directory": "open-adventure-1.20", "data": "adventure.yaml", "license": "COPYING"}
    monkeypatch.setattr(prompt_references, "catalog_record", lambda goal: {"reference": reference})
    assert "reference.json" in prompt_references.stage(prompt, tmp_path)
    data = json.loads((tmp_path / 'reference.json').read_text())
    assert len(data["data"]["locations"]) == 185
    assert "Redistribution" in data["license"]
    agent = SimpleNamespace(_reference_files=prompt_references.files_for(prompt))
    assert "read_reference" in studio_workflow.choices(agent, None)
    result, _ = asyncio.run(studio_workflow.run_tool(agent, None, "read_reference",
                                                      dict(file="adventure.yaml", find="LOC_BUILDING")))
    assert result["matches"]
    with pytest.raises(ValueError):
        asyncio.run(studio_workflow.run_tool(agent, None, "read_reference", dict(file="../README.md")))
    (tmp_path / 'reference.json').write_text("user data")
    with pytest.raises(ValueError):
        prompt_references.stage(prompt, tmp_path)


def test_text_only_reference(tmp_path, monkeypatch):
    import prompt_references as refs

    folder = tmp_path / "design"
    folder.mkdir()
    (folder / "rules.md").write_text("Example rules")
    (folder / "link").symlink_to(folder / "rules.md")
    monkeypatch.setattr(refs, "ROOT", tmp_path)
    monkeypatch.setattr(refs, "catalog_record", lambda goal: {"reference": {"directory": "design"}})
    assert list(refs.files_for("demo")) == ["rules.md"]
    assert "read_reference" in refs.stage("demo", tmp_path)
    assert not (tmp_path / "reference.json").exists()

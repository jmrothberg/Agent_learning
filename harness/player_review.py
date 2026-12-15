"""Answer an unattended coding-agent question from browser play evidence."""
import hashlib
import json
import re
from pathlib import Path


def frame_evidence(before, after):
    """Report unique translated patches, without deciding which one is the player."""
    from PIL import Image, ImageChops
    from itertools import islice

    try:
        with Image.open(before) as first, Image.open(after) as last:
            if first.size != last.size:
                return ""
            a, b = first.convert("RGB"), last.convert("RGB")
    except OSError:
        return ""
    w, h = a.size
    mask = ImageChops.difference(a, b).convert("L").point(lambda p: 255 if p > 20 else 0)
    if mask.getbbox() is None:
        return "No visible change above the pixel threshold. A brief action may have ended between captures."
    if mask.histogram()[255] > w * h // 5:
        return ""
    # Search for unique, unchanged detail in a new position. No conclusions
    # from changes in a clock or animation, repeated tiles, or empty space.
    src, dst = a.tobytes(), b.tobytes()
    seen = set()
    matches = []

    # Limit work on animation-heavy frames. Silence means no evidence.
    def samples():
        for y in range(5, h - 5, 6):
            for x in range(5, w - 5, 6):
                if mask.getpixel((x, y)):
                    pos = (y * w + x - 4) * 3
                    row = src[pos : pos + 27]
                    if len(set(row)) >= 6:
                        yield x, y, pos, row

    for x, y, pos, row in islice(samples(), 60):
        new = dst.find(row)
        if new < 0 or new % 3 or new == pos or dst.count(row) != 1 or src.count(row) != 1:
            continue
        v, u = divmod(new // 3, w)
        u += 4
        if u >= w - 4 or not 3 <= v < h - 3:
            continue
        delta = (u - x, v - y)
        if delta in seen or not mask.getpixel((u, v)):
            continue
        if (
            a.crop((x - 4, y - 3, x + 5, y + 4)).tobytes()
            != b.crop((u - 4, v - 3, u + 5, v + 4)).tobytes()
        ):
            continue
        seen.add(delta)
        matches.append(f"({x},{y}) to ({u},{v})")
        if len(matches) >= 4:
            break
    if matches:
        return "Distinct image details moved " + ", ".join(matches) + " in pixels from top left. Identify which belongs to the player before judging the input."
    return ""


async def answer_from_play(backend, browser, folder: Path, build: Path | None,
                           brief: str, question: str) -> str:
    fallback = (
        "I haven't reproduced the issue yet. Keep the existing brief and working "
        "behavior, and check the requested sequence using the visible controls."
    )
    if build is None or not build.is_file():
        return (
            "I haven't played a build yet. Use my brief as written and choose "
            "a reasonable default for anything it leaves open."
        )

    frames = sorted(folder.glob("iter_*.png"))
    main = [path for path in frames if "_action" not in path.name]
    actions = [
        path for path in frames
        if main and path.name.startswith(f"{main[-1].stem}_action_")
    ]
    if not main:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "question-play.png"
        report = await browser.load_and_test(
            build, goal=brief, screenshot_path=path,
            screenshot_action_path=folder / "question-action.png",
        )
        state = report.get("input_test") or {}
        controls = state.get("keys_tried") or []
        main = [path] if path.is_file() else []
        actions = sorted(folder.glob("question-action_*.png"))
    else:
        controls = []

    if not main:
        return fallback
    selected = [main[-1], *actions[-4:]]
    labels = [p.stem.split("_action_", 1)[-1] if "_action_" in p.stem else "playfield"
              for p in selected]
    prompt = (
        "Answer the developer's question as a player testing their game. "
        "Describe only what can be seen in these browser captures or what the brief explicitly requests. "
        "A still frame cannot prove a transition, score change, or input response. "
        "If the frames do not answer the question, say what remains to be reproduced. "
        "Use up to three plain-English sentences. Do not give code or implementation advice.\n\n"
        f"Game brief: {brief}\nQuestion: {question}\n"
        f"Capture order: {', '.join(labels)}. Controls attempted: {', '.join(controls)}."
    )
    if len(selected) == 2:
        prompt += "\n" + frame_evidence(*selected)
    if backend is None or not await backend.is_vlm():
        return fallback
    result = await backend.stream_chat(
        [{"role": "user", "content": prompt, "images": [p.read_bytes() for p in selected]}],
        options={"temperature": 0.2, "max_tokens": 320, "_stage": "critic"},
        stall_seconds=60,
    )
    answer = (result.text or "").strip()
    if not answer or len(answer) > 800 or any(mark in answer for mark in ("`", "<", "{", "=>")):
        return fallback
    return answer


def _input_match(text, action):
    """Prefer exact keys over directions in phrases such as 'J lights up'."""
    if action.startswith(("drag from ", "drag to ", "click at ", "tap at ")):
        verb = action.split()[0]
        coords = r"\b(\d+),\s*(\d+)\b"
        if set(re.findall(coords, action)).intersection(re.findall(coords, text)):
            return 4
        pattern = {"drag": "drag(?:ged|ging)?", "click": "click(?:ed|ing)?", "tap": "tap(?:ped|ping)?"}[verb]
        return 2 if re.search(rf"\b{pattern}\b", text, re.I) else 0
    pressed = r"\b(?:key *|press(?:ed|ing)? |held |hold(?:ing)? |tap(?:ped|ping)? )"
    if re.fullmatch(r"(?:Key)?[A-Z]", action):
        key = action[-1]
        if re.search(rf"{pressed}{key}\b", text, re.I):
            return 3
        return 2 if key not in ("I", "A") and re.search(rf"\b{key}\b", text) else 0
    if action.startswith("Arrow"):
        direction = re.escape(action[5:])
        if re.search(rf"{pressed}(?:arrow *)?{direction}\b", text, re.I):
            return 3
        if re.search(rf"\b(?:arrow *{direction}|{direction} arrow)\b", text, re.I):
            return 2
        if re.search(rf"\b{direction}\b", text):
            return 2
        return int(bool(re.search(rf"\b{direction}\b", text, re.I)))
    if action and re.search(rf"{pressed}{re.escape(action)}\b", text, re.I):
        return 3
    return 2 if action and re.search(rf"\b{re.escape(action)}\b", text, re.I) else 0


def browser_feedback_action(report, feedback):
    """Only use action captures from the report being corrected."""
    frames = {**(report.get("camera_frames") or {}), **(report.get("action_frames") or {})}
    if not frames or (report.get("strict_file_runtime") or {}).get("screenshot"):
        return None
    for note in reversed(feedback):
        key = max(frames, key=lambda key: _input_match(note, key))
        if _input_match(note, key):
            return key, Path(frames[key])
    return None


def p800_feedback_frames(review, feedback):
    """Pair a reported input with the preceding view, falling back to probe labels."""
    frames = review.get("frames") or []
    if empty := review.get("empty_world_frames"):
        if empty[0].get("sent_actions") and empty[0] in frames and (i := frames.index(empty[0])):
            return [frames[i - 1], empty[0]]
        return empty
    sequence = review.get("play_sequence") or frames
    if len(sequence) < 3:
        return sequence
    for note in reversed(feedback):
        # A named chord beats its individual keys. Avoid unrelated extra
        # buttons when a single press was reported.
        candidates = []
        for i, frame in enumerate(sequence):
            if i and frame.get("held") and frame.get("sent_actions"):
                scores = [_input_match(note, key) for key in frame["sent_actions"]]
                if max(scores) >= 2:
                    candidates.append((max(scores), sum(scores), -len(scores), -i))
        if candidates:
            index = -max(candidates)[-1]
            return sequence[index - 1:index + 1]
        scored = [(max((_input_match(note, a) for a in f.get("sent_actions", ())), default=0), i)
                  for i, f in enumerate(frames[1:], 1)]
        match, index = max(scored, default=(0, 0))
        # A click shared by several probes needs the target words below.
        pointer = any(a.startswith(("tap at ", "click at ")) for a in frames[index].get("sent_actions", ())) if match else False
        if match and (not pointer or match > 2 or sum(score == match for score, _ in scored) == 1):
            return frames[index - 1:index + 1]
    if len(frames) < 3:
        return frames
    words = set(re.findall(r"[a-z]+", " ".join(feedback).lower()))
    reset = {"reset", "restart", "restarts", "resets"}

    def relevance(frame):
        label = set(re.findall(r"[a-z]+", frame["label"].lower()))
        after_reset = bool(label & reset) or label == {"played", "r"}
        want_reset = bool(words & reset)
        return (after_reset == want_reset, len((label & words) - {"after", "the", "and", "to", "at", "in"}))

    played = max(reversed(frames[1:]), key=relevance)
    return [frames[0], played]


def p800_art_digest(sheets):
    """Fingerprint the ordered packed images used for this playthrough."""
    files = list(dict.fromkeys(sheets))
    if files:
        digest = hashlib.sha256()
        for sheet in files:
            digest.update(hashlib.sha256(sheet.read_bytes()).digest())
        return digest.hexdigest()


def saved_p800_retest(seed, sheets=()):
    """Reuse a player's suggestion only for the exact revision seen in Chrome."""
    folder = seed.parents[2] if seed.parent.parent.name == "snapshots" else seed.parent
    receipts = sorted(folder.glob("play-*/player-retest.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if receipts:
        digest = hashlib.sha256(seed.read_bytes()).hexdigest()
        art_digest = p800_art_digest(sheets)
        for receipt in receipts:
            try:
                data = json.loads(receipt.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and data.get("source_sha256") == digest and data.get("art_sha256") == art_digest:
                return data.get("suggested_retest") or ""
    return ""


async def p800_player_retest(backend, brief, frames, actions, digest, stop, art_digest=None):
    """Use one available review slot to choose the next physical player input."""
    import asyncio
    import fcntl
    import os

    from backend import _http_get_json, _mlx_cluster_prefix

    # Endpoint-only backends use the original cluster's shared review slot.
    model = getattr(backend.info, "model", "")
    prefix = _mlx_cluster_prefix(model, backend.info.endpoint) or "MLX_DEEPSEEK_CLUSTER"
    launcher_log = os.environ.get(f"{prefix}_STARTUP_LOG")
    if not launcher_log:
        return ""
    with Path(launcher_log).with_suffix(".player-review.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return ""
        props = await asyncio.to_thread(_http_get_json, backend.info.endpoint.rstrip("/") + "/props", 1)
        if not (props and props.get("batching", {}).get("supported")
                and props.get("settings", {}).get("max_concurrent", 1) > 1):
            return ""
        prompt = (
            f"{brief}\nChrome captured the earlier frame and the frame after {', '.join(actions)}. "
            "Choose one original control to try next and the visible result to look for. "
            "Reply with one player instruction in plain English."
        )
        if len(frames) == 2:
            prompt += "\n" + frame_evidence(*frames)
        result = await backend.stream_chat(
            [{"role": "user", "content": prompt, "images": [p.read_bytes() for p in frames]}],
            options={"_stage": "p800_player_review", "_p800_mode": True}, cancel_event=stop,
        )
        text = result.text.strip()
        if not text or any(mark in text for mark in ("`", "<", "{", "=>")):
            return ""
        (frames[-1].parent / "player-retest.json").write_text(json.dumps({
            "source_sha256": digest, "art_sha256": art_digest, "frames": [p.name for p in frames],
            "inputs_sent": actions, "suggested_retest": text,
        }, indent=2))
        return text

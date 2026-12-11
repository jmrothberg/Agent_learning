"""Answer an unattended coding-agent question from browser play evidence."""
import hashlib
import json
import re
from pathlib import Path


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


def p800_feedback_frames(review, feedback):
    """Keep the opening and a replay frame that illustrates the player's note."""
    if review.get("empty_world_frames"):
        return review["empty_world_frames"]
    frames = review.get("frames") or []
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

    from backend import _http_get_json

    # All game workers share this server. One supplementary request is enough.
    launcher_log = os.environ.get("MLX_DEEPSEEK_CLUSTER_STARTUP_LOG")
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

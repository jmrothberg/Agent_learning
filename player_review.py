"""Answer an unattended coding-agent question from browser play evidence."""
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

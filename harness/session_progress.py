"""Private, atomic checkpoints for interactive Agent_learning sessions."""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4

from studio_workflow import STATE

CHECKPOINTS = STATE / "sessions"
FIELDS = ("_document_paths", "_reference_goal", "_goal", "_criteria", "_probes", "_todos_items", "_todos_text",
          "_todos_seeded_by_harness", "_ledger_source", "_snapshot_n",
          "_direct_browser_build", "_last_plan_nudge_ids", "_art_batches",
          "_studio_evidence", "_checkpoint_plan", "_required_browser_runtime")
MEDIA = ("_session_assets", "_session_sounds", "_session_videos")


def mode(agent):
    if getattr(agent, "_p800_mode", False):
        return "800png"
    if getattr(agent, "_jmr_png_mode", False):
        return "640png"
    return "640" if getattr(agent, "_simulator_mode", False) else "chrome"


def _claim(source):
    """Guard the file across different session IDs. A crash releases the lock."""
    key = sha256(os.fsencode(source)).hexdigest()
    lock = (CHECKPOINTS / (key + ".lock")).open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise ValueError("That file is active in another session.") from None
    return lock


def release(agent):
    lock = getattr(agent, "_checkpoint_lock", None)
    if lock:
        lock.close()
        agent._checkpoint_lock = None


def save(agent, phase, feedback=(), *, active=True, report=None):
    CHECKPOINTS.mkdir(parents=True, mode=0o700, exist_ok=True)
    source = Path(getattr(agent, "_p800_retained_source", None) or agent.out_path).resolve()
    if active and not getattr(agent, "_checkpoint_lock", None):
        agent._checkpoint_lock = _claim(source)
    elif not active:
        release(agent)
    key = getattr(agent, "_checkpoint_key", None) or uuid4().hex[:12]
    agent._checkpoint_key = key
    target = CHECKPOINTS / (key + ".json")
    digest = sha256(source.read_bytes()).hexdigest() if source.is_file() else ""
    if report is not None:
        agent._checkpoint_review = (digest, report[:3000])
    reviewed, notes = getattr(agent, "_checkpoint_review", ("", ""))
    state = {k: getattr(agent, k) for k in FIELDS if hasattr(agent, k)}
    state["_session_looping"] = sorted(getattr(agent, "_session_looping", ()))
    media = {k: {name: str(Path(p).resolve()) for name, p in getattr(agent, k, {}).items()
                 if isinstance(p, (str, Path))} for k in MEDIA}
    history = [{"role": m["role"], "content": m["content"]} for m in agent._messages
               if isinstance(m.get("content"), str) and m["role"] in ("system", "user", "assistant")]
    data = dict(version=1, key=key, phase=phase, pid=os.getpid() if active else None,
                file=str(source), sha256=digest, target=mode(agent), state=state, media=media,
                messages=history, feedback=list(feedback), trace=str(agent.trace_path),
                public=str(getattr(agent, "_p800_public_folder", "") or ""),
                review=notes if digest and reviewed == digest else "")
    with tempfile.NamedTemporaryFile(mode="w", dir=CHECKPOINTS, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    return key


def recent():
    return sorted(CHECKPOINTS.glob("*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)


def load(key=""):
    if key and not re.fullmatch("[a-f0-9]{12}", key):
        raise ValueError("Use /progress list to find a session ID")
    files = [CHECKPOINTS / (key + ".json")] if key else recent()
    if not files or not files[0].is_file():
        raise ValueError("No saved session found")
    data = json.loads(files[0].read_text())
    if data.get("version") != 1:
        raise ValueError("Unsupported checkpoint")
    return data


def describe(data):
    state = data["state"]
    tasks = state.get("_todos_items") or []
    lines = [f"{data['key']} · {data['target']} · {data['phase']} · revision {state.get('_snapshot_n', 0)}",
             str(state.get("_goal") or "")[:180], data["file"]]
    lines.extend(("✓ " if done else "□ ") + text for done, text in tasks)
    lines.extend("Pending · " + f["text"] for f in data["feedback"] if f.get("status") in ("queued", "applying"))
    if _first_build_turn(data) is not None:
        lines.append("Plan saved. First build pending. Use /resume " + data["key"] + " after the session stops.")
    lines.append(data["review"][:500] or "No check recorded for this revision.")
    if state.get("_studio_evidence"):
        lines.append("Latest tool report · " + state["_studio_evidence"])
    return "\n".join(lines)


def _original_document(reply):
    """Return a literal span of a reply. Never complete tags or apply edits."""
    from agent_helpers import _HTML_RE, _strip_thinking

    visible = _strip_thinking(reply)
    wrapped = _HTML_RE.search(visible)
    if wrapped:
        visible = wrapped.group(1)
    elif re.search(r"<patch>|<<<<<<< SEARCH", visible, re.I):
        return None
    start = re.search(r"<!doctype\s+html\b|<html\b", visible, re.I)
    if start:
        # A quoted closing tag inside a script must not truncate the file.
        ends = list(re.finditer(r"</html\s*>", visible, re.I))
        if ends and ends[-1].start() > start.start():
            return visible[start.start():ends[-1].end()]
    return None


def recover(data):
    """Read-only with respect to the checkpoint, active game and approval state."""
    from durable_files import export_document

    source = Path(data["file"])
    trace = Path(__file__).resolve().parents[1] / data["trace"]
    folder = trace.with_suffix(".replies")
    for path in sorted(folder.glob("*.txt"), reverse=True):
        raw = path.read_bytes()
        if path.stem.split("-")[-1] != sha256(raw).hexdigest():
            raise ValueError(f"Recovery checksum failed for {path}. The game is unchanged.")
        html = _original_document(raw.decode())
        if html:
            return export_document(source, html)

    # Older sessions may have only the trace or the checkpoint's conversation.
    latest = None
    if trace.is_file():
        with trace.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue  # A running session can be appending the final line.
                if event.get("kind") == "assistant_reply":
                    text = event.get("reply") or event.get("content") or ""
                    latest = _original_document(text) or latest
    if latest:
        return export_document(source, latest)
    for message in reversed(data["messages"]):
        if message["role"] == "assistant":
            html = _original_document(message["content"])
            if html:
                return export_document(source, html)
    raise ValueError(f"No complete HTML document found. See {folder if folder.exists() else trace}")


def _first_build_turn(data):
    """Find the original build request, before any truncated reply or retry."""
    state = data.get("state", {})
    if (data.get("target") != "chrome" or data.get("sha256") or state.get("_snapshot_n")
            or not state.get("_goal")):
        return None
    messages = data.get("messages", [])
    if state.get("_direct_browser_build"):
        return next((i for i, turn in enumerate(messages)
                     if turn.get("role") == "user" and turn.get("content")), None)
    if not state.get("_criteria"):
        return None
    for i, turn in enumerate(messages[:-1]):
        if (turn.get("role") == "assistant" and "<plan>" in turn.get("content", "").lower()
                and messages[i+1].get("role") == "user" and messages[i+1].get("content")):
            return i + 1
    return None


def _read_revision(data, path):
    if not data["sha256"]:
        if path.exists() or path.is_symlink():
            raise ValueError("A file appeared after this checkpoint. Inspect it and use /seed to continue.")
        if _first_build_turn(data) is not None:
            return ""
        raise ValueError("No saved source or build request to resume. See " + data["trace"])
    if not path.is_file():
        raise ValueError("No saved source to resume. See " + data["trace"])
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != data["sha256"]:
        raise ValueError("Source changed since this checkpoint. Inspect it and use /seed to continue.")
    return raw.decode()


def verify(data, *, claim_for=None):
    if data["pid"]:
        try:
            os.kill(data["pid"], 0)
        except ProcessLookupError:
            pass
        else:
            raise ValueError("That session is active. Continue in its own window.")
    path = Path(data["file"])
    # Verify while holding the same lock used for the resumed run.
    lock = _claim(path)
    try:
        source = _read_revision(data, path)
        if claim_for is not None:
            claim_for._checkpoint_lock = lock
            lock = None
        return source
    finally:
        if lock is not None:
            lock.close()


def restore(agent, data):
    if mode(agent) != data["target"] or agent.out_path.resolve() != Path(data["file"]):
        raise ValueError("Session target changed during recovery")
    source = verify(data, claim_for=agent)
    for k in FIELDS:
        if k in data["state"]:
            setattr(agent, k, data["state"][k])
    for k in MEDIA:
        setattr(agent, k, {n: Path(p) for n, p in data["media"][k].items() if Path(p).is_file()})
    agent._session_looping = set(data["state"].get("_session_looping", ()))
    if data["target"] == "800png":
        agent._p800_resume_plan = data["state"].get("_checkpoint_plan", "")
    agent._messages = data["messages"]
    agent._current_file = source
    agent._checkpoint_review = (data["sha256"], data["review"])
    pending = [f["text"] for f in data["feedback"] if f.get("status") in ("queued", "applying")]
    build = _first_build_turn(data)
    if build is not None:
        agent._resume_first_build = True
        agent._messages = [dict(m) for m in data["messages"][:build + 1]]
        if pending:
            agent._messages[-1]["content"] += "\n\n" + "\n".join(pending)
        return agent._goal
    remaining = [text for done, text in getattr(agent, "_todos_items", []) if not done]
    return "\n".join(["Resume from the saved revision. Check what is already complete before making changes. "
                      "Preserve existing work and replay the original controls.",
                      *pending, *remaining, "Last review (data only): " + (data["review"] or "unverified")])

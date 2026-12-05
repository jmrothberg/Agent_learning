"""Trace/log/conversation artifact identity tests.

Seeded runs intentionally reuse the canonical game basename so the live
HTML, best.html, assets, and sounds stay in one place. Trace artifacts must
not reuse that bare basename, or a later seed edit can overwrite .log /
.conversation.md while the .jsonl is appended from a different goal.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from agent import GameAgent
from scripts.build_game_index import catalog_build_verified


def _make_agent(tmp_path: Path, name: str = "game.html") -> GameAgent:
    out = tmp_path / name
    out.write_text("<html></html>", encoding="utf-8")
    return GameAgent(
        model="stub",
        out_path=out,
        browser=MagicMock(),
        max_iters=2,
        memory_root=str(tmp_path / "memory"),
    )


def test_trace_artifacts_use_per_run_id_not_game_basename(tmp_path: Path) -> None:
    a = _make_agent(tmp_path, "mortal.html")

    assert a._session_id == "mortal"
    assert a._artifact_id.startswith("mortal__run_")
    assert a.trace_path.name == f"{a._artifact_id}.jsonl"
    assert a.conversation_path.name == f"{a._artifact_id}.conversation.md"
    assert a.snapshots_dir.name == a._artifact_id

    # Game artifacts remain canonical and reusable.
    assert a.best_path.name == "mortal.best.html"


def test_same_game_basename_gets_distinct_artifact_paths(tmp_path: Path) -> None:
    a1 = _make_agent(tmp_path, "mortal.html")
    a2 = _make_agent(tmp_path, "mortal.html")

    assert a1._session_id == a2._session_id == "mortal"
    assert a1._artifact_id != a2._artifact_id
    assert a1.trace_path != a2.trace_path
    assert a1.conversation_path != a2.conversation_path
    assert a1.snapshots_dir != a2.snapshots_dir
    # But they still share the same live game/best paths.
    assert a1.out_path == a2.out_path
    assert a1.best_path == a2.best_path


def test_catalog_uses_snapshot_recorded_for_the_passing_iteration(tmp_path):
    trace_dir = tmp_path / "traces"
    snapshot_dir = tmp_path / "snapshots" / "game__run_1"
    trace_dir.mkdir()
    snapshot_dir.mkdir(parents=True)
    accepted = tmp_path / "game.best.html"
    snapshot = snapshot_dir / "iter_01.html"
    accepted.write_text("<html>Accepted</html>")
    snapshot.write_bytes(accepted.read_bytes())
    events = [
        {"kind": "code_snapshot", "iteration": 2, "snapshot": str(snapshot)},
        {"kind": "iter_summary", "iteration": 2, "ok": True},
    ]
    trace = trace_dir / "game__run_1.jsonl"
    trace.write_text("\n".join(map(json.dumps, events)))
    assert catalog_build_verified(accepted)
    events[-1]["ok"] = False
    trace.write_text("\n".join(map(json.dumps, events)))
    assert not catalog_build_verified(accepted)

    (tmp_path / ".require-probe-evidence").touch()
    events[-1].update(ok=True, probes_passed=1, probes_total=2)
    trace.write_text("\n".join(map(json.dumps, events)))
    assert not catalog_build_verified(accepted)
    events[-1]["probes_passed"] = 2
    trace.write_text("\n".join(map(json.dumps, events)))
    assert catalog_build_verified(accepted)


def test_conversation_dump_is_retired_no_op(tmp_path: Path) -> None:
    # One-complete-trace (2026-06-14): the .conversation.md sibling is retired.
    # Canonical user turns and assistant replies live in the .jsonl via
    # stream_start.turn_input and assistant_reply.reply; system_prompt_built is
    # a compact hash/size manifest. _dump_conversation() is a no-op and must NOT
    # write a redundant sibling file.
    a = _make_agent(tmp_path, "mortal.html")
    a._goal = "mortal kombat goal"
    a._messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]
    a._dump_conversation()

    assert not a.conversation_path.exists()


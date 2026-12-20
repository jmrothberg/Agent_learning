import json

import prompts_v1
import repair_strategies as rules


def test_memory_schema():
    rows = [json.loads(line) for line in rules._MEMORY.read_text().splitlines()]
    assert len({row["id"] for row in rows}) == len(rows)
    assert len(rules._read(rules._MEMORY, rules._MEMORY.stat().st_mtime_ns)) == len(rows)


def test_selective_retrieval():
    advice = rules.repair_guidance("Repeated call failed on empty input")
    assert "shared references" in advice and "boundary values" in advice
    assert "parse failure" not in advice and "first failing expression" not in advice
    runtime = rules.repair_guidance("TypeError: unknown", repeated=True)
    assert "first failing expression" in runtime and "assumption" in runtime
    assert "different cause" in runtime
    assert "last passing behavior" in rules.repair_guidance("failed", regression=True)
    assert "parse failure" in rules.repair_guidance("bad code", syntax=True)


def test_optional_memory(tmp_path, monkeypatch):
    path = tmp_path / "rules.jsonl"
    monkeypatch.setattr(rules, "_MEMORY", path)
    assert rules.repair_guidance("failed") == ""
    path.write_text('bad\n{"signals":["always"],"advice":"valid"}\n')
    assert "valid" in rules.repair_guidance("failed")


def test_preserves_evidence_and_source():
    src = "function f(){return 1}"
    prompt = prompts_v1.fix_instruction("Assertion failed", src)
    assert "Repair checklist" in prompt and src in prompt and "Assertion failed" in prompt
    for option in ("context_pressure", "scoped_change"):
        assert "Repair checklist" not in prompts_v1.fix_instruction("error", src, **{option: True})


def test_partial_regression(agent):
    agent._format_report_for_model = lambda report: "Failed probe"
    agent._current_file = ("<!DOCTYPE html><html><body><canvas></canvas><script>"
                           + "console.log(1);\n" * 160 + "</script></body></html>")
    agent._previous_report = {"ok": False, "probes": [{"name": "example", "ok": True}]}
    report = {"ok": False, "errors": [], "warnings": [], "soft_warnings": [],
              "probes": [{"name": "example", "ok": False}]}
    report["probes"][:0] = [{"name": str(i), "ok": False} for i in range(5)]
    prompt = agent._build_fix_prompt(report=report, regressed=False, partial_failed=[])
    assert "previously passed, now failing" in prompt
    assert "Repair checklist" in prompt
    assert "last passing behavior" in prompt
    assert not report["ok"]


def test_report_metadata_does_not_select_rules():
    prompt = prompts_v1.fix_instruction(
        "Input listeners: total=0", "function f() {}", repair_evidence="TypeError: x",
    )
    assert "first failing expression" in prompt
    assert "boundary values" not in prompt


def test_scope_excludes_failure_advice(agent):
    agent._scoped_change_active = True
    agent._format_report_for_model = lambda report: "failed"
    agent._current_file = ("<!DOCTYPE html><html><body><canvas></canvas><script>"
                           + "console.log(1);\n" * 160 + "</script></body></html>")
    report = {"ok": False, "errors": [], "warnings": [], "soft_warnings": [],
              "probes": [{"name": "unrelated", "ok": False}]}
    prompt = agent._build_fix_prompt(report=report, regressed=False, partial_failed=[])
    assert "Repair checklist" not in prompt and "PROBE FAILURE" not in prompt

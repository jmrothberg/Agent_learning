"""Release and edit contracts. No agent or model server starts here."""
from pathlib import Path

import pytest

import game_links
import game_portal as room


def test_chrome_trials_in_a_suite_are_distinct_from_releases(tmp_path):
    import json
    from eval.p800_project import render

    project = tmp_path / "suite-123"
    work = project / "source"
    case = work / "01-demo"
    case.mkdir(parents=True)
    row = dict(n=1, name="demo", title="Example", batch=1, needs=None, mode="p800")
    (project / "catalog.json").write_text(json.dumps([row]))
    (project / "suite.json").write_text('{"mode":"p800"}')
    (case / "events.jsonl").write_text('{"kind":"error","text":"No verified build"}\n')
    (case / "DEMO.html").write_text("first")
    (case / "DEMO-failed.p800.html").write_text("first trial")
    index = project / "index.html"
    render(project)
    assert "Try in Chrome" in index.read_text()
    assert "0 passed startup" in index.read_text()
    assert 'class="play"' not in index.read_text()
    release = project / "demo.p800.html"
    release.write_text("good")
    record = work / ".sources" / "demo"
    record.parent.mkdir()
    record.symlink_to(case / "DEMO.html")
    (case / "events.jsonl").write_text(
        '{"kind":"test","text":"","data":{"iteration":1,"p800_run_status":"passed","p800_review":{"exported":true}}}\n'
        '{"kind":"done","text":""}\n')
    render(project)
    assert 'class="trial"' not in index.read_text()
    edit = work / "demo-2026-12-15-111701-b1aucn2k"
    edit.mkdir()
    (edit / "DEMO.html").write_text("last")
    (edit / "DEMO-chrome.p800.html").write_text("new trial")
    (edit / "DEMO-failed.p800.html").write_text("legacy preview")
    other = work / "demo-other"
    other.mkdir()
    (other / "OTHER-failed.p800.html").write_text("other game")
    render(project)
    assert "1 passed startup" in index.read_text()
    assert 'href="demo.p800.html"' in index.read_text()
    assert f'href="source/{edit.name}/DEMO-chrome.p800.html"' in index.read_text()
    assert "OTHER" not in index.read_text()
    assert release.read_text() == "good"


def test_project_edit_replaces_the_same_entry_only_on_publish(tmp_path, monkeypatch):
    import json
    from eval.p800_project import render
    from p800_library import new_game, publish

    monkeypatch.setattr(room, "GAMES", tmp_path)
    project = tmp_path / room.ERGO_ROOM
    case = project / "source/01-demo"
    case.mkdir(parents=True)
    row = dict(n=1, name="demo", title="Example", batch=1, needs=None)
    (project / "catalog.json").write_text(json.dumps([row]))
    log = case / "events.jsonl"
    log.write_text('{"kind":"await_user","text":""}\n')
    draft = case / "DEMO.html"
    draft.write_text("source")
    index = project / "index.html"
    render(project)
    assert "agentlearning://edit/" not in index.read_text()
    log.write_text('{"kind":"error","text":"No verified build"}\n')
    render(project)
    key = room._key(room.ERGO_ROOM, "demo")
    assert "agentlearning://edit/" + key in index.read_text()
    assert room.lookup(key, tmp_path)[1] == draft
    for revision in ("first", "updated"):
        item, seed = room.lookup(key, tmp_path)
        source, folder = new_game(tmp_path / item["project"], "change", item["id"])
        assert seed != source
        source.write_text(revision)
        source.with_suffix(".p800.html").write_text(revision)
        export = source.parent / "for_storage"
        export.mkdir()
        (export / "DEMO.HTML").write_text(revision)
        page = project / "demo.p800.html"
        if revision == "updated":
            assert page.read_text() == "first"
        publish(export, folder, source)
        room.after_save(page, folder=folder)
        assert page.read_text() == revision
        assert room.lookup(key, tmp_path)[1] == source
        assert index.read_text().count('href="demo.p800.html"') == 1
        assert index.read_text().count("agentlearning://edit/" + key) == 1
    assert not list(room.entries(tmp_path))


def test_edit_targets_are_local_and_keep_the_right_edition(tmp_path):
    normal = tmp_path / "regular" / "same name"
    board = tmp_path / "p800" / normal.name
    normal.mkdir(parents=True)
    board.mkdir(parents=True)
    page = normal / "index.html"
    page.write_text("<title>Sample</title>")
    preview = board / "SAMPLE.p800.html"
    preview.write_text("preview")
    (board / "SAMPLE.HTML").write_text("board export")
    source = board / "SAMPLE.source.html"
    source.write_text("editable")
    rows = {e["kind"]: e for e in room.entries(tmp_path)}
    assert len(rows) == 2
    assert room.lookup(rows["p800"]["key"], tmp_path)[1] == source
    assert room.lookup(rows["regular"]["key"], tmp_path)[1] == page
    with pytest.raises(ValueError):
        room.lookup("../sample", tmp_path)
    with pytest.raises(ValueError):
        game_links.open_url("agentlearning://edit/" + rows["p800"]["key"] + ";echo")
    page.unlink()
    with pytest.raises(ValueError):
        room.lookup(rows["regular"]["key"], tmp_path)


def test_accepted_edit_replaces_one_card_and_retains_creator(tmp_path):
    folder = tmp_path / "regular" / "test"
    folder.mkdir(parents=True)
    draft = folder / "test.html"
    draft.write_text("<title>Draft</title>")
    assert not list(room.entries(tmp_path))
    accepted = folder / "export.best.html"
    accepted.write_text("<title>First</title>")
    room.record_release(accepted, folder, "Model A", "Agent_learning", root=tmp_path)
    first, = room.entries(tmp_path)
    assert first["model"] == "Model A"
    room.record_release(accepted, folder, "Unrelated model", "OpenCode", root=tmp_path)
    assert list(room.entries(tmp_path)) == [first]
    accepted.write_text("<title>Changed</title>")
    assert list(room.entries(tmp_path))[0]["model"] == ""
    room.record_release(accepted, folder, "Model B", "Agent_learning", root=tmp_path)
    second, = room.entries(tmp_path)
    assert second["model"] == "Model B" and second["creator"] == "Model A"
    assert first["key"] == second["key"]
    assert room.lookup(first["key"], tmp_path)[1] == accepted
    assert "Changed" in (tmp_path / ".game-room.js").read_text()


def test_p800_public_preview_uses_recorded_source(tmp_path):
    game = tmp_path / "p800" / "new"
    game.mkdir(parents=True)
    preview = game.with_suffix(".p800.html")
    preview.write_text("preview")
    work = game.parent / "source"
    (work / ".sources").mkdir(parents=True)
    source = work / "author.html"
    source.write_text("source")
    (work / ".sources" / "new").symlink_to(source)
    room.record_release(preview, game, "Model A", "Agent_learning", root=tmp_path)
    row, = room.entries(tmp_path)
    assert row["file"] == "p800/new.p800.html"
    assert room.lookup(row["key"], tmp_path)[1] == source


def test_dist_only_and_unsafe_paths_stay_out(tmp_path):
    folder = tmp_path / "regular" / "new"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<!--BUNDLE-->")
    assert not list(room.entries(tmp_path))
    dist = folder / "dist"
    dist.mkdir()
    page = dist / "index.html"
    page.write_text("bundled")
    row, = room.entries(tmp_path)
    assert room.lookup(row["key"], tmp_path)[1] == page
    page.unlink()
    page.symlink_to(Path(__file__))
    assert not list(room.entries(tmp_path))


def test_separate_playtests_do_not_change_library_counts(tmp_path):
    project = tmp_path / "ergo-800png"
    project.mkdir()
    (project / "index.html").write_text("Project")
    assert "ergo-800png/index.html" not in room.refresh(tmp_path).read_text()
    (project / "catalog.json").write_text("[]")
    assert 'href="ergo-800png/index.html"' in room.refresh(tmp_path).read_text()
    assert not list(room.entries(tmp_path))

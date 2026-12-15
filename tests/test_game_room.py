"""Release and edit contracts. No agent or model server starts here."""
from pathlib import Path

import pytest

import game_links
import game_portal as room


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

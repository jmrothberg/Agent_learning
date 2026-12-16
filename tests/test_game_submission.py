"""Exercise the submission boundary without contacting GitHub or an AI server."""
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

import game_links
from scripts import submit_game as submit


def test_link_only_accepts_a_batch_key(monkeypatch):
    key = "a" * 24
    item = {"project": "suite-1"}
    monkeypatch.setattr(submit.game_portal, "lookup", lambda k: (item, None))
    commands = []

    def capture(args, check):
        script = Path(args[-1])
        commands.append(script.read_text().splitlines()[-1])
        script.unlink()

    monkeypatch.setattr(game_links.subprocess, "run", capture)
    game_links.open_url("agentlearning://submit/" + key)
    assert commands == ["exec .venv/bin/python scripts/submit_game.py " + key]
    item.clear()
    with pytest.raises(ValueError):
        game_links.open_url("agentlearning://submit/" + key)
    with pytest.raises(ValueError):
        game_links.open_url("agentlearning://submit/" + key + "/extra")


def test_card_download_matches_the_imported_game():
    folder = submit.ROOT / "games/p800/bomberman"
    with ZipFile(folder / "storage.zip") as card:
        assert card.read("BOMBERMA.HTM") == (folder / "BOMBERMA.HTML").read_bytes()
        assert card.read("BOMBERMA.ART") == (folder / "BOMBERMA.ARTX").read_bytes()
        assert card.read("BOMBERMA.JSH")


def test_failed_draft_cannot_be_published(tmp_path, monkeypatch):
    project = tmp_path / "suite-1"
    case = project / "source/01-demo"
    case.mkdir(parents=True)
    (project / "catalog.json").write_text('[{"name":"demo","n":1}]')
    (case / "events.jsonl").write_text('{"kind":"error"}\n')
    item = dict(kind="p800", project=project.name, id="demo", edited=False)
    monkeypatch.setattr(submit.game_portal, "GAMES", tmp_path)
    monkeypatch.setattr(submit.game_portal, "lookup", lambda k: (item, case / "demo.html"))
    with pytest.raises(ValueError, match="Only Play"):
        submit.package("a" * 24, tmp_path)


def test_repeated_submission_preserves_other_games_and_local_edits(tmp_path):
    repo = tmp_path.resolve() / "test"
    repo.mkdir()
    git = submit.git
    git(repo, "init", "-q", "-b", "gh-pages")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "commit.gpgsign", "false")
    for directory in ("games", "800png", "regular"):
        (repo / directory).mkdir()
    other = dict(n=2, title="Other", slug="other", regular=dict(status="green", href="other/", note="OK"))
    (repo / "games/launcher.json").write_text(json.dumps([other]))
    (repo / "800png/storage.html").write_text("<ul></ul>")
    (repo / "regular/collection.html").write_text("<ul></ul>")
    (repo / "regular/keep").write_text("online")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "fixture")
    git(repo, "remote", "add", "origin", ".")
    git(repo, "switch", "-qc", "main")
    (repo / "regular/keep").write_text("local")
    git(repo, "add", "regular/keep")
    folder = tmp_path.resolve() / "package"
    folder.mkdir()
    item = dict(kind="regular", number=1, title="Selected", id="selected", entry="index.html")
    for n in (1, 2):
        (folder / "index.html").write_text(str(n))
        pages = submit.Publication(repo, "gh-pages", tmp_path.resolve() / str(n))
        submit.publish_pages(pages, item, folder)
        pages.push()
    rows = json.loads(git(repo, "show", "gh-pages:games/launcher.json"))
    assert len(rows) == 2 and rows[0] == other
    assert git(repo, "show", "gh-pages:regular/collection.html").count("selected/") == 1
    assert git(repo, "show", "gh-pages:regular/selected/index.html") == "2"
    assert git(repo, "show", "gh-pages:regular/keep") == "online"
    assert git(repo, "show", ":regular/keep") == "local"

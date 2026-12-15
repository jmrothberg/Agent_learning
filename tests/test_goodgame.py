"""Tests for goodgame.promote_session_game."""

from pathlib import Path

from goodgame import promote_session_game


def test_promote_copies_html_and_asset_dirs(tmp_path: Path) -> None:
    games = tmp_path / "games"
    games.mkdir()
    stem = "snake_20260525_120000"
    out = games / f"{stem}.html"
    best = games / f"{stem}.best.html"
    out.write_text("<html>live</html>", encoding="utf-8")
    best.write_text("<html>best</html>", encoding="utf-8")

    assets = games / f"{stem}_assets"
    assets.mkdir()
    (assets / "ship.png").write_bytes(b"png")
    sounds = games / f"{stem}_sounds"
    sounds.mkdir()
    (sounds / "beep.ogg").write_bytes(b"ogg")

    dest = tmp_path / "goodgame"
    copied = promote_session_game(
        out_path=out,
        best_path=best,
        assets_dir=assets,
        sounds_dir=sounds,
        dest_root=dest,
    )

    assert (dest / f"{stem}.html").read_text(encoding="utf-8") == "<html>best</html>"
    assert (dest / f"{stem}_assets" / "ship.png").read_bytes() == b"png"
    assert (dest / f"{stem}_sounds" / "beep.ogg").read_bytes() == b"ogg"
    assert copied["html"] == dest / f"{stem}.html"


def test_promote_per_game_folder_keeps_media_at_top_level(tmp_path: Path) -> None:
    games = tmp_path / "games" / "SURECHES"
    games.mkdir(parents=True)
    out = games / "SURECHES.html"
    out.write_text("<html>live</html>", encoding="utf-8")
    (games / "ship.png").write_bytes(b"png")
    (games / "beep.ogg").write_bytes(b"ogg")
    (games / "browser-libs").mkdir()
    (games / "browser-libs" / "engine.js").write_text("library")
    (games / "traces").mkdir()
    (games / "traces" / "x.jsonl").write_text("{}", encoding="utf-8")

    dest = tmp_path / "goodgame"
    copied = promote_session_game(out_path=out, dest_root=dest)

    assert (dest / "SURECHES" / "SURECHES.html").read_text(encoding="utf-8") == (
        "<html>live</html>"
    )
    assert (dest / "SURECHES" / "ship.png").read_bytes() == b"png"
    assert (dest / "SURECHES" / "beep.ogg").read_bytes() == b"ogg"
    assert not (dest / "SURECHES" / "traces").exists()
    assert (dest / "SURECHES/browser-libs/engine.js").read_text() == "library"
    assert "SURECHES.html" in (dest / "SURECHES/README.md").read_text()
    assert copied["html"] == dest / "SURECHES" / "SURECHES.html"


def test_promote_falls_back_to_live_html(tmp_path: Path) -> None:
    games = tmp_path / "games"
    games.mkdir()
    stem = "minimal_20260525_120001"
    out = games / f"{stem}.html"
    out.write_text("<html>only</html>", encoding="utf-8")

    dest = tmp_path / "goodgame"
    promote_session_game(out_path=out, dest_root=dest)

    assert (dest / f"{stem}.html").read_text(encoding="utf-8") == "<html>only</html>"


def test_mark_current_project_preserves_its_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = Path("games/regular/GAME")
    folder.mkdir(parents=True)
    live = folder / "GAME.html"
    live.write_text("current work")
    best = folder / "GAME.best.html"
    best.write_text("accepted")
    promote_session_game(out_path=live, best_path=best)
    assert live.read_text() == "current work"
    assert (folder / ".keeper").read_text().strip() == best.name


def test_picker_omits_unfinished_work_and_quotes_titles(tmp_path):
    from game_portal import entries, refresh

    regular = tmp_path / "regular" / "A B"
    regular.mkdir(parents=True)
    (regular / "work.html").write_text("unfinished")
    assert not list(entries(tmp_path))
    (regular / "index.html").write_text("<title>One &amp; two</title>")
    board = tmp_path / "p800" / "Puzzle"
    board.mkdir(parents=True)
    (board / "Puzzle.p800.html").write_text("ready")
    assert {item["file"] for item in entries(tmp_path)} == {
        "regular/A%20B/index.html", "p800/Puzzle/Puzzle.p800.html"
    }
    assert "One & two" in refresh(tmp_path).read_text()

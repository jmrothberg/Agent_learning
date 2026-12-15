"""Build a local, offline game picker from saved releases in the two game folders."""
from __future__ import annotations

from hashlib import sha256
from html import unescape
import json
import logging
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import quote

GAMES = Path(__file__).resolve().parents[1] / "games"
TEMPLATE = Path(__file__).with_name("game_portal.html")


def read_catalog(folder):
    rows = {}
    for name in ("catalog.json", "published.json"):
        file = folder / name
        if file.is_file():
            data = json.loads(file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                rows.update(data)
    return rows


def entries(root):
    root = Path(root).resolve()
    for kind in ("regular", "p800"):
        folder = root / kind
        if not folder.is_dir():
            continue
        records = read_catalog(folder)
        for game in folder.iterdir():
            if not game.is_dir() or game.is_symlink() or game.name.startswith((".", "_")) or game.name == "source":
                continue
            info = records.get(game.name, {})
            if kind == "p800":
                candidates = [game.with_suffix(".p800.html"), *sorted(game.glob("*.p800.html")), game / "index.html"]
            else:
                candidates = [game / (game.name + ".best.html"), game / "dist/index.html", game / "index.html"]
            page = next((f for f in candidates if f.is_file() and not f.is_symlink()), None)
            if not page:
                page = game / info.get("file", "")
                if page.parent != game or page.is_symlink() or not page.is_file():
                    continue
                if sha256(page.read_bytes()).hexdigest() != info.get("sha256"):
                    continue
            if not page.stat().st_size:
                continue
            title = info.get("title")
            if not title and kind == "regular":
                with page.open(encoding="utf-8", errors="replace") as stream:
                    match = re.search(r"<title\b[^>]*>(.*?)</title>", stream.read(16384), re.I | re.S)
                if match:
                    title = " ".join(unescape(match[1]).split())
            image = game / "cover.jpg"
            if not image.is_file():
                image = max(game.glob("snapshots/*/iter_??.png"), key=lambda f: f.stat().st_mtime, default=None)
            yield dict(kind=kind, title=title or game.name.replace("-", " ").title(),
                       file=quote(page.relative_to(root).as_posix()), time=page.stat().st_mtime,
                       cover=quote(image.relative_to(root).as_posix()) if image and not image.is_symlink() else "",
                       id=game.name, saved=info.get("saved", False))


def refresh(root=GAMES):
    """Replace the page atomically, keeping any current page intact on failure."""
    root = Path(root)
    data = sorted(entries(root), key=lambda row: row["time"], reverse=True)
    page = TEMPLATE.read_text(encoding="utf-8").replace("/*GAMES*/", json.dumps(data).replace("<", "\\u003c"))
    root.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", dir=root, encoding="utf-8", delete=False) as f:
        f.write(page)
    destination = root / "index.html"
    Path(f.name).replace(destination)
    return destination


def after_save(path):
    if not path or not Path(path).resolve().is_relative_to(GAMES):
        return
    try:
        refresh()
    except (OSError, ValueError) as exc:
        logging.warning("Game saved. Could not refresh the game picker: %s", exc)


if __name__ == "__main__":
    import webbrowser
    webbrowser.open(refresh().as_uri())

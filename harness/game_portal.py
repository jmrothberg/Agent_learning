"""Build a local, offline game picker from saved releases in the two game folders."""
from __future__ import annotations

from hashlib import sha256
from html import unescape
import fcntl
import json
import logging
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import quote, unquote

GAMES = Path(__file__).resolve().parents[1] / "games"
TEMPLATE = Path(__file__).with_name("game_portal.html")
ERGO_ROOM = "ergo-800png"


def is_project(folder):
    return folder.name == ERGO_ROOM or (
        folder.name.startswith("suite-") and (folder / "suite.json").is_file())


def read_catalog(folder):
    rows = {}
    for name in ("catalog.json", "published.json"):
        file = folder / name
        if file.is_file():
            data = json.loads(file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                rows.update(data)
    return rows


def _json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _replace(path, text):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        f.write(text)
    Path(f.name).replace(path)


def _key(kind, name):
    # URLs carry only a library ID, never an arbitrary path or shell command.
    return sha256(f"{kind}/{name}".encode()).hexdigest()[:24]


def entries(root):
    root = Path(root).resolve()
    releases = _json(root / ".releases.json")
    prompts = root.parent / "memory/prompt_library.jsonl"
    numbers = {}
    if prompts.is_file():
        numbers = {row["name"]: row["n"] for row in map(json.loads, prompts.read_text().splitlines())}
    for kind in ("regular", "p800"):
        folder = root / kind
        if not folder.is_dir() or folder.is_symlink():
            continue
        records = read_catalog(folder)
        for game in folder.iterdir():
            if not game.is_dir() or game.is_symlink() or game.name.startswith((".", "_")) or game.name == "source":
                continue
            info = records.get(game.name, {})
            key = _key(kind, game.name)
            record = releases.get(key, {})
            if kind == "p800":
                candidates = [game.with_suffix(".p800.html"), *sorted(game.glob("*.p800.html")), game / "index.html"]
            else:
                candidates = [game / (game.name + ".best.html"), game / "dist/index.html", game / "index.html"]
            if record.get("page") and record["page"].lower().endswith(".html"):
                recorded = root / record["page"]
                if recorded.parent in (game, game / "dist") or (kind == "p800" and recorded == game.with_suffix(".p800.html")):
                    candidates.insert(0, recorded)
            page = next((f for f in candidates if f.is_file() and f.resolve() == f and f.stat().st_size
                         and not (f == game / "index.html" and b"<!--BUNDLE-->" in f.read_bytes())), None)
            if not page:
                page = game / info.get("file", "")
                if page.parent != game or page.is_symlink() or not page.is_file():
                    continue
                if sha256(page.read_bytes()).hexdigest() != info.get("sha256"):
                    continue
            if record and (page.relative_to(root).as_posix() != record["page"]
                           or sha256(page.read_bytes()).hexdigest() != record["sha256"]):
                record = {}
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
            yield dict(key=key, model=record.get("model", ""), tool=record.get("tool", ""),
                       creator=record.get("creator", ""), number=info.get("n") or numbers.get(game.name),
                       kind=kind, title=title or game.name.replace("-", " ").title(),
                       file=quote(page.relative_to(root).as_posix()), time=page.stat().st_mtime,
                       cover=quote(image.relative_to(root).as_posix()) if image and not image.is_symlink() else "",
                       id=game.name, saved=info.get("saved", False))


def edit_source(item, root=GAMES):
    """Return the exact regular page or board authoring source, never the emulator."""
    root = Path(root).resolve()
    folder = root / item["kind"] / item["id"]
    page = root / unquote(item["file"])
    if item["kind"] == "regular":
        source = page
    else:
        work = root / "p800/source"
        record = work / ".sources" / folder.name
        if record.is_file() and record.resolve().is_relative_to(work):
            source = record.resolve()
        else:
            # Older packages use a separate source HTML or just the board HTML.
            stem = page.name.removesuffix(".p800.html")
            source = folder / (stem + ".source.html")
            if not source.is_file():
                source = folder / (stem + ".HTML")
            if not source.is_file() and page.name == "index.html":
                source = page
    if (not source.is_file() or source.resolve() != source or not source.is_relative_to(root)
            or source.suffix.lower() != ".html" or source.name.endswith(".p800.html")):
        raise ValueError(f"No editable source found for {folder.name}")
    return source


def project_preview(project, row):
    """Latest local browser attempt, including edits made outside the batch."""
    slug = row["name"]
    if row.get("needs") or not re.fullmatch(r"[a-z0-9_-]+", slug):
        return None
    work = project / "source"
    dirs = [work / f"{row['n']:02d}-{slug}", work / slug]
    dirs.extend(p for p in work.glob(slug + "-*")
                if re.fullmatch(re.escape(slug) + r"-\d{4}-\d\d-\d\d-\d{6}-[a-z0-9_]+", p.name))
    previews = {p for folder in dirs if folder.resolve() == folder
                for p in folder.glob("*.p800.html") if p.is_file() and p.resolve() == p}
    # A separate Chrome draft supersedes the old failure wrapper in the same run.
    for path in tuple(previews):
        if path.name.endswith("-chrome.p800.html"):
            previews.discard(path.with_name(path.name.replace("-chrome.p800.html", "-failed.p800.html")))
    return max(previews, key=lambda p: p.stat().st_mtime_ns, default=None)


def project_game(project, row, last):
    """Resolve a completed batch entry to its current authoring file."""
    slug = row["name"]
    if (not is_project(project) or project.resolve() != project or row.get("needs")
            or not re.fullmatch(r"[a-z0-9_-]+", slug) or last.get("kind") not in ("done", "error", "exception")):
        return None
    work = project / "source"
    case = work / f"{row['n']:02d}-{slug}"
    if row.get("mode") == "regular":
        source = case / f"{slug}.best.html"
        if not source.is_file():
            source = case / f"{slug}.html"
        if source.is_file() and source.resolve() == source:
            return dict(kind="regular", project=project.name, id=slug, title=row["title"],
                        key=_key(project.name, slug), edited=False), source
        return None
    record = work / ".sources" / slug
    source = record.resolve()
    if not record.is_file():
        # A failed final build can still be opened for correction.
        trial = project_preview(project, row)
        drafts = [p for p in case.glob("*.html") if "." not in p.stem]
        candidate = None
        if trial:
            stem = re.sub(r"(?:-chrome|-failed)?\.p800\.html$", "", trial.name)
            candidate = trial.with_name(stem + ".html")
        if candidate and candidate.is_file():
            source = candidate
        elif len(drafts) == 1:
            source = drafts[0]
        else:
            return None
    if (not source.is_relative_to(work) or source.resolve() != source or not source.is_file()
            or source.suffix != ".html" or "." in source.stem or (project / slug).is_symlink()):
        return None
    return dict(kind="p800", project=project.name, id=slug, title=row["title"],
                key=_key(project.name, slug), edited=record.is_file() and not source.is_relative_to(case)), source


def lookup(key, root=GAMES):
    if re.fullmatch(r"[0-9a-f]{24}", key):
        for item in entries(root):
            if key == item["key"]:
                return item, edit_source(item, root)
        for project in Path(root).resolve().iterdir():
            if not project.is_dir() or project.is_symlink() or not is_project(project):
                continue
            for row in _json(project / "catalog.json"):
                if _key(project.name, row["name"]) != key or not re.fullmatch(r"[a-z0-9_-]+", row["name"]):
                    continue
                log = project / "source" / f"{row['n']:02d}-{row['name']}" / "events.jsonl"
                if log.is_file() and log.resolve() == log:
                    lines = log.read_text().splitlines()
                    if lines and (game := project_game(project, row, json.loads(lines[-1]))):
                        return game
    raise ValueError("This game is no longer in the game room. Refresh the page.")


def _render(root):
    data = sorted(entries(root), key=lambda row: row["time"], reverse=True)
    payload = json.dumps(data).replace("<", "\\u003c")
    text = TEMPLATE.read_text(encoding="utf-8").replace("/*GAMES*/", payload)
    projects = []
    for project in sorted(root.glob("*/index.html")):
        if project.parent.name in ("regular", "p800") or not (project.parent / "catalog.json").is_file():
            continue
        from html import escape
        from urllib.parse import quote
        name = project.parent.name
        title = _json(project.parent / "suite.json").get("title") or name.replace("-", " ").capitalize()
        projects.append(f'<a href="{quote(name)}/index.html" style="color:#bdff57">{escape(title)} ↗</a>')
    text = text.replace("<!--PROJECTS-->", "".join(projects))
    # Chrome restricts fetch() from file URLs. An adjacent, generated data
    # script allows an already-open picker to see a new release without a server.
    _replace(root / ".game-room.js", "updateGames(" + payload + ");\n")
    destination = root / "index.html"
    _replace(destination, text)
    if root == GAMES:
        if str(GAMES.parent) not in sys.path:
            sys.path.insert(0, str(GAMES.parent))
        from scripts.build_game_index import render
        render(data)
    return destination


def refresh(root=GAMES):
    """Both pages reflect the same collection, even during simultaneous saves."""
    root = Path(root).resolve()
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".portal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _render(root)


def record_release(page, folder, model, tool, *, root=GAMES):
    """Bind credit to accepted bytes. Reopening an unchanged game never reassigns it."""
    root = Path(root).resolve()
    page, folder = Path(page).absolute(), Path(folder).absolute()
    if (folder.parent not in (root / "regular", root / "p800") or folder.resolve() != folder
            or folder.name.startswith((".", "_")) or folder.name == "source"
            or page.suffix.lower() != ".html" or not page.is_file() or page.resolve() != page or not page.stat().st_size):
        return
    if page.parent not in (folder, folder / "dist") and not (
            folder.parent.name == "p800" and page == folder.with_suffix(".p800.html")):
        return
    key = _key(folder.parent.name, folder.name)
    with (root / ".portal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        metadata = root / ".releases.json"
        records = _json(metadata)
        old = records.get(key, {})
        source = page.read_bytes()
        digest = sha256(source).hexdigest()
        name = page.relative_to(root).as_posix()
        if (old.get("sha256"), old.get("page")) == (digest, name):
            return
        label = str(model or "").strip()
        if label.startswith("/"):
            label = Path(label).name
        records[key] = dict(page=name, sha256=digest, model=label, tool=tool,
                            creator=old.get("creator", label))
        _replace(metadata, json.dumps(records, indent=2, ensure_ascii=False) + "\n")
        _render(root)


def after_save(page, model=None, *, folder=None, tool="Agent_learning"):
    """An index failure must never invalidate a successful export."""
    if not page:
        return
    page = Path(page).absolute()
    if not page.is_relative_to(GAMES):
        return
    try:
        if folder is None:
            folder = GAMES.joinpath(*page.relative_to(GAMES).parts[:2])
        if folder.parent.parent == GAMES and is_project(folder.parent):
            from eval.p800_project import render
            render(folder.parent)
            return
        record_release(page, folder, model, tool)
    except Exception:
        logging.exception("Game saved. Could not refresh the game room.")


if __name__ == "__main__":
    import webbrowser
    if sys.platform == "darwin":
        import subprocess
        from game_links import install
        try:
            install()
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            logging.warning("Could not register editing links. Games still open normally. %s", exc)
    page = refresh()
    if any(GAMES.glob("regular/*/browser_ai/game_ai.mjs")):
        from browser_game_host import game_url
        import threading
        url = game_url(page, gallery=True)
        print(f"Game room at {url}. Keep this window open while playing. Press Control-C to stop.")
        webbrowser.open(url)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
    else:
        webbrowser.open(page.as_uri())

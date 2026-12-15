"""Public KU5P game folders and private working files for the P800 writer."""
import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from assets import jmr_title_stem


def p800_run_status(report):
    """Classify execution separately from the quality of the player experience."""
    review = report.get("p800_review") or {}
    board = review.get("board")
    notes = [n for n in report.get("soft_warnings") or [] if isinstance(n, str)]
    if board == "rejected" or review.get("failure") == "gameplay":
        return "failed"
    # Also recognize saved reports from before run status was recorded.
    if any(n.startswith("KU5P release ") and " supports " in n for n in notes):
        return "failed"
    if review.get("runtime_stopped") or any(
        " stopped" in e and "P800 check:" in e and review.get("failure") == "browser"
        for e in report.get("errors") or []
    ):
        return "failed"
    if (board == "passed" and report.get("ok") and not report.get("errors")
            and (review.get("browser_ready") or review.get("preview") == "ready")
            and not any(n.startswith("KU5P release ") and "unavailable" in n for n in notes)):
        return "passed"
    return "unverified"


def p800_package_ready(report):
    return p800_run_status(report) == "passed" and bool(report["p800_review"].get("exported"))


def retain_package(source, report, sheets, stem, scratch):
    """Freeze a verified source, preview and card together before another edit."""
    if not p800_package_ready(report):
        return None
    export = source.parent / "for_storage"
    preview = source.with_suffix(".p800.html")
    if not preview.is_file() or not (export / (stem + ".HTML")).is_file():
        return None
    files = [source, preview, *(source.parent / name for name in sheets)]
    if (manifest := source.with_suffix(".p800-atlas.json")).is_file():
        files.append(manifest)
    files.extend(p for p in source.parent.iterdir() if p.suffix.lower() == ".wav" and p.is_file())
    stage = scratch / f"verified-{report['iteration']}"
    shutil.copytree(export, stage / "for_storage")
    for path in files:
        shutil.copy2(path, stage / path.name)
    (stage / "verification.json").write_text(json.dumps(report, indent=2))
    return stage / source.name


def source_dir(games):
    return games / "source"


def new_run(games, label):
    root = source_dir(games)
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "README.md").exists():
        (root / "README.md").write_text("# 800png source files\n\nEditable game files and batch reports. Open the previews in the parent games folder.\n")
    if label != "batch" and re.fullmatch(r"[a-z0-9-]+", label):
        try:
            (root / label).mkdir()
            return root / label
        except FileExistsError:
            pass
    return Path(tempfile.mkdtemp(prefix=f"{label}-{datetime.now():%Y-%m-%d-%H%M%S}-", dir=root))


def read_case_events(path):
    """Read committed log lines while a batch worker may still be appending."""
    events = []
    for line in path.read_text().splitlines(keepends=True):
        if line.strip() and line.endswith("\n"):
            events.append(json.loads(line))
    return events


def pending_repair_key(source, brief, plan, art_digest):
    context = json.dumps([source, brief, plan, art_digest], ensure_ascii=False)
    return hashlib.sha256(context.encode()).hexdigest()


def read_pending_repair(path, key):
    """Partial edits are private writer context for one exact checked revision."""
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if (isinstance(record, dict) and record.get("revision") == key
            and isinstance(record.get("draft"), str) and isinstance(record.get("error"), str)):
        return record["draft"], record["error"]
    return None


def save_pending_repair(path, key, draft, error):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            json.dump({"revision": key, "draft": draft, "error": error}, tmp)
            tmp.flush()
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)


def staged_package_present(event):
    destination = event.get("text")
    return bool(destination and any(p.is_file() for p in Path(destination).glob("*.HTML")))


def new_game(games, goal, catalog_name=None):
    """Reserve independent custom games and reuse the named catalog shelf."""
    games.mkdir(exist_ok=True, parents=True)
    if catalog_name:
        folder = games / catalog_name
        folder.mkdir(exist_ok=True)
    else:
        title = re.sub(r"^(?:(?:please|build|make|create|write|a|an|the)\s+)+", "", goal.strip(), flags=re.I)
        words = re.findall(r"[a-z0-9]+", re.split(r"[.!?\n]", title, maxsplit=1)[0].lower())
        name = "-".join(words[:8]) or "game"
        folder = games / name
        suffix = 1
        while True:
            try:
                folder.mkdir()
                break
            except FileExistsError:
                suffix += 1
                folder = games / f"{name}-{suffix}"
    work = new_run(games, folder.name)
    work_readme(work, folder)
    return work / (jmr_title_stem(folder.name) + ".html"), folder


def source_record(folder):
    return source_dir(folder.parent) / ".sources" / folder.name


def work_readme(work, folder):
    link = os.path.relpath(folder, work)
    (work / "README.md").write_text(
        f"# {folder.name.replace('-', ' ').title()} build files\n\n"
        f"[Open the game folder]({link}/) for the accepted KU5P files. "
        f"[Play the accepted version in Chrome]({link}.p800.html).\n\n"
        "This directory holds the generator’s source HTML, PNG sheets and working files. "
        "In batch runs, request.txt contains the brief and events.jsonl records what happened.\n"
    )


def game_readme(folder, title):
    board = sorted(f.name for f in folder.iterdir() if f.suffix in (".HTML", ".WAV", ".ARTX"))
    (folder / "README.md").write_text(
        f"# {title.replace('-', ' ').title()}\n\n"
        f"[Play this version in Chrome](../{title}.p800.html).\n\n"
        "For KU5P storage, copy " + ", ".join(f"`{name}`" for name in board)
        + " together. The numbered PNG sheets and atlas description, when present, are the source artwork.\n"
    )


def publish(export, folder, source, *, sheets=None):
    """Install a complete card package as ordinary files. Roll back an interrupted install."""
    if not export.is_dir() or not any(export.glob("*.HTML")):
        raise ValueError(f"Missing compiled game export in {export}")
    record = source_record(folder)
    record.parent.mkdir(parents=True, exist_ok=True)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=record.parent) as scratch:
        stage = Path(scratch) / "package"
        shutil.copytree(export, stage)
        preview = source.with_suffix(".p800.html")
        top_preview = folder.with_suffix(".p800.html")
        staged_preview = Path(scratch) / "preview"
        if preview.is_file():
            shutil.copyfile(preview, staged_preview)
        manifest = source.with_suffix(".p800-atlas.json")
        if sheets is None:
            sheets = sorted(source.parent.glob(source.stem.upper() + "-[0-9]*.png"))
        for sheet in sheets:
            filename = Path(sheet).name
            shutil.copyfile(source.parent / filename, stage / filename)
        if manifest.is_file():
            shutil.copyfile(manifest, stage / manifest.name)
        game_readme(stage, folder.name)
        link = Path(scratch) / "source"
        link.symlink_to(os.path.relpath(source.resolve(), record.parent.resolve()))
        with (record.parent / ".publish-lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            old = None
            if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
                raise ValueError(f"Game destination is already in use: {folder}")
            if folder.exists() and any(folder.iterdir()):
                if not record.is_symlink():
                    raise ValueError(f"Existing folder contains other files: {folder}")
                old = Path(scratch) / "previous"
                if top_preview.is_file():
                    shutil.copy2(top_preview, old.with_suffix(".p800.html"))
                folder.rename(old)
            try:
                stage.replace(folder)
                if staged_preview.is_file():
                    staged_preview.replace(top_preview)
                link.replace(record)
            except OSError:
                if not stage.exists():
                    folder.rename(stage)
                if old is not None:
                    old.rename(folder)
                    old_preview = old.with_suffix(".p800.html")
                    if old_preview.is_file():
                        old_preview.replace(top_preview)
                raise

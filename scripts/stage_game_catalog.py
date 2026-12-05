"""Stage the local game catalog and its playable files for GitHub Pages."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
INDEX = Path("games/index.html")
PUBLIC_TREES = {"games", "goodgame", "converted_640", "_asset_cache", "_sound_cache"}
LEGACY_FILES = {"my_asteroids.html", "apple-touch-icon.png"}
STATIC_SUFFIXES = {
    ".html", ".css", ".js", ".mjs", ".json", ".bin", ".wasm", ".glb", ".gltf",
    ".png", ".apng", ".jpg", ".jpeg", ".webp", ".avif", ".gif", ".svg", ".ico",
    ".ogg", ".mp3", ".wav", ".m4a", ".mp4", ".webm", ".woff", ".woff2",
}
EXCLUDED_DIRS = {"traces", "snapshots", "candidates", "_asset_cache", "_sound_cache"}
QUOTED_PATH = re.compile(
    r'''["'`]((?:\.\.?/|[\w%-][\w.%-]*/)[^\s"'`<>\\]+|[\w%-][\w.%-]*\.[\w]+)["'`]'''
)


def public_path(relative: Path) -> bool:
    if not relative.parts or relative.suffix.lower() not in STATIC_SUFFIXES:
        return False
    if any(part.startswith(".") or part in EXCLUDED_DIRS for part in relative.parts[1:]):
        return False
    return relative.parts[0] in PUBLIC_TREES or relative.as_posix() in LEGACY_FILES


def stage(destination: Path) -> int:
    index = ROOT / INDEX
    hrefs = re.findall(r'<li><a href="([^"]+)">', index.read_text(encoding="utf-8"))
    if not hrefs:
        raise ValueError(f"No playable entries in {index}")
    destination.mkdir(parents=True, exist_ok=True)
    if any(path.name != ".git" for path in destination.iterdir()):
        raise ValueError("Stage into an empty directory or an empty Git checkout.")

    pending = {index}
    for href in hrefs:
        game = (index.parent / unquote(href)).resolve()
        if not game.is_relative_to(ROOT) or not public_path(game.relative_to(ROOT)) or not game.is_file():
            raise ValueError(f"Missing published game {href}")
        pending.add(game)

    legacy = subprocess.check_output(
        ["git", "ls-files", "-z", "--", *sorted(PUBLIC_TREES - {"games"}), *sorted(LEGACY_FILES)],
        cwd=ROOT,
    )
    pending.update(ROOT / Path(name) for name in legacy.decode().split("\0") if name)
    copied = set()
    while pending:
        source = pending.pop().resolve()
        if not source.is_relative_to(ROOT) or not source.is_file() or source in copied:
            continue
        relative = source.relative_to(ROOT)
        if not public_path(relative):
            continue
        output = destination / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, output)
        copied.add(source)

        if source.suffix.lower() in {".html", ".css", ".js", ".mjs", ".gltf"}:
            for href in QUOTED_PATH.findall(source.read_text(encoding="utf-8", errors="replace")):
                dependency = (source.parent / unquote(urlsplit(href).path)).resolve()
                if dependency.is_dir() and dependency.is_relative_to(ROOT):
                    pending.update(file for file in dependency.rglob("*") if file.is_file())
                elif dependency.is_file():
                    pending.add(dependency)

    (destination / ".nojekyll").touch()
    (destination / "index.html").write_text(
        '<!doctype html>\n<meta charset="utf-8">\n<title>Play Coding Box games</title>\n'
        '<meta http-equiv="refresh" content="0; url=games/">\n'
        '<a href="games/">Play Coding Box games</a>\n',
        encoding="utf-8",
    )
    print(f"Staged {len(hrefs)} playable entries and {len(copied)} files in {destination}")
    return len(hrefs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    stage(parser.parse_args().destination.resolve())

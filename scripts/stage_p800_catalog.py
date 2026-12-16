"""Build the GitHub Pages /800png library from published KU5P packages."""
import argparse
from html import escape
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import quote
from zipfile import ZIP_DEFLATED, ZipFile

from browser_launcher import stage_launcher
from stage_game_catalog import STATIC_SUFFIXES, EXCLUDED_DIRS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "p800_runtime"))

from tools.make_sd_image import card_name_83, compile_sidecars, create_image
from tools.p800_preview import lower_game_logic, make_preview


def packages():
    library = (ROOT / "memory" / "prompt_library.jsonl").read_text(encoding="utf-8")
    titles = {row["name"]: row["title"] for row in map(json.loads, library.splitlines())}
    games = {}
    source_root = ROOT / "games/p800"
    folders = [source_root / name for name in json.loads((source_root / "published.json").read_text())]
    for folder in folders:
        if not folder.is_dir() or not re.fullmatch(r"[a-z0-9-]+", folder.name):
            continue
        sources = list(folder.glob("*.HTML"))
        if len(sources) != 1:
            raise ValueError(f"Expected one board HTML file in {folder}")
        source = sources[0]
        if not source.with_suffix(".ARTX").is_file():
            raise ValueError(f"Missing board artwork for {source}")
        games[folder.name] = (titles.get(folder.name, folder.name.replace("-", " ").title()), source)
    return sorted(games.items(), key=lambda item: (item[1][0].casefold(), item[0]))


def add_card_file(card, path):
    name = card_name_83(path.name)
    data = path.read_bytes()
    if name in card and card[name] != data:
        raise ValueError(f"Conflicting card filename {name} from {path}")
    card[name] = data


def stage(destination):
    destination.mkdir(parents=True, exist_ok=True)
    games = packages()
    if not games:
        raise ValueError("No published /800png games under games/p800/")
    card = {}
    for path in (ROOT / "p800_runtime" / "storage").iterdir():
        if path.is_file() and path.name != "README.md":
            add_card_file(card, path)
    cards = []
    for slug, (title, source) in games:
        game = destination / slug
        game.mkdir(exist_ok=True)
        art = source.with_suffix(".ARTX")
        package = source.parent / "storage.zip"
        files = (source, art, *sorted(source.parent.glob("*.WAV")))
        for path in files:
            add_card_file(card, path)
        simulator = ""
        if package.is_file():
            # The submitted preview and compiled program belong to the same release.
            with ZipFile(package) as archive:
                if not all(archive.read(card_name_83(f.name)) == f.read_bytes() for f in files):
                    raise ValueError(f"{slug} changed since Submit. Submit it again before publishing.")
                if not archive.read(source.stem + ".JSH"):
                    raise ValueError(f"{slug} has an empty card program")
            shutil.copyfile(source.with_suffix(".p800.html"), game / "index.html")
            shutil.copyfile(package, game / "storage.zip")
            simulator = (f'<a href="https://jmrothberg.github.io/JMR-JS-CSS-FPGA-COMPUTER/'
                         f'web/native.html?game={source.stem}">FPGA simulator</a>')
        else:
            html = lower_game_logic(source.read_text(encoding="utf-8"))
            preview = make_preview(source, html, art.read_bytes())
            preview = preview.replace("<header>", '<header>\n    <a href="../" style="color:#9cd7ff">Library</a>', 1)
            (game / "index.html").write_text(preview, encoding="utf-8")
            with ZipFile(game / "storage.zip", "w", ZIP_DEFLATED) as store:
                for path in files:
                    store.write(path, path.name)
        title = escape(title)
        cards.append(f'''<li>
          <h2>{title}</h2>
          <div class="actions">
            <a class="play" href="{slug}/" aria-label="Play {title}">Play</a>
            <a href="{slug}/storage.zip" download aria-label="Download {title} storage files">Storage files</a> {simulator}
          </div>
        </li>''')
    # A Pages refresh must not replace the audited Finder disk with the local subset.
    if not ((destination / "800png-disk.zip").is_file() and
            any((src.parent / "storage.zip").exists() for _, (_, src) in games)):
        card.update(compile_sidecars(list(card.items()), strict=True))
        with TemporaryDirectory() as tmp:
            image = create_image(Path(tmp) / "800png.img", files=list(card.items()), include_storage=False)
            with ZipFile(destination / "800png-disk.zip", "w", ZIP_DEFLATED) as disk:
                disk.write(image, image.name)
    (destination / "index.html").write_text(INDEX.replace("{{games}}", "\n".join(cards)), encoding="utf-8")
    return len(games)


def stage_regular(destination):
    destination.mkdir(parents=True, exist_ok=True)
    cards = []
    regular = ROOT / "games/regular"
    published = json.loads((regular / "published.json").read_text())
    for folder in sorted(regular.iterdir()):
        if not folder.is_dir() or not re.fullmatch(r"[A-Za-z0-9-]+", folder.name):
            continue
        if folder.name not in published and not (folder / ".keeper").is_file():
            continue
        filename = (folder / ".keeper").read_text().strip() if (folder / ".keeper").exists() else published[folder.name]["file"]
        source = folder / Path(filename).name
        if not source.is_file():
            sources = list(folder.glob("*.html"))
            if len(sources) != 1:
                raise ValueError(f"Expected index.html or one playable HTML file in {folder}")
            source = sources[0]
        for file in folder.rglob("*"):
            relative = file.relative_to(folder)
            if (not file.is_file() or file.is_symlink() or file.suffix.lower() not in STATIC_SUFFIXES
                    or any(part.startswith(".") or part in EXCLUDED_DIRS for part in relative.parts)):
                continue
            if file.suffix.lower() == ".html" and file != source:
                continue
            target = destination / folder.name / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
        title = escape(folder.name.replace("-", " ").title())
        href = folder.name + "/" + quote(source.name)
        cards.append(f'<li><h2>{title}</h2><div><a class="play" href="{href}">Play</a></div></li>')
    index = (INDEX.replace("/800png Game Library", "Regular Game Library")
             .replace("Play with the KU5P Toolbox at 800 × 600. On a phone, tap “Show keyboard.”",
                      "Play browser games from the regular collection.")
             .replace('<a class="disk" href="800png-disk.zip" download>Download the full FPGA disk</a>',
                      '<a class="disk" href="../games/">Browse the existing game catalog</a>')
             .replace("{{games}}", "\n".join(cards)))
    (destination / "index.html").write_text(index, encoding="utf-8")
    return len(cards)


def publish(kind):
    remote = subprocess.check_output(["git", "remote", "get-url", "--push", "origin"], cwd=ROOT, text=True).strip()
    with TemporaryDirectory(prefix="p800-pages-") as tmp:
        checkout = Path(tmp) / "pages"

        def git(*args):
            subprocess.run(["git", *args], cwd=checkout, check=True)

        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "--single-branch",
                        "--branch", "gh-pages", remote, str(checkout)], check=True)
        git("sparse-checkout", "set", "--no-cone", "/games/index.html", "/games/browser-builds.html", "/games/launcher.json", "/games/p800-saved/", "/800png/", "/regular/")
        git("checkout", "gh-pages")
        folders = {"all": ("800png", "regular"), "launcher": ()}.get(kind, (kind,))
        counts = {}
        for folder in folders:
            build = stage if folder == "800png" else stage_regular
            build(checkout / folder)
        counts["games"] = stage_launcher(checkout / "games")
        rows = json.loads((checkout / "games" / "launcher.json").read_text())
        for folder in folders:
            version = "p800" if folder == "800png" else "regular"
            counts[folder] = sum(bool(row.get(version, {}).get("href")) for row in rows)
        git("add", "--", *folders, "games", "800png/index.html", "800png/storage.html", "regular/index.html", "regular/collection.html")
        changes = subprocess.check_output(["git", "diff", "--cached", "--name-only"], cwd=checkout)
        if changes:
            git("commit", "-m", "Refresh the published game libraries")
            git("push", "origin", "gh-pages")
    return counts


INDEX = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#101e31">
<title>/800png Game Library</title>
<style>
  :root { color-scheme: dark; font: 1rem/1.5 system-ui, sans-serif; }
  * { box-sizing: border-box; }
  body { margin: 0 auto; max-width: 62rem; padding: 2rem 1.25rem; background: #101e31; color: #edf5ff; }
  a { color: #9cd7ff; }
  a:focus-visible { outline: 3px solid #ffc975; outline-offset: 3px; }
  header { border-bottom: 1px solid #39526e; padding-bottom: 1.5rem; }
  h1 { font-size: clamp(2rem, 6vw, 3.5rem); letter-spacing: -.035em; margin: .55em 0 .15em; }
  p { margin: 0 0 1rem; color: #c1d2e5; }
  ul { list-style: none; padding: 0; display: grid; gap: 1rem;
       grid-template-columns: repeat(auto-fit, minmax(min(100%, 16rem), 1fr)); }
  li { padding: 1.1rem; display: grid; align-content: space-between; gap: 1rem;
       min-height: 8.5rem; border: 1px solid #39526e; border-radius: .75rem; background: #182b43; }
  h2 { font-size: 1.15rem; margin: 0; }
  .actions { display: flex; flex-wrap: wrap; align-items: center; gap: .75rem; }
  .play, .disk { display: inline-block; font-weight: 700; border-radius: .4rem;
                 padding: .65rem 1rem; background: #a6ddff; color: #10233a; text-decoration: none; }
</style>
</head>
<body>
<header>
  <nav><a href="../games/">All games</a></nav>
  <h1>/800png Game Library</h1>
  <p>Play with the KU5P Toolbox at 800 × 600. On a phone, tap “Show keyboard.”</p>
  <a class="disk" href="800png-disk.zip" download>Download the full FPGA disk</a>
</header>
<main>
  <ul>{{games}}</ul>
</main>
</body>
</html>
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?", help="Output directory for the /800png page")
    parser.add_argument("--publish", action="store_true", help="Publish the game libraries to gh-pages")
    parser.add_argument("--kind", choices=("all", "800png", "regular", "launcher"), help="Select a library")
    args = parser.parse_args()
    if args.publish == (args.destination is not None):
        parser.error("Choose an output directory or --publish.")
    if args.publish:
        for folder, count in publish(args.kind or "all").items():
            print(f"Published {count} games in {folder}/.")
    else:
        if args.kind in ("all", "launcher"):
            parser.error("Choose 800png or regular for a local output directory.")
        build = stage_regular if args.kind == "regular" else stage
        print(f"Staged {build(args.destination)} games.")

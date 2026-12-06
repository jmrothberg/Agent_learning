"""Build the GitHub Pages /800png library from published KU5P packages."""
import argparse
from html import escape
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "p800_runtime"))

from tools.make_sd_image import card_name_83, compile_sidecars, create_image
from tools.p800_preview import lower_game_logic, make_preview


def packages():
    library = (ROOT / "memory" / "prompt_library.jsonl").read_text(encoding="utf-8")
    titles = {row["name"]: row["title"] for row in map(json.loads, library.splitlines())}
    games = {}
    for folder in sorted((ROOT / "goodgame").glob("800png-*/*")):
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
        raise ValueError("No published /800png games under goodgame/800png-*/")
    card = {}
    for path in (ROOT / "p800_runtime" / "storage").iterdir():
        if path.is_file():
            add_card_file(card, path)
    cards = []
    for slug, (title, source) in games:
        game = destination / slug
        game.mkdir(exist_ok=True)
        art = source.with_suffix(".ARTX")
        html = lower_game_logic(source.read_text(encoding="utf-8"))
        preview = make_preview(source, html, art.read_bytes())
        preview = preview.replace("<header>", '<header>\n    <a href="../" style="color:#9cd7ff">Library</a>', 1)
        (game / "index.html").write_text(preview, encoding="utf-8")
        with ZipFile(game / "storage.zip", "w", ZIP_DEFLATED) as store:
            for path in (source, art, *sorted(source.parent.glob("*.WAV"))):
                store.write(path, path.name)
                add_card_file(card, path)
        title = escape(title)
        cards.append(f'''<li>
          <h2>{title}</h2>
          <div class="actions">
            <a class="play" href="{slug}/" aria-label="Play {title}">Play</a>
            <a href="{slug}/storage.zip" download aria-label="Download {title} storage files">Storage files</a>
          </div>
        </li>''')
    card.update(compile_sidecars(list(card.items()), strict=True))
    with TemporaryDirectory() as tmp:
        image = create_image(Path(tmp) / "800png.img", files=list(card.items()), include_storage=False)
        with ZipFile(destination / "800png-disk.zip", "w", ZIP_DEFLATED) as disk:
            disk.write(image, image.name)
    (destination / "index.html").write_text(INDEX.replace("{{games}}", "\n".join(cards)), encoding="utf-8")
    return len(games)


PAGES_LINK = '<p><a href="../800png/">Play /800png or download the FPGA disk</a></p>'


def publish():
    remote = subprocess.check_output(["git", "remote", "get-url", "--push", "origin"], cwd=ROOT, text=True).strip()
    with TemporaryDirectory(prefix="p800-pages-") as tmp:
        checkout = Path(tmp) / "pages"

        def git(*args):
            subprocess.run(["git", *args], cwd=checkout, check=True)

        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "--single-branch",
                        "--branch", "gh-pages", remote, str(checkout)], check=True)
        git("sparse-checkout", "set", "--no-cone", "/games/index.html", "/800png/")
        git("checkout", "gh-pages")
        count = stage(checkout / "800png")
        catalog = checkout / "games" / "index.html"
        page = catalog.read_text(encoding="utf-8")
        if PAGES_LINK not in page:
            heading = "<h1>Play Coding Box games</h1>"
            if heading not in page:
                raise ValueError("Could not find the main Games heading on gh-pages")
            catalog.write_text(page.replace(heading, heading + "\n" + PAGES_LINK, 1), encoding="utf-8")
        git("add", "--", "800png", "games/index.html")
        changes = subprocess.check_output(["git", "diff", "--cached", "--name-only"], cwd=checkout)
        if changes:
            git("commit", "-m", "Refresh the /800png game library and FPGA disk")
            git("push", "origin", "gh-pages")
    return count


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
    parser.add_argument("--publish", action="store_true", help="Publish /800png to the existing gh-pages branch")
    args = parser.parse_args()
    if args.publish == (args.destination is not None):
        parser.error("Choose an output directory or --publish.")
    if args.publish:
        print(f"Published {publish()} /800png games.")
    else:
        print(f"Staged {stage(args.destination)} /800png games.")

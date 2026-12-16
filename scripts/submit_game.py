"""Publish one completed suite build. Never publish traces, briefs or the suite folder."""
from __future__ import annotations

import fcntl
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "scripts")]
import game_portal
from browser_launcher import render_launcher
from stage_game_catalog import STATIC_SUFFIXES, EXCLUDED_DIRS, QUOTED_PATH

FPGA = ROOT.parent / "JMR-JS-CSS-FPGA-COMPUTER"
SITE = "https://jmrothberg.github.io/Agent_learning"
SIM = "https://jmrothberg.github.io/JMR-JS-CSS-FPGA-COMPUTER/web/native.html?game="


def git(repo, *args, env=None):
    return subprocess.check_output(["git", *args], cwd=repo, env=env, text=True).strip()


class Publication:
    """Start with a remote tree and stage only named files in a private Git index."""
    def __init__(self, repo, branch, folder):
        self.repo, self.branch, self.folder = repo, branch, folder
        folder.mkdir(exist_ok=True)
        git(repo, "fetch", "-q", "origin", f"refs/heads/{branch}:refs/remotes/origin/{branch}")
        self.base = git(repo, "rev-parse", "refs/remotes/origin/" + branch)
        self.env = dict(os.environ, GIT_DIR=git(repo, "rev-parse", "--absolute-git-dir"),
                        GIT_WORK_TREE=str(folder), GIT_INDEX_FILE=str(folder.with_suffix(".index")))
        git(folder, "read-tree", self.base, env=self.env)

    def export(self, *names):
        with TemporaryDirectory(dir=self.folder.parent) as tmp:
            tar = Path(tmp) / "source.tar"
            git(self.repo, "archive", "--output", str(tar), self.base, "--", *names)
            subprocess.run(["tar", "-xf", tar, "-C", self.folder], check=True)

    def commit(self, title, *names):
        git(self.folder, "add", "-f", "--", *names, env=self.env)
        tree = git(self.folder, "write-tree", env=self.env)
        self.revision = self.base if tree == git(self.repo, "rev-parse", self.base + "^{tree}") else git(
            self.repo, "commit-tree", tree, "-p", self.base, "-m", title)

    def push(self):
        if self.revision != self.base:
            git(self.repo, "push", "origin", f"{self.revision}:refs/heads/{self.branch}")
        if git(self.repo, "ls-remote", "origin", f"refs/heads/{self.branch}").split()[0] != self.revision:
            raise ValueError(f"Could not verify publication on {self.branch}.")

    def sync_checkout(self):
        # Publishing must never stage, stash or overwrite local work.
        if (self.branch != "main" or git(self.repo, "branch", "--show-current") != "main"
                or git(self.repo, "rev-parse", "HEAD") != self.base
                or git(self.repo, "status", "--porcelain")):
            return False
        return subprocess.run(["git", "merge", "--ff-only", "--no-overwrite-ignore", self.revision],
                              cwd=self.repo, stdout=subprocess.DEVNULL).returncode == 0


def copy_file(src, dst):
    if src.resolve() != src or not src.is_file() or not src.stat().st_size:
        raise ValueError(f"Missing or unsafe file: {src.name}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def package(key, scratch):
    item, source = game_portal.lookup(key)
    if "project" not in item or not re.fullmatch("[a-z0-9_-]+", item["id"]):
        raise ValueError("Select a completed batch entry.")
    project = game_portal.GAMES / item["project"]
    slug, kind = item["id"], item["kind"]
    rows = json.loads((project / "catalog.json").read_text())
    row = next(r for r in rows if r["name"] == slug)
    case = project / "source" / f"{int(row['n']):02d}-{slug}"
    log = [json.loads(line) for line in (case / "events.jsonl").read_text().splitlines() if line.strip()]
    tests = [e["data"] for e in log if e["kind"] == "test"]
    folder = scratch / "package" / slug
    folder.mkdir(parents=True)
    if kind == "p800":
        valid = any(t.get("p800_run_status") == "passed" and t.get("p800_review", {}).get("exported")
                    for t in tests)
        if not item["edited"] and not (valid and log[-1]["kind"] == "done"):
            raise ValueError("This build has no verified release. Only Play builds can be submitted.")
        src = project / slug
        board, = src.glob("*.HTML")
        if not re.fullmatch("[A-Z0-9]{1,8}", board.stem):
            raise ValueError("Invalid board filename")
        preview = project / f"{slug}.p800.html"
        if source.with_suffix(".p800.html").read_bytes() != preview.read_bytes():
            raise ValueError("The build is changing. Submit again when it finishes.")
        for path in [board, board.with_suffix(".ARTX"), *src.glob("*.WAV")]:
            checked = source.parent / "for_storage" / path.name
            if checked.read_bytes() != path.read_bytes():
                raise ValueError(f"The verified {path.name} does not match the selected release.")
            copy_file(path, folder / path.name)
        for path in src.iterdir():
            if re.fullmatch(board.stem + r"(?:-[0-9]+\.png|\.p800-atlas\.json)", path.name):
                copy_file(path, folder / path.name)
        copy_file(source, folder / (board.stem + ".source.html"))
        entry = board.stem + ".p800.html"
        copy_file(preview, folder / entry)
        item["card"] = board.stem
    else:
        if not source.name.endswith(".best.html") or not any(t.get("ok") for t in tests):
            raise ValueError("No passing browser build.")
        entry = "index.html"
        copy_file(source, folder / entry)
        refs = set(QUOTED_PATH.findall(source.read_text()))
        for path in source.parent.rglob("*"):
            rel = path.relative_to(source.parent)
            if not path.is_file() or path.suffix.lower() not in STATIC_SUFFIXES - {".html"}:
                continue
            if (any(p.startswith(".") or p in EXCLUDED_DIRS for p in rel.parts)
                    or rel.parts[0].startswith(("play-", "tmp", "review", "iter_"))
                    or len(rel.parts) == 1 and path.name not in refs and "./" + path.name not in refs):
                continue
            copy_file(path, folder / rel)
    suite = project / "suite.json"
    model = json.loads(suite.read_text())["model"] if suite.is_file() else "Amazon Ergo"
    item.update(entry=entry, model=Path(model).name, number=row["n"])
    return item, folder


def publish_pages(pages, item, folder, disk=None):
    slug, kind = item["id"], item["kind"]
    platform = "800png" if kind == "p800" else "regular"
    base = pages.folder / platform
    target = base / slug
    games = pages.folder / "games"
    pages.export("games/launcher.json", "800png/storage.html", "regular/collection.html")
    for name in ("regular", "800png"):
        (pages.folder / name).mkdir(exist_ok=True)
    rows = json.loads((games / "launcher.json").read_text())
    row = next((r for r in rows if r.get("slug") == slug), None)
    if not row:
        row = dict(slug=slug, n=item["number"], title=item["title"])
        rows.append(row)
    href = f"../{platform}/{slug}/"
    contents = (folder / item["entry"]).read_bytes()
    revision = sha256(contents).hexdigest()
    if (row.get(kind) or {}).get("revision") != revision:
        row[kind] = dict(status="yellow", note="Startup passed. Gameplay review pending.", revision=revision)
    row[kind]["href"] = href
    if kind == "p800":
        target.mkdir()
        (target / "index.html").write_bytes(contents)
        shutil.copyfile(folder / "storage.zip", target / "storage.zip")
        with ZipFile(base / "800png-disk.zip", "w", ZIP_DEFLATED) as z:
            z.write(disk, "800png.img")
        page = base / "storage.html"
        extra = f' <a href="{slug}/storage.zip" download>Storage files</a> <a href="{SIM}{item["card"]}">FPGA simulator</a>'
    else:
        shutil.copytree(folder, target)
        page, extra = base / "collection.html", ""
    listing = page.read_text()
    card = (f'<li><h2>{escape(item["title"])}</h2><div class="actions">'
            f'<a class="play" href="{slug}/">Play</a>{extra}</div></li>')
    pattern = r'<li>(?:(?!</li>).)*?href="' + re.escape(slug) + r'/[^"]*"(?:(?!</li>).)*?</li>'
    listing, count = re.subn(pattern, lambda _: card, listing, flags=re.S)
    if not count:
        if "</ul>" not in listing:
            raise ValueError("Missing collection list")
        listing = listing.replace("</ul>", card + "</ul>", 1)
    page.write_text(listing)
    render_launcher(games, rows)
    pages.commit("Publish " + item["title"], "games/index.html", "games/launcher.json",
                 "regular/index.html", "800png/index.html", f"{platform}/{slug}",
                 str(page.relative_to(pages.folder)),
                 *(["800png/800png-disk.zip"] if disk else []))
    return f"{SITE}/{platform}/{slug}/"


def board_package(folder, item, release):
    """Keep the FPGA compiler's exact program together with its card inputs."""
    stem = item["card"]
    storage = release / "storage"
    with ZipFile(folder / "storage.zip", "w", ZIP_DEFLATED) as bundle:
        for ext, short in (("HTML", "HTM"), ("ARTX", "ART"), ("JSH", "JSH")):
            path = storage / (stem + "." + ext)
            if ext != "JSH" and path.read_bytes() != (folder / path.name).read_bytes():
                raise ValueError("Card input differs from the selected package.")
            bundle.write(path, stem + "." + short)
        for wav in sorted(folder.glob("*.WAV")):
            bundle.write(wav, wav.name)


def stage_main(pub, item, folder):
    slug, kind = item["id"], item["kind"]
    path = Path("games") / kind
    catalog = path / "published.json"
    pub.export(str(catalog))
    records = json.loads((pub.folder / catalog).read_text())
    if kind == "p800":
        records = sorted(set(records) | {slug})
        target = (f"\n\n[Download the card files]({SITE}/800png/{slug}/storage.zip) · "
                  f"[FPGA simulator]({SIM}{item['card']})\n\n"
                  f"In the KU5P host, press **F8**, select **Host file** and choose "
                  f"`{item['card']}.HTML`. Keep its artwork and sounds in this folder.")
    else:
        records[slug] = dict(file=item['entry'], title=item['title'],
                             sha256=sha256((folder/item['entry']).read_bytes()).hexdigest(), curated=True)
        target = ""
    (pub.folder / catalog).write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")
    (folder / "README.md").write_text(
        f"# {item['title']}\n\n[Play in Chrome]({SITE}/{'800png' if kind=='p800' else 'regular'}/{slug}/)"
        + target + f"\n\nThe batch used {item['model']}.\n")
    shutil.copytree(folder, pub.folder / path / slug)
    pub.commit("Submit " + item['title'] + " from the batch room", str(catalog), str(path / slug))


def prepare_fpga(folder, item, scratch):
    release = scratch / "board"
    pub = Publication(FPGA, "main", release)
    pub.export("tools", "storage", "desktop", "functional_model", "hardware_model",
               "resources", "build", "web", "README.md", "rtl", "vectors")
    stem = item["card"]
    print("Compiling with the FPGA release and verifying the card. This takes several minutes.", flush=True)
    subprocess.run([sys.executable, "-B", "tools/import_game.py", folder / (stem + ".HTML"),
                    item["id"], item["title"]], cwd=release, check=True)
    pub.commit("Add " + item["title"] + " to the simulator card", "storage", "README.md",
               "build/JS_KU5P.zip", "build/SHA256SUMS", "build/capabilities.json", "build/development.img")
    board_package(folder, item, release)
    return pub


def confirm(item):
    # macOS may receive the custom link from any site. Require a local action
    # before the user's Git credentials are used to publish anything.
    action = "GitHub Pages and FPGA Finder" if item["kind"] == "p800" else "GitHub Pages"
    message = f"Publish {item['title']} from {item['model']} to {action}? Only the Play version will be shared."
    command = ['osascript', '-e', 'on run argv', '-e',
               'display dialog (item 1 of argv) with title "Agent_learning" buttons {"Cancel", "Publish"} '
               'default button "Publish" cancel button "Cancel"', '-e', 'end run', message]
    return subprocess.run(command).returncode == 0


def submit(key):
    with TemporaryDirectory(prefix="game-submit-") as tmp:
        scratch = Path(tmp).resolve()
        item, folder = package(key, scratch)
        if not confirm(item):
            return
        with (game_portal.GAMES / ".publish-lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            fpga = prepare_fpga(folder, item, scratch) if item["kind"] == "p800" else None
            main = Publication(ROOT, "main", scratch / "library")
            pages = Publication(ROOT, "gh-pages", scratch / "pages")
            stage_main(main, item, folder)
            url = publish_pages(pages, item, folder, fpga.folder / "build/development.img" if fpga else None)
            for pub in (fpga, main, pages):
                if pub:
                    print(f"Publishing {pub.repo.name} · {pub.branch}", flush=True)
                    pub.push()
            if main.sync_checkout():
                game_portal.after_save(ROOT / "games" / item["kind"] / item["id"] / item["entry"], item["model"])
            else:
                print("Published on GitHub. Local files were left alone because the checkout differs.")
            if fpga and not fpga.sync_checkout():
                print("The local FPGA checkout differs. The online simulator has the submitted card.")
            print("Published. GitHub Pages may take a few minutes to update.\n" + url)
            if fpga:
                print(SIM + item["card"])


if __name__ == "__main__":
    if len(sys.argv) != 2 or not re.fullmatch("[0-9a-f]{24}", sys.argv[1]):
        raise SystemExit("Choose Submit next to Play in a batch room.")
    try:
        submit(sys.argv[1])
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Submission stopped. Your batch is safe. {exc}") from exc

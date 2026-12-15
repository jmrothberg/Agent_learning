"""Build the local launcher from harness-accepted builds and curated samples."""
from hashlib import sha256
from html import escape, unescape
import json
from pathlib import Path
import os
import re
from urllib.parse import quote, unquote

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "games"
OUTPUT = GAMES / "browser-builds.html"
RECENT = "player-review-24"
OLDER_BATCHES = {"deepseek-3d-arcade", "deepseek-art-pass", "deepseek-tuning"}
IGNORED = {"p800", "eval_seed_edits", "traces", "goals", "game-memory"}
GENERIC_TITLES = {"game", "html game", "untitled", "game prototype"}


def game_title(path: Path, catalog_titles: dict[Path, str] | None = None) -> str:
    if catalog_titles and path.parent in catalog_titles:
        return catalog_titles[path.parent]
    if path.parent.name == "3d-corridor":
        return "Quake — Target Practice"
    source = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"<title[^>]*>(.*?)</title>", source, re.IGNORECASE | re.DOTALL)
    if match:
        title = " ".join(unescape(match[1]).split())
        if title and title.lower() not in GENERIC_TITLES:
            return title
    folder = path.parent.name
    return folder.replace("-", " ").replace("_", " ").title()


def catalog_build_verified(path: Path) -> bool:
    """Match the saved build to bytes that passed the browser checks."""
    stem = path.name.removesuffix(".best.html")
    source = path.read_bytes()
    require_evidence = (path.parent / ".require-probe-evidence").is_file()
    require_visible_draws = (path.parent / ".require-visible-draws").is_file()
    for trace in sorted((path.parent / "traces").glob(f"{stem}__*.jsonl"), reverse=True):
        snapshots = path.parent / "snapshots" / trace.stem
        snapshot_names = {}
        quarantined = False
        for line in trace.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("kind") == "probe_quarantined":
                quarantined = True
            iteration = event.get("iteration")
            if event.get("kind") == "code_snapshot" and isinstance(iteration, int):
                recorded = Path(event.get("snapshot") or "").name
                if re.fullmatch(r"iter_\d+\.html", recorded):
                    snapshot_names[iteration] = recorded
            passed = (
                event.get("kind") == "final_iter_test_passed"
                or (event.get("kind") == "iter_summary" and event.get("ok") is True)
            )
            if require_evidence:
                total = event.get("probes_total")
                passed = (
                    passed and not quarantined and isinstance(total, int)
                    and total > 0 and event.get("probes_passed") == total
                )
            if require_visible_draws:
                passed = passed and (event.get("drawn_asset_check") or {}).get("visible_draws_only") is True
            if passed and isinstance(iteration, int):
                snapshot = snapshots / snapshot_names.get(iteration, f"iter_{iteration:02d}.html")
                if snapshot.is_file() and snapshot.read_bytes() == source:
                    return True
    return False


def catalog_titles_by_folder() -> dict[Path, str]:
    rows = (ROOT / "memory" / "prompt_library.jsonl").read_text(encoding="utf-8").splitlines()
    titles = {row["n"]: row["title"] for row in map(json.loads, rows) if "n" in row}
    by_folder = {}
    for manifest in GAMES.glob("catalog-overnight-*/jobs.json"):
        for job in json.loads(manifest.read_text(encoding="utf-8")):
            source = re.fullmatch(r"prompt catalog #(\d+)", job.get("source", ""))
            if source and (title := titles.get(int(source[1]))):
                by_folder[manifest.parent / job["name"]] = title
    return by_folder


def accepted_games() -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    catalog_titles = catalog_titles_by_folder()
    newest: dict[tuple[str, ...], Path] = {}
    for path in GAMES.rglob("*.best.html"):
        relative = path.relative_to(GAMES)
        batch = relative.parts[0]
        if len(relative.parts) < 2 or batch.startswith(".") or batch.startswith("_") or batch in IGNORED:
            continue
        if path.stat().st_size <= 500 or any(part in {"traces", "snapshots", "candidates"} for part in relative.parts):
            continue
        if not catalog_build_verified(path):
            continue
        key = relative.parts[:-1]
        if batch in OLDER_BATCHES and len(key) == 3 and key[-1] == "polished":
            key = key[:2]
        current = newest.get(key)
        if current is None or (path.stat().st_mtime_ns, path.name) > (current.stat().st_mtime_ns, current.name):
            newest[key] = path

    latest_catalog: dict[str, Path] = {}
    for key, path in newest.items():
        if len(key) < 2 or not (key[0] == RECENT or key[0].startswith("catalog-overnight-")):
            continue
        slug = "quake-65" if key[1] == "3d-corridor" else key[1]
        older = latest_catalog.get(slug)
        if older is None or path.stat().st_mtime_ns > older.stat().st_mtime_ns:
            latest_catalog[slug] = path

    recent = [(game_title(path, catalog_titles), path) for path in latest_catalog.values()]
    earlier = []
    for key, path in newest.items():
        if key[0] == RECENT or key[0].startswith("catalog-overnight-"):
            continue
        if key[0] in OLDER_BATCHES and len(key) > 1:
            slug = "quake-65" if key[1] == "3d-corridor" else key[1]
            if slug in latest_catalog:
                continue
        earlier.append((game_title(path, catalog_titles), path))
    return recent, earlier


def saved_collection(folder: Path) -> list[tuple[str, Path]]:
    """A compact collection keeps the exact bytes accepted at export."""
    manifest = folder / "catalog.json"
    if not manifest.is_file():
        return []
    items = []
    for name, row in json.loads(manifest.read_text()).items():
        if row.get("saved") or row.get("curated") or name.isupper():
            continue
        game = folder / name / row["file"]
        if (game.resolve().is_relative_to(folder.resolve()) and game.is_file()
                and sha256(game.read_bytes()).hexdigest() == row["sha256"]):
            items.append((row.get("title") or name.replace("-", " ").title(), game))
    return items


def curated_games() -> list[tuple[str, Path]]:
    folder = GAMES / "regular"
    rows = json.loads((folder / "published.json").read_text())
    return [(row["title"], folder / name / row["file"]) for name, row in rows.items()]


def section(label: str, games: list[tuple[str, Path]]) -> str:
    if not games:
        return ""
    rows = []
    for title, path in sorted(games, key=lambda game: (game[0].casefold(), game[1])):
        href = quote(Path(os.path.relpath(path, GAMES)).as_posix())
        rows.append(f'<li><a href="{href}">{escape(title)}</a></li>')
    return f'<section><h2>{label} <small>{len(rows)}</small></h2><ul>{"".join(rows)}</ul></section>'


def main() -> None:
    recent, earlier = accepted_games()
    curated = curated_games()
    GAMES.mkdir(exist_ok=True)
    manifest = max(GAMES.glob("catalog-overnight-*/jobs.json"), default=None)
    current = []
    status = ""
    if manifest is not None:
        try:
            names = {job["name"] for job in json.loads(manifest.read_text())}
        except (OSError, ValueError, KeyError, TypeError):
            names = set()
        if names:
            current = [
                game for game in recent
                if game[1].parent.parent == manifest.parent and game[1].parent.name in names
            ]
            recent = [game for game in recent if game not in current]
            status = f"<p>Current catalog has {len(current)} of {len(names)} builds that passed.</p>"
    sections = "\n".join((
        section("Browser games", saved_collection(GAMES / "regular")),
        section("800png previews", saved_collection(GAMES / "p800")),
        section("Current catalog", current),
        section("Recent builds", recent),
        section("Saved projects", earlier),
        section("Curated examples", curated),
    ))
    page = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Play Coding Box games</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0 auto; max-width: 65rem; padding: 2.5rem 1.25rem; background: #f4f5f8;
         color: #1c2738; font: 1rem/1.5 system-ui, sans-serif; }
  h1 { margin: 0 0 .25rem; font-size: clamp(2rem, 6vw, 3.5rem); }
  h2 { margin-top: 2rem; }
  small { color: #506277; font-size: .8rem; margin-left: .25rem; }
  label { display: block; margin-bottom: .3rem; font-weight: 600; }
  input { width: min(100%, 28rem); padding: .75rem; font: inherit; border: 1px solid #64748b;
          border-radius: .45rem; background: #fff; color: inherit; }
  ul { list-style: none; padding: 0; display: grid;
       grid-template-columns: repeat(auto-fit, minmax(min(100%, 14rem), 1fr)); gap: .55rem; }
  li a { display: block; height: 100%; padding: .75rem .9rem; color: #164b85;
         background: white; border: 1px solid #d9e1ea; border-radius: .5rem; }
  li a:hover { background: #e9f1fc; }
  a:focus-visible, input:focus-visible { outline: 3px solid #165bbd; outline-offset: 2px; }
</style>
</head>
<body>
<h1>Play Coding Box games</h1>
<p>Open a game below to play.</p>
""" + status + """
<label for="search">Find a game</label>
<input type="search" id="search" autocomplete="off">
<p id="empty" role="status" hidden>No matching games.</p>
""" + sections + """
<script>
const search = document.querySelector("#search");
const sections = document.querySelectorAll("section");
search.addEventListener("input", () => {
  const query = search.value.trim().toLowerCase();
  let total = 0;
  for (const section of sections) {
    let count = 0;
    for (const item of section.querySelectorAll("li")) {
      item.hidden = !item.textContent.toLowerCase().includes(query);
      if (!item.hidden) count++;
    }
    section.hidden = count === 0;
    section.querySelector("small").textContent = count;
    total += count;
  }
  document.querySelector("#empty").hidden = total > 0;
});
</script>
</body>
</html>
"""
    OUTPUT.write_text(page, encoding="utf-8")
    print(f"{OUTPUT} — {len(current)} current, {len(recent)} recent, {len(earlier)} earlier, {len(curated)} curated")


if __name__ == "__main__":
    main()

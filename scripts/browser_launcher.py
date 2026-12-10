"""Publish a joint launcher from saved game builds and their recorded checks."""
from hashlib import sha256
from html import escape, unescape
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("browser_launcher.html")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def entry(status, note, href=None, revision=None):
    return dict(status=status, note=note, href=href, revision=revision)


def regular_result(href, root, old):
    file = (root / "games" / unquote(href)).resolve()
    if not file.is_relative_to(root) or not file.is_file():
        return old or entry("yellow", "Published build. Controls unconfirmed.", href)
    source = file.read_bytes()
    digest = sha256(source).hexdigest()
    for trace in file.parent.glob("traces/" + file.name.removesuffix(".best.html") + "__*.jsonl"):
        for line in trace.open():
            e = json.loads(line)
            if e.get("kind") != "iter_summary" or not e.get("ok") or not isinstance(e.get("iteration"), int):
                continue
            snap = file.parent / "snapshots" / trace.stem / f"iter_{e['iteration']:02d}.html"
            if not snap.is_file() or snap.read_bytes() != source:
                continue
            total = e.get("probes_total") or 0
            if (total and e.get("probes_passed") == total and e.get("action_frame_captured")
                    and not any(e.get(k) for k in ("static_action", "frozen_canvas", "soft_warnings", "page_errors", "console_errors"))):
                return entry("green", f"Input captured. All {total} checks passed.", href, digest)
    if old and old.get("revision") == digest:
        return old
    return entry("yellow", "Published build. Full gameplay unconfirmed.", href, digest)


def collect_regular(archive, folder, previous, catalog):
    jobs = {}
    for manifest in sorted((ROOT / "games").glob("catalog-overnight-*/jobs.json")):
        for job in read(manifest):
            match = re.fullmatch(r"prompt catalog #(\d+)", job.get("source", ""))
            if match:
                jobs[manifest.parent.name + "/" + job["name"]] = int(match[1])
    old_regular = {r["regular"]["href"]: r for r in previous if r.get("regular", {}).get("href")}
    extras = []
    for href, label in re.findall(r'<li><a href="([^"]+)">([^<]+)</a></li>', archive):
        href, label = unescape(href), unescape(label)
        old = old_regular.get(href, {})
        n = jobs.get(str(Path(unquote(href)).parent), old.get("n"))
        row = catalog.get(n)
        if not row or "regular" in row:
            row = {"title": label}
            extras.append(row)
        r = regular_result(href, ROOT, old.get("regular"))
        row["regular"] = {**r, "label": label}
    regular_page = folder.parent / "regular" / "collection.html"
    if regular_page.is_file():
        for href, label in re.findall(r'<a class="play" href="([^"]+)">([^<]+)</a>', regular_page.read_text()):
            slug = href.split("/")[0]
            row = next((r for r in catalog.values() if r["slug"] == slug and "regular" not in r), None)
            if row is None:
                row = {"title": slug.replace("-", " ").title()}
                extras.append(row)
            row["regular"] = entry("yellow", "Published browser build.", "../regular/" + href)
    return extras


def saved_preview(folder, row, source, revision):
    """Package the exact measured snapshot with the sheets from its own session."""
    from tools.p800_preview import make_preview, prepare_preview

    if sha256(source.read_bytes()).hexdigest() != revision:
        raise ValueError(f"Saved source changed for {row['title']}")
    case = source.parents[2]
    stem = source.parent.name.split("__run_")[0]
    href = f"p800-saved/{row['slug']}/{revision[:16]}.html"
    target = folder / href
    if target.is_file():
        return href
    target.parent.mkdir(parents=True, exist_ok=True)
    current = case / (stem + ".html")
    preview = case / (stem + ".p800.html")
    # The live filename can be overwritten by a subsequent, rejected build.
    # Reuse a preview only when the final measured iteration exported this source.
    log = case / "events.jsonl"
    if current.is_file() and preview.is_file() and log.is_file() and current.read_bytes() == source.read_bytes():
        reports = [event["data"] for event in map(json.loads, log.read_text().splitlines()) if event.get("kind") == "test"]
        if reports:
            last = reports[-1]
            review = last.get("p800_review", {})
            if (last.get("iteration") == int(source.stem.split("_")[-1]) and last.get("ok")
                    and review.get("board") == "passed" and review.get("exported") and review.get("browser_ready")):
                shutil.copyfile(preview, target)
                return href
    atlas = case / (stem + ".p800-atlas.json")
    sheets = [s["file"] for s in read(atlas)] if atlas.is_file() else []
    with TemporaryDirectory() as scratch:
        incoming = Path(scratch) / "inputs"
        incoming.mkdir()
        game = incoming / (stem + ".html")
        shutil.copyfile(source, game)
        for asset in [*(case / s for s in sheets), *case.glob("*.WAV"), *case.glob("*.ARTX")]:
            shutil.copyfile(asset, incoming / asset.name)
        stage = Path(scratch) / (stem + ".HTML")
        html, art = prepare_preview(game, stage, sheets)
        target.write_text(make_preview(stage, html, art), encoding="utf-8")
    return href


def collect_p800(folder, catalog, previous):
    prior = {r["n"]: r["p800"] for r in previous if r.get("n") and r.get("p800")}
    package_page = folder.parent / "800png" / "storage.html"
    packaged = set(re.findall(r'class="play" href="([a-z0-9-]+)/"', package_page.read_text())) if package_page.exists() else set()
    batches = sorted((ROOT / "games").glob("p800-catalog-playthrough-*/catalog-player-iterations/p800-runtime-results.json"))
    results = read(batches[-1]) if batches else {}
    replay = {}
    if batches:
        review = batches[-1].parent
        audit = review / "platform-audit" / "heap-compat-replay"
        for receipt in sorted(audit.rglob("*.json")):
            e = read(receipt)
            if isinstance(e, dict) and e.get("board") == "passed" and e.get("gui") is True and e.get("original"):
                replay[e["n"]] = e
    manual = read(ROOT / "goodgame/800png/reviews.json")
    for n, row in catalog.items():
        old = prior.get(n)
        key = f"{n:02d}-{row['slug']}"
        result = results.get(key, {})
        rev = result.get("revision") or {}
        if row["slug"] in packaged:
            # A curated package can be a different revision from the latest batch.
            href = "../800png/" + row["slug"] + "/"
            source_dir = ROOT / "goodgame/800png" / row["slug"]
            note = "Published KU5P package. Full gameplay unconfirmed."
            for source in source_dir.glob("*.HTML"):
                checksum = sha256(source.read_bytes() + source.with_suffix(".ARTX").read_bytes()).hexdigest()
                note = manual.get(checksum, note)
            row["p800"] = entry("yellow", note, href)
        elif result.get("status") == "passed":
            href = saved_preview(folder, row, review.parent / rev["source"], rev["sha256"])
            good = rev["inputs"] > 0 and rev["confirmed"] == rev["inputs"] and not rev["notes"]
            note = f"{rev['confirmed']} of {rev['inputs']} input checks confirmed." if rev["inputs"] else "Startup passed. Controls unconfirmed."
            if rev["notes"] and rev["confirmed"] == rev["inputs"] and rev["inputs"]:
                note += " Other playtest findings remain."
            row["p800"] = entry("green" if good else "yellow", note, href, rev["sha256"])
        elif n in replay:
            e = replay[n]
            href = saved_preview(folder, row, ROOT / e["original"], e["sha256"])
            row["p800"] = entry("yellow", "Chrome and KU5P startup passed. Controls unconfirmed.", href, e["sha256"])
        elif old and (not result or (old.get("href", "") and old.get("revision") != rev.get("sha256") and old.get("revision"))):
            row["p800"] = old
        elif result.get("status") == "failed":
            diagnostic = " ".join(rev.get("notes") or [])
            chrome_stopped = "stopped" in diagnostic.lower() and ("Chrome" in diagnostic or ".HTM stopped" in diagnostic)
            if chrome_stopped or rev.get("board") != "rejected":
                row["p800"] = entry("red", "The P800 game stopped during replay.")
            else:
                row["p800"] = entry("yellow", "KU5P rejected this build. No verified Chrome release.")
        else:
            row["p800"] = entry("yellow", "No verified P800 build.")


def cell(info, platform, title):
    if not info:
        return '<td class="missing"><span>No published build</span></td>'
    status = info["status"]
    words = {"red": "Doesn’t run", "green": "Works great", "yellow": "Might have issues"}
    parts = [f'<span class="badge {status}">{words[status]}</span>']
    if href := info.get("href"):
        parts.append(f'<a class="play" aria-label="{escape(title, quote=True)} · {platform}" href="{escape(href, quote=True)}">Play <span aria-hidden="true">↗</span></a>')
    parts.append("<small>" + escape(info["note"]) + "</small>")
    if info.get("label") and info["label"] != title:
        parts.append('<small class="variant">Earlier build · ' + escape(info["label"]) + '</small>')
    return "<td>" + "".join(parts) + "</td>"


def stage_launcher(folder):
    template = TEMPLATE.read_text(encoding="utf-8")
    source = folder / "index.html"
    archive = folder / "browser-builds.html"
    if '<h1>Play Coding Box games</h1>' in source.read_text() and '<li><a href=' in source.read_text():
        shutil.copyfile(source, archive)
    if not archive.is_file():
        raise ValueError("The existing browser game catalog is missing.")
    for name, backup in (("800png", "storage.html"), ("regular", "collection.html")):
        page = folder.parent / name / "index.html"
        if page.exists() and 'id="version"' not in page.read_text():
            shutil.copyfile(page, page.with_name(backup))
    snapshot = folder / "launcher.json"
    previous = read(snapshot) if snapshot.exists() else []
    catalog = {r["n"]: dict(n=r["n"], slug=r["name"], title=r["title"]) for r in map(json.loads, (ROOT / "memory/prompt_library.jsonl").read_text().splitlines())}
    extras = collect_regular(archive.read_text(), folder, previous, catalog)
    collect_p800(folder, catalog, previous)
    rows = [*catalog.values(), *extras]
    rendered = []
    for row in rows:
        title = row["title"]
        number = f'<span class="num">{row["n"]:02}</span>' if row.get("n") else ""
        a, b = row.get("regular"), row.get("p800")
        rendered.append('<tr><th scope="row">' + number + escape(title) + '</th>'
                        + cell(a, "Regular Chrome", title) + cell(b, "P800 Chrome", title) + '</tr>')
    page = template.replace("{{rows}}", "\n".join(rendered)).replace("{{count}}", str(len(rows)))
    source.write_text(page, encoding="utf-8")
    for name, selected in (("regular", "1"), ("800png", "2")):
        landing = folder.parent / name / "index.html"
        landing.write_text(page.replace("<head>", '<head><base href="../games/">', 1)
                           .replace('data-start="0"', f'data-start="{selected}"', 1), encoding="utf-8")
    snapshot.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    return len(rows)

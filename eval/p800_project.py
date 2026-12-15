"""Build a file:// playtest index from a project's catalog.json and live batch logs."""
import argparse
import json
import sys
import time
from html import escape
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from game_portal import _replace, project_game, project_preview


def events(case):
    path = case / "events.jsonl"
    if path.exists():
        with path.open() as lines:
            for line in lines:
                if line.endswith("\n"):
                    yield json.loads(line)


def render(root):
    root = root.resolve()
    catalog = json.loads((root / "catalog.json").read_text())
    suite = json.loads((root / "suite.json").read_text()) if (root / "suite.json").exists() else {}
    status = (root / "status.txt").read_text() if (root / "status.txt").exists() else ""
    stopped = status.startswith("Stopped")
    browser = suite.get("mode") == "regular"
    groups = {}
    published = reviewed = started = held = attempts = issues = 0
    for row in sorted(catalog, key=lambda r: (r["batch"] or 999, r["n"])):
        slug = row["name"]
        case = root / "source" / f"{row['n']:02d}-{slug}"
        log = list(events(case))
        tests = [e["data"] for e in log if e["kind"] == "test"]
        attempts += len({test["iteration"] for test in tests})
        build = max((int(e["text"].split()[-1].split("/")[0]) for e in log
                     if e["kind"] == "phase" and e["text"].startswith("P800 build ")), default=0)
        if browser:
            build = len(tests)
        started += any(e["kind"] in ("batch_stream", "brief_verified") for e in log)
        held += bool(row["needs"])
        notes = case / "playtest.md"
        finished = any(e["kind"] == "done" for e in log)
        reviewed += notes.exists()
        link = ""
        state = "Not started" if stopped else "Queued"
        if row["needs"]:
            state = escape(row["needs"])
        elif log:
            last = log[-1]
            state = {"batch_queue": "Waiting for model", "brief_verified": "Starting request", "await_user": "Review submitted",
                     "exception": "Interrupted", "error": "Check log",
                     "done": "No release"}.get(last["kind"], escape(last["text"][:60]))
            if last["kind"] == "info" and last["text"].startswith("Requeuing"):
                state = "Queued"
            if last["kind"] == "activity":
                state = escape((last.get("data") or {}).get("label") or last["text"])
            if last["kind"] == "batch_stream":
                state += " game" if build else " plan"
                progress = last.get("data") or {}
                if progress.get("seconds"):
                    state += f' · {progress["seconds"] // 60}m {progress["seconds"] % 60:02}s · {progress["chars"]:,} chars'
            if (case / "review.json").exists():
                state = "Playtest"
            elif last["kind"] == "error" and last["text"].startswith("P800 reached its iteration count"):
                state = "No verified build"
            if stopped and last["kind"] not in ("done", "error", "exception"):
                state = "Stopped"
            page = root / (slug + ".p800.html")
            game = project_game(root, row, last)
            edited = game and game[0]["edited"]
            if browser and game and game[1].name.endswith(".best.html"):
                published += 1
                state = "Passed browser checks"
                link = f'<a class="play" href="{quote(str(game[1].relative_to(root)))}">Play ↗</a>'
            elif not browser and page.is_file() and (edited or (finished and any(t.get("p800_run_status") == "passed" and
                    t.get("p800_review", {}).get("exported") for t in tests))):
                published += 1
                state = "Updated in Agent_learning" if edited else "Passed startup"
                link = f'<a class="play" href="{quote(page.name)}">Play ↗</a>'
            issue = case / "gameplay-issue.txt"
            if not edited and issue.is_file():
                issues += 1
                state += " · " + escape(issue.read_text().strip())
            if not browser and (trial := project_preview(root, row)):
                # Restoring an older passing build rewrites the public page last.
                # Compare with the frozen preview's original build time instead.
                verified = game[1].with_suffix(".p800.html") if game else page
                if not verified.is_file():
                    verified = page
                if not link or trial.stat().st_mtime_ns > verified.stat().st_mtime_ns:
                    label = "Try newer draft in Chrome" if link else "Try in Chrome"
                    link += f'<a class="trial" href="{quote(str(trial.relative_to(root)))}">{label} ↗</a>'
            if game:
                link += f'<a class="edit" href="agentlearning://edit/{game[0]["key"]}">Edit in Agent_learning</a>'
        details = ""
        for file, title in (("request.txt", "Brief"), ("events.jsonl", "Log")):
            if (case / file).is_file():
                details += f'<a href="{quote(str((case / file).relative_to(root)))}">{title}</a> '
        if log and any(e["kind"] == "brief_verified" and e["data"]["sha256"] != row["sha256"] for e in log):
            state = "Brief changed"
        review = ""
        if notes.exists():
            frames = sorted(case.glob("play-*-*.png"))
            for test in tests if suite else []:
                evidence = test.get("p800_review", {}).get("play_sequence", [])
                shots = [frame["path"] for frame in evidence[:1] + evidence[-1:]]
                if test.get("screenshot"):
                    shots.append(test["screenshot"])
                for shot in shots:
                    path = Path(shot).resolve()
                    if path.is_file() and path.is_relative_to(case) and path not in frames:
                        frames.append(path)
            pictures = "".join(
                f'<a href="{quote(str(frame.relative_to(root)))}"><img loading="lazy" src="{quote(str(frame.relative_to(root)))}" alt="{escape(frame.stem)}"></a>'
                for frame in frames)
            heading = "Automated checks" if suite else "Playtest and feedback"
            review = (f'<details><summary>{heading}</summary><section>' +
                      escape(notes.read_text().replace("## ", "")) + '</section>' + pictures + '</details>')
        group = f'Batch {row["batch"]}' if row["batch"] else "Source material needed"
        groups.setdefault(group, []).append(
            f'<article><span>#{row["n"]:02d}</span><b>{escape(row["title"])}</b>'
            f'<span>{state}</span><span>{str(build) + "/4" if build else "—"}</span>'
            f'<div>{link}</div></article><div class="files">{details}</div>{review}')
    body = "".join(f'<h2>{title}</h2>' + "".join(items) for title, items in groups.items())
    page = (Path(__file__).with_suffix(".html").read_text()
            .replace("<!--TITLE-->", escape(suite.get("title", "Ergo · 800png")))
            .replace("<!--STATUS-->", escape(status))
            .replace("<!--CHECKS-->", "the browser checks" if browser else "KU5P and Chrome startup")
            .replace("<!--DRAFTS-->", "" if browser else "Try in Chrome opens an unverified draft. It may have errors.")
            .replace("<!--REVIEW-->", "Automated checks" if suite else "Reviews")
            .replace("<!--ROWS-->", body)
            .replace("<!--TOTAL-->", f"{started} of {len(catalog)} started · {attempts} {'build' if attempts == 1 else 'builds'} checked · "
                                      f"{published} passed startup · {issues} gameplay issues flagged · {reviewed} reviewed · {held} on hold"))
    index = root / "index.html"
    if not index.exists() or index.read_text() != page:
        _replace(index, page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        render(args.project)
        if not args.watch:
            break
        time.sleep(10)

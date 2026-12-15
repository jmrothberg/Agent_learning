"""Chat controls for parallel P800 game builds on one local vLLM server."""
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from p800_library import p800_package_ready, source_dir, new_run, read_case_events, staged_package_present
from prompt_library import effective_prompt, load_prompt_library

ROOT = Path(__file__).resolve().parents[1]
USAGE = ("Originals: /batch new Race on ice | Explore a sunken city. Separate games with |. "
         "Use /games for game numbers. Try /batch 4 9 21, /batch missing, or /batch all. "
         "Use /mode wait to review games or /mode auto for automatic repair. "
         "Use /batch status, /batch feedback N <player note>, or /batch accept N.")


def original_rows(text, games):
    from assets import jmr_title_stem

    prompts = [part.strip() for part in text.split("|")]
    if not all(prompts):
        raise ValueError("Give each game a prompt. Try /batch new Race on ice | Explore a sunken city")
    taken = {row["name"].lower() for row in load_prompt_library()}
    if games.is_dir():
        taken.update(p.name.lower().removesuffix(".p800.html") for p in games.iterdir())
    rows = []
    for n, prompt in enumerate(prompts, 1):
        base = jmr_title_stem(prompt).lower()
        name = base
        serial = 1
        while name in taken:
            serial += 1
            suffix = str(serial)
            name = base[:8-len(suffix)] + suffix
        taken.add(name)
        rows.append(dict(n=n, name=name, title=" ".join(prompt.split())[:64], prompt=prompt))
    return rows


def original_list(rows):
    return "\n".join(f"{r['n']}. {r['title']} ({r['name']})" for r in rows)


def batch_status(folder):
    reviews = sorted(p.parent.name for p in folder.glob("*/review.json"))
    ready = []
    held = []
    unverified = []
    unavailable = []
    errors = []
    active = []
    for log in sorted(folder.glob("*/events.jsonl")):
        events = read_case_events(log)
        if not events:
            continue
        last = events[-1]
        name = log.parent.name
        if last["kind"] in ("error", "exception"):
            verdict = (last.get("data") or {}).get("p800_run_status")
            (errors if verdict == "failed" else unverified).append(name)
        elif last["kind"] == "storage_package":
            if not last["data"].get("ready"):
                verdict = last["data"].get("p800_run_status")
                if verdict == "unverified":
                    unverified.append(name)
                elif verdict == "failed":
                    errors.append(name)
                elif verdict == "passed":
                    unavailable.append(name)
                else:
                    held.append(name)
            elif staged_package_present(last):
                ready.append(name)
            else:
                unavailable.append(name)
        elif last["kind"] == "done":
            retained = (last.get("data") or {}).get("retained_iteration")
            report = next((event["data"] for event in reversed(events) if event["kind"] == "test"
                           and (not retained or event["data"].get("iteration") == retained)), None) or {}
            passed = not (last.get("data") or {}).get("held") and p800_package_ready(report)
            (ready if passed else held).append(name)
        elif name not in reviews:
            stage = next((e for e in reversed(events) if e["kind"] in ("activity", "phase")
                          and e.get("text") != "idle"), last)
            label = (stage.get("data") or {}).get("label") or stage.get("text") or stage["kind"]
            progress = f" · {last['text']}" if last["kind"] == "batch_stream" else ""
            active.append(f"{name} · {label[:100]}{progress}")
    status = "Finished" if (folder / "harness-review.md").is_file() else "Running"
    log = folder / "runner.log"
    if status == "Running" and log.is_file():
        lines = log.read_text(errors="replace").splitlines()
        if any(line.startswith("Traceback (most recent call last)") for line in lines):
            status = "Runner reported an error. See " + str(log)
    lines = [f"{status}. {len(ready)} ready for storage, {len(held)} held, {len(errors)} failed."]
    if unverified:
        lines.append("P800 execution unverified: " + ", ".join(unverified))
    if unavailable:
        lines.append("Staged package unavailable: " + ", ".join(unavailable))
    if status == "Running":
        lines.extend(active)
    manifest = folder / "originals.json"
    if manifest.is_file():
        lines.append(original_list(json.loads(manifest.read_text())))
    if errors:
        lines.append("Failed games: " + ", ".join(errors))
    if reviews:
        lines.append("Waiting for you: " + ", ".join(reviews))
    return "\n".join(lines)


def batch_command(arg, games, endpoint, folder=None, *, wait=False, model=None):
    words = arg.split()
    if not words:
        return USAGE, folder
    action = words[0].lower()
    if action in ("status", "feedback", "accept"):
        if folder is None:
            folder = max(source_dir(games).glob("batch-*"), default=None)
        if not folder:
            return "You have no previous game batch.", None
        if action == "status":
            return batch_status(folder), folder
        if len(words) < 2 or not words[1].isdigit():
            raise ValueError(USAGE)
        matches = list(folder.glob(f"{int(words[1]):02d}-*/review.json"))
        if len(matches) != 1:
            raise ValueError(f"Game {words[1]} is not waiting for feedback.")
        if (action == "feedback" and len(words) < 3) or (action == "accept" and len(words) != 2):
            raise ValueError(USAGE)
        note = arg.strip().split(None, 2)[2] if action == "feedback" else ""
        with tempfile.NamedTemporaryFile(mode="w", dir=matches[0].parent, delete=False) as reply:
            reply.write(note)
        os.replace(reply.name, matches[0].with_name("reply.txt"))
        return f"Sent your response for {matches[0].parent.name}.", folder

    from backend import p800_batch_parallelism
    parallel = p800_batch_parallelism(model, endpoint)
    originals = None
    if action == "new":
        text = arg.strip()[3:].strip()
        # Only trailing options are commands. Preserve the author's own formatting.
        while option := re.search(r"(?:^|\s)(--wait|--parallel\s+(\d+))$", text):
            if option[2]:
                parallel = int(option[2])
                if parallel < 1:
                    raise ValueError("Use a positive number after --parallel.")
            else:
                wait = True
            text = text[:option.start()].rstrip()
        originals = original_rows(text, games)
        words = []
    if "--wait" in words:
        wait = True
        words.remove("--wait")
    if "--parallel" in words:
        index = words.index("--parallel")
        if index + 1 >= len(words) or not words[index + 1].isdigit() or int(words[index + 1]) < 1:
            raise ValueError("Use --parallel followed by a positive number.")
        parallel = int(words[index + 1])
        del words[index:index + 2]
    catalog = {row["n"]: row for row in load_prompt_library()}
    rows = [row for row in catalog.values() if effective_prompt(row, p800_mode=True)]
    if originals:
        ids = [row["n"] for row in originals]
    elif words == ["all"]:
        ids = [row["n"] for row in rows]
    elif words == ["missing"]:
        ids = [row["n"] for row in rows if not any((games / row["name"]).glob("*.HTML"))]
        if not ids:
            return "Every listed game already has FPGA files.", folder
    elif words and all(word.isdigit() for word in words):
        ids = list(dict.fromkeys(map(int, words)))
        if set(ids) - catalog.keys():
            raise ValueError("Unknown game number. Use /games to see the list.")
        if unsupported := [catalog[n]["title"] for n in ids if not effective_prompt(catalog[n], p800_mode=True)]:
            raise ValueError(f"Browser-only games: {', '.join(unsupported)}")
    else:
        raise ValueError(USAGE)
    output = new_run(games, "batch")
    command = [sys.executable, str(ROOT / "eval/p800_catalog.py"), "--parallel", str(parallel),
               "--output", str(output), "--games-dir", str(games)]
    if originals:
        (output / "originals.json").write_text(json.dumps(originals, indent=2, ensure_ascii=False))
    if endpoint:
        command.extend(("--endpoint", endpoint))
    if model:
        command.extend(("--model", model))
    if not wait:
        command.append("--auto-finish")
    with (output / "runner.log").open("w") as log:
        subprocess.Popen(command + list(map(str, ids)), cwd=ROOT, stdin=subprocess.DEVNULL,
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return (f"Started {len(ids)} games in {'WAIT' if wait else 'AUTO'}, up to {min(parallel, len(ids))} at a time. "
            f"Check /batch status. Finished games go in {games}."
            + ("\n" + original_list(originals) if originals else "")
            + ("\nWhen ready, use /batch feedback N <changes> or /batch accept N." if wait else "")), output

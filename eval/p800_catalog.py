"""Run local /png800 catalog builds in parallel and accept player notes in wait mode.

For a playable build, read its review.json. Write a player observation to reply.txt
to request a change, or create an empty reply.txt to accept the build as reviewed.
"""
import argparse
import asyncio
import json
import shutil
import sys
import subprocess
import threading
import tempfile
from collections import Counter
from functools import wraps
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from agent import GameAgent
from assets import jmr_title_stem
from backend import BackendInfo, make_backend, running_mlx_cluster_models
import p800
from p800_library import new_run, work_readme
from prompt_library import effective_prompt, get_prompt, load_prompt_library


def select_games(numbers):
    catalog = {row["n"]: row for row in load_prompt_library()}
    if not numbers:
        return [row for row in catalog.values() if effective_prompt(row, p800_mode=True)]
    if missing := set(numbers) - catalog.keys():
        raise ValueError(f"Unknown catalog numbers: {sorted(missing)}")
    rows = [catalog[n] for n in dict.fromkeys(numbers)]
    if unsupported := [row["title"] for row in rows if not effective_prompt(row, p800_mode=True)]:
        raise ValueError(f"Browser-only games: {', '.join(unsupported)}")
    return rows


def write_report(folder):
    """Summarize observed events, including failures before the first preview."""
    lines = []
    totals = Counter()
    for log in sorted(folder.glob("*/events.jsonl")):
        case = log.parent
        events = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        if not events:
            continue
        last = next((e for e in reversed(events) if e["kind"] != "storage_package"), events[-1])
        tests = [e for e in events if e["kind"] == "test"]
        report = (tests[-1].get("data") or {}) if tests else {}
        notes = [e["text"] for e in events if e["kind"] == "player_feedback"]
        storage = next((e for e in reversed(events) if e["kind"] == "storage_package"), None)
        opened = any(case.glob("*.p800.html"))
        if storage is not None and storage.get("data", {}).get("ready"):
            status = "Ready for storage"
        elif storage is not None:
            status = "Held by harness"
        elif last["kind"] == "done":
            status = "Completed with warnings" if report.get("soft_warnings") else "Completed cleanly"
        elif last["kind"] in ("exception", "error"):
            status = "Stopped on error"
        elif (case / "review.json").exists():
            status = "Waiting for player"
        else:
            status = "In progress"
        totals[status] += 1
        if opened:
            totals["Opened in Chrome"] += 1
        counts = []
        for field, name in (("player-checks.json", "Plan replay"), ("independent-checks.json", "Player replay")):
            data = case / field
            if data.is_file():
                doc = json.loads(data.read_text())
                checks = doc["checks"] if isinstance(doc, dict) else doc
                counts.append(f"[{name} {sum(q.get('passed') is True for q in checks)}/{len(checks)}]({case.name}/{field})")
        if not counts:
            traces = sorted((case / "traces").glob("*.jsonl"))
            if traces:
                counts.append(f"[Trace]({case.name}/traces/{traces[-1].name})")
        detail = last["text"] if last["kind"] in ("error", "exception") else " ".join(report.get("soft_warnings", []))
        player_observation = case / "player-observation.json"
        if player_observation.is_file():
            observed = json.loads(player_observation.read_text())
            counts.append(f"[Native player]({case.name}/{player_observation.name})")
            if observed.get("errors"):
                detail += " Player observed: " + observed.get("status", observed["errors"][0])
        detail = detail.replace("|", r"\|").replace("\n", " ").strip()
        lines.append(f"| [{case.name}]({case.name}/events.jsonl) | {status} | {'Yes' if opened else '—'} | "
                     f"{', '.join(counts)} | {len(notes)} | {detail} |")
    summary = ["# P800 catalog review", "", f"{len(lines)} recorded cases. " +
               ". ".join(f"{k} {v}" for k,v in sorted(totals.items())) + ".",
               "", "Chrome records whether any revision opened. A completed run may still have player observations. "
               "The replay fractions count successful checks in the linked evidence for that revision.", "",
               "| Catalog case and log | Last state | Chrome | Evidence | Player notes | Last warning or error |",
               "|---|---|---|---|---:|---|", *lines]
    output = folder / "harness-review.md"
    output.write_text("\n".join(summary) + "\n")
    return output


def stage_storage_package(case, destination, report):
    """Expose only a finished board package with passing harness checks."""
    export = case / "for_storage"
    if not report.get("ok") or report.get("soft_warnings") or not any(export.glob("*.HTML")):
        return False
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        package = Path(scratch) / "package"
        shutil.copytree(export, package)
        if destination.exists():
            raise FileExistsError(f"Storage folder already exists: {destination}")
        package.rename(destination)
    return True


async def build(row, active, info, output, accept_passing, games_dir, auto_finish, storage_ready):
    async with active:
        row = get_prompt(row["n"])
        folder = output / f"{row['n']:02d}-{row['name']}"
        folder.mkdir(exist_ok=True, parents=True)
        stem = jmr_title_stem(row["name"])
        goal = effective_prompt(row, p800_mode=True)
        (folder / "request.txt").write_text(goal)
        agent = GameAgent(backend=make_backend(info), out_path=folder / (stem + ".html"))
        destination = games_dir / row["name"]
        if not storage_ready:
            agent._p800_public_folder = destination
            destination.mkdir(exist_ok=True, parents=True)
            work_readme(folder, destination)
        agent._p800_mode = True
        agent.set_step_mode(not auto_finish)
        with (folder / "events.jsonl").open("a", buffering=1) as events:
            def record(kind, text, data=None):
                events.write(json.dumps(dict(kind=kind, text=text, data=data), default=str) + "\n")
            try:
                async for event in agent.run_with_restarts(goal):
                    if event.kind not in ("token", "thinking", "heartbeat"):
                        record(event.kind, event.text, event.data)
                    if storage_ready and event.kind == "done":
                        staged = stage_storage_package(folder, destination, agent._last_test_report)
                        record("storage_package", str(destination) if staged else "Harness checks did not clear.",
                               {"ready": staged})
                    if event.kind != "await_user":
                        continue
                    report = agent._last_test_report
                    if auto_finish or not report.get("ok") or (accept_passing and not report["soft_warnings"]):
                        agent.signal_step_continue()
                        continue
                    review = folder / "review.json"
                    review.write_text(json.dumps(agent._last_test_report, indent=2))
                    reply = folder / "reply.txt"
                    active.release()
                    try:
                        while not reply.is_file():
                            await asyncio.sleep(1)
                        feedback = reply.read_text().strip()
                        reply.unlink()
                        review.unlink()
                    finally:
                        await active.acquire()
                    if feedback:
                        record("player_feedback", feedback)
                        agent.add_user_feedback(feedback)
                    else:
                        agent.signal_step_continue()
            except Exception as error:
                record("exception", repr(error))


async def run(args):
    with urlopen(args.endpoint.rstrip("/") + "/v1/models") as response:
        model = json.load(response)["data"][0]
    info = next(
        (cluster for cluster in running_mlx_cluster_models()
         if cluster.endpoint == args.endpoint.rstrip("/")),
        BackendInfo("vllm", model["id"], "local model server", args.endpoint, model.get("max_model_len")),
    )
    args.output.mkdir(exist_ok=True, parents=True)
    delivery = ("Ready-to-drag FPGA packages appear directly in the games folder. "
                if args.storage_ready else "Open the games folder for the Chrome files and FPGA packages. ")
    (args.output / "README.md").write_text(
        f"# Game batch\n\n{delivery}"
        "Each numbered folder here holds the request and log for one game. "
        "The finished batch summary is harness-review.md.\n")
    print(f"P800 catalog results: {args.output.resolve()}", flush=True)
    if args.storage_ready:
        args.games_dir.mkdir(exist_ok=True, parents=True)
    active = asyncio.Semaphore(args.parallel)
    # Diffusion shares one local pipeline. Only asset generation is serialized.
    lock = threading.Lock()
    generate = p800.generate_assets

    @wraps(generate)
    def generate_on_device(*args, **kwargs):
        with lock:
            return generate(*args, **kwargs)

    p800.generate_assets = generate_on_device
    try:
        await asyncio.gather(*(build(row, active, info, args.output, args.accept_passing, args.games_dir, args.auto_finish, args.storage_ready)
                               for row in select_games(args.games)))
    finally:
        p800.generate_assets = generate


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Working files and run report (default: build-history)")
    parser.add_argument("--games-dir", type=Path, default=ROOT / "games", help="One public board folder per title")
    parser.add_argument("--auto-finish", action="store_true", help="Run with WAIT off, including automatic gameplay repair.")
    parser.add_argument("--storage-ready", action="store_true",
                        help="Place only passing board packages directly in --games-dir, one folder per title.")
    parser.add_argument("--parallel", type=int)
    parser.add_argument("--report", action="store_true", help="Summarize an existing run without starting the local model.")
    parser.add_argument("--batch-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--accept-passing", action="store_true",
                        help="Finish clean builds automatically and pause for playable warnings.")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8014")
    parser.add_argument("games", nargs="*", type=int)
    args = parser.parse_args()
    if args.report and not args.output:
        parser.error("--report requires a run directory in --output")
    if args.report:
        if not args.output.is_dir():
            parser.error("Choose an existing catalog run for --report.")
        print(write_report(args.output))
        sys.exit(0)
    if args.parallel is None or args.parallel < 1:
        parser.error("--parallel must be positive")
    if args.output is None:
        args.output = new_run(args.games_dir, "catalog")
    if args.batch_worker:
        asyncio.run(run(args))
    else:
        if args.output.exists() and any(p.name not in {"runner.log", "README.md"} for p in args.output.iterdir()):
            args.output = Path(tempfile.mkdtemp(prefix="run-", dir=args.output))
        try:
            requested = [row["n"] for row in select_games(args.games)]
        except ValueError as error:
            parser.error(str(error))
        for start in range(0, len(requested), args.parallel):
            command = [sys.executable, str(Path(__file__).resolve()), "--batch-worker",
                       "--output", str(args.output.resolve()), "--endpoint", args.endpoint,
                       "--parallel", str(args.parallel), "--games-dir", str(args.games_dir.resolve())]
            if args.storage_ready:
                command.append("--storage-ready")
            if args.auto_finish:
                command.append("--auto-finish")
            if args.accept_passing:
                command.append("--accept-passing")
            subprocess.run(command + [str(n) for n in requested[start:start+args.parallel]], check=True)
        print(write_report(args.output), flush=True)

"""Run local /png800 catalog builds in parallel and accept player notes in wait mode.

For a playable build, read its review.json. Write a player observation to reply.txt
to request a change, or create an empty reply.txt to accept the build as reviewed.
"""
import argparse
import hashlib
import os
import time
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
sys.path.insert(0, str(ROOT / "harness"))

from dotenv import load_dotenv
from agent import GameAgent
from assets import jmr_title_stem
from backend import BackendInfo, make_backend, mlx_server_api_model_id, p800_batch_parallelism
import p800
from p800_library import p800_package_ready, p800_run_status, new_run, read_case_events, staged_package_present, work_readme
from prompt_library import effective_prompt, load_prompt_library


def select_games(numbers, output=None):
    manifest = output / "originals.json" if output else None
    if manifest and manifest.is_file():
        import re
        rows = json.loads(manifest.read_text())
        if not rows or any(not re.fullmatch("[a-z0-9]{1,8}", row["name"]) for row in rows):
            raise ValueError("Invalid original game folder name.")
    else:
        rows = load_prompt_library()
    catalog = {row["n"]: row for row in rows}
    if not numbers:
        return [row for row in catalog.values() if effective_prompt(row, p800_mode=True)]
    if missing := set(numbers) - catalog.keys():
        raise ValueError(f"Unknown catalog numbers: {sorted(missing)}")
    rows = [catalog[n] for n in dict.fromkeys(numbers)]
    if unsupported := [row["title"] for row in rows if not effective_prompt(row, p800_mode=True)]:
        raise ValueError(f"Browser-only games: {', '.join(unsupported)}")
    return rows


def write_report(folder, requested=(), *, progress=False):
    """Summarize observed events, including failures before the first preview."""
    lines = []
    totals = Counter()
    recorded = set()
    for log in sorted(folder.glob("*/events.jsonl")):
        case = log.parent
        events = read_case_events(log)
        if not events:
            continue
        recorded.add(case.name)
        last = events[-1]
        tests = [e for e in events if e["kind"] == "test"]
        report = (tests[-1].get("data") or {}) if tests else {}
        notes = [e["text"] for e in events if e["kind"] == "player_feedback"]
        chrome_verified = any(
            review.get("browser_ready") or review.get("preview") == "ready" or review.get("chrome_draft_startup") == "opened"
            for event in tests
            if (review := (event.get("data") or {}).get("p800_review"))
        )
        if last["kind"] == "storage_package" and last.get("data", {}).get("ready"):
            status = "Ready for storage" if staged_package_present(last) else "Staged package unavailable"
        elif last["kind"] == "storage_package":
            status = {"unverified": "P800 execution unverified", "failed": "P800 execution failed",
                      "passed": "Package unavailable"}.get(last.get("data", {}).get("p800_run_status"), "Held by harness")
        elif last["kind"] == "done":
            if (last.get("data") or {}).get("retained_iteration"):
                status = "Completed with warnings"
            elif (last.get("data") or {}).get("held") or report.get("p800_review", {}).get("board_diagnostic"):
                status = "Held by harness"
            else:
                status = "Completed with warnings" if report.get("soft_warnings") else "Completed cleanly"
        elif last["kind"] in ("exception", "error"):
            status = "Stopped on error"
        elif (case / "review.json").exists():
            status = "Waiting for player"
        else:
            status = "In progress"
        totals[status] += 1
        if chrome_verified:
            totals["Chrome startup verified"] += 1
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
        retained = (last.get("data") or {}).get("retained_iteration")
        selected = next((e["data"] for e in reversed(tests)
                         if retained and (e.get("data") or {}).get("iteration") == retained), report)
        review = selected.get("p800_review", {})
        if startup := review.get("chrome_draft_startup"):
            counts.insert(0, f"Chrome draft {startup}")
        if "inputs_replayed" in review:
            counts.insert(0, f"Chrome controls {review['inputs_passed']}/{review['inputs_replayed']}")
        detail = last["text"] if last["kind"] in ("error", "exception") else " ".join(report.get("soft_warnings", []))
        if retained:
            status_note = f"Kept verified build {retained}. Latest attempt {p800_run_status(report)}."
            detail = " ".join([status_note, *report.get("errors", []), detail])
        if board_diagnostic := report.get("p800_review", {}).get("board_diagnostic"):
            detail = " ".join(part for part in (board_diagnostic, detail) if part)
        player_observation = case / "player-observation.json"
        if player_observation.is_file():
            observed = json.loads(player_observation.read_text())
            counts.append(f"[Native player]({case.name}/{player_observation.name})")
            if observed.get("errors"):
                detail += " Player observed: " + observed.get("status", observed["errors"][0])
        detail = detail.replace("|", r"\|").replace("\n", " ").strip()
        lines.append(f"| [{case.name}]({case.name}/events.jsonl) | {status} | {'Yes' if chrome_verified else '—'} | "
                     f"{', '.join(counts)} | {len(notes)} | {detail} |")
    for row in requested:
        name = f"{row['n']:02d}-{row['name']}"
        if name not in recorded:
            totals["Not started"] += 1
            lines.append(f"| {name} | Not started | — | | 0 | |")
    summary = ["# P800 catalog review", "", f"{len(recorded)} recorded cases. " +
               ". ".join(f"{k} {v}" for k,v in sorted(totals.items())) + ".",
               "", "Chrome records whether any revision passed startup in the browser. A completed run may still have player observations. "
               "The replay fractions count successful checks in the linked evidence for that revision.", "",
               "| Catalog case and log | Last state | Chrome | Evidence | Player notes | Last warning or error |",
               "|---|---|---|---|---:|---|", *lines]
    output = folder / ("harness-progress.md" if progress else "harness-review.md")
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as pending:
        pending.write("\n".join(summary) + "\n")
    Path(pending.name).replace(output)
    return output


def stage_storage_package(case, destination, report):
    """Expose only a finished board package with passing harness checks."""
    export = case / "for_storage"
    if not p800_package_ready(report) or not any(export.glob("*.HTML")):
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        package = Path(scratch) / "package"
        shutil.copytree(export, package)
        if destination.exists():
            raise FileExistsError(f"Storage folder already exists: {destination}")
        package.rename(destination)
    return True


def held_revision(roots, folder_name, goal, stem):
    """Resume the strongest checked revision, including a failed build for repair."""
    if isinstance(roots, (str, Path)):
        roots = (Path(roots),)
    batches = (batch for root in roots for batch in (root, *sorted(root.glob("batch-*"), reverse=True)))
    candidates = []
    for batch in batches:
        case = batch / folder_name
        log = case / "events.jsonl"
        request = case / "request.txt"
        if not (log.is_file() and request.is_file()):
            continue
        if request.read_text() != goal:
            continue
        events = read_case_events(log)
        if not events or events[-1]["kind"] not in {"done", "error", "exception", "storage_package"}:
            continue
        delivery = events[-1].get("data") or {}
        plans = []
        snapshots = 0
        for event in events:
            kind = event["kind"]
            if kind == "plan":
                plans.append(event["text"])
            elif kind == "code":
                snapshots += 1
            elif kind == "test" and snapshots and plans:
                report = event.get("data") or {}
                review = report.get("p800_review", {})
                board_score = {"passed": 2, "inconclusive": 1}.get(review.get("board"), 0)
                playable = not report.get("errors") and (review.get("board_diagnostic") or (report.get("ok") and board_score))
                paths = list(case.glob(f"snapshots/*/iter_{snapshots:02d}.html"))
                asset_source = case / (stem + ".html")
                if (delivery.get("retained_iteration") and delivery["retained_iteration"] == report.get("iteration")
                        and p800_package_ready(report)):
                    saved = case / Path(delivery["retained_source"]).parent.name / asset_source.name
                    if saved.is_file():
                        paths = [saved]
                        asset_source = saved
                if len(paths) != 1:
                    continue
                if playable and review.get("browser_ready"):
                    frames = [Path(frame["path"]) for frame in review.get("frames", [])[-2:]]
                    try:
                        blank = len(frames) == 2 and all(frame.is_file() and p800.blank_playfield(frame.read_bytes())
                                                         for frame in frames)
                    except OSError:
                        blank = False
                    visual_note = any(str(note).startswith("Visual check:") for note in report.get("soft_warnings", []))
                    rank = (2, p800_run_status(report) == "passed", board_score, not blank, not visual_note,
                            review.get("inputs_passed", 0), snapshots)
                elif review.get("failure") in {"board", "browser", "gameplay"}:
                    # A failed reply produced no revision. Only measured game failures can seed repair.
                    opened = bool(review.get("browser_ready") or review.get("chrome_draft_startup") == "opened")
                    rank = (1, opened, board_score, review.get("inputs_passed", 0), snapshots)
                else:
                    continue
                candidates.append((rank, paths[0], asset_source, plans[-1]))
    if candidates:
        return max(candidates, key=lambda row: row[0])[1:]
    return None


async def build(row, active, info, output, accept_passing, games_dir, auto_finish, storage_ready,
                max_iters=None, resume_from=(), board_capabilities=None, *, prepared=None, seed_feedback="",
                seed_feedback_image=None, player_review=None, review_all=False, seed_iteration=1,
                suite_review=None):
    async with active:
        folder = output / f"{row['n']:02d}-{row['name']}"
        folder.mkdir(exist_ok=True, parents=True)
        stem = jmr_title_stem(row["name"])
        goal = effective_prompt(row, p800_mode=True)
        (folder / "request.txt").write_text(goal)
        resume = prepared or held_revision(resume_from, folder.name, goal, stem)
        coder = make_backend(info)
        agent = GameAgent(backend=coder, out_path=folder / (stem + ".html"),
                          max_iters=max_iters, seed_file=resume[0] if resume else None)
        if resume:
            _, agent._p800_seed_assets, agent._p800_resume_plan = resume
        destination = games_dir / row["name"]
        if not storage_ready:
            agent._p800_public_folder = destination
            destination.mkdir(exist_ok=True, parents=True)
            work_readme(folder, destination)
        if player_review:
            if not (resume and resume[0] and resume[2] and auto_finish and max_iters):
                raise ValueError("Player review needs a saved game, controls, Auto and a finite round count.")
            agent._p800_review_title = row["title"]
        agent._p800_seed_iteration = seed_iteration
        agent._p800_batch = True
        agent._p800_mode = True
        agent._p800_board_capabilities = board_capabilities
        agent.set_step_mode(not auto_finish)
        with (folder / "events.jsonl").open("a", buffering=1) as events:
            def record(kind, text, data=None):
                events.write(json.dumps(dict(kind=kind, text=text, data=data, time=time.time()), default=str) + "\n")

            def audit(stage, body):
                if stage not in ("p800_build", "p800_plan"):
                    return
                content = body["messages"][-1]["content"]
                if isinstance(content, list):
                    content = "".join(part.get("text", "") for part in content)
                if goal not in content or row["prompt"] not in content:
                    raise ValueError("Outgoing request is missing the exact catalog brief.")
                record("brief_verified", stage, {
                    "model": info.model, "endpoint": info.endpoint,
                    "thinking": body.get("chat_template_kwargs", {}).get("enable_thinking"),
                    "sha256": hashlib.sha256(row["prompt"].encode()).hexdigest(),
                    "request_sha256": hashlib.sha256(goal.encode()).hexdigest(),
                })
            if not player_review and coder is not None:
                coder.request_audit = audit
            # Keep queue time separate from generation time. Only record
            # transitions and periodic totals, never reasoning or token text.
            stream_state = None
            started = updated = 0
            chars = 0
            def queue(stage):
                nonlocal stream_state
                stream_state = None
                record("batch_queue", stage)
            agent._p800_queue = queue
            def activity(state, chunk):
                nonlocal stream_state, started, updated, chars
                now = time.monotonic()
                if state != stream_state:
                    stream_state = state
                    chars = 0
                    started, updated = now, 0
                chars += len(chunk)
                if now - updated >= 30 or updated == 0:
                    record("batch_stream", state, {"chars": chars, "seconds": round(now - started)})
                    updated = now
            agent.set_token_callback(lambda text: activity("Writing", text), lambda text: activity("Thinking", text))
            accepted_report = None
            try:
                if resume and resume[0]:
                    record("info", "Rechecking the saved revision.", {"seed": str(resume[0])})
                elif resume:
                    record("info", "Reusing the model’s saved controls and art request.")
                async for event in agent.run_with_restarts(goal):
                    if event.kind in ("phase", "activity"):
                        stream_state = None
                    if event.kind not in ("token", "thinking", "heartbeat"):
                        record(event.kind, event.text, event.data)
                    if event.kind == "test" and p800_package_ready(event.data):
                        accepted_report = event.data
                    if suite_review and event.kind == "test":
                        note = suite_review(folder, event.data)
                        if note and event.data["iteration"] < max_iters:
                            record("player_feedback", note, {"iteration": event.data["iteration"]})
                            agent.add_user_feedback(note)
                    if player_review and event.kind == "test" and event.data["iteration"] < max_iters:
                        try:
                            note = await player_review(agent, row, event.data, folder, record)
                        except Exception as exc:
                            record("review_unavailable", str(exc))
                            note = ""
                        if note:
                            record("player_feedback", note, {"iteration": event.data["iteration"]})
                            agent.add_user_feedback(note)
                    if (seed_feedback and resume and resume[0] and event.kind == "test"
                            and event.data.get("iteration") == seed_iteration):
                        record("player_feedback", seed_feedback, {"seed": str(resume[0])})
                        agent.add_user_feedback(seed_feedback)
                        if seed_feedback_image:
                            agent._next_image_bytes = seed_feedback_image
                    if storage_ready and event.kind == "done":
                        package = folder
                        verdict = agent._last_test_report
                        delivery = {}
                        if retained := (event.data or {}).get("retained_iteration"):
                            if not accepted_report or retained != accepted_report["iteration"]:
                                raise ValueError("Missing verification for the retained package.")
                            package = Path(event.data["retained_source"]).parent
                            verdict = accepted_report
                            delivery = event.data
                        staged = stage_storage_package(package, destination, verdict)
                        record("storage_package", str(destination) if staged else "Harness checks did not clear.",
                               {"ready": staged, "p800_run_status": p800_run_status(verdict), **delivery})
                    if event.kind != "await_user":
                        continue
                    report = agent._last_test_report
                    review = report.get("p800_review", {})
                    accepted = p800_package_ready(report)
                    if (seed_feedback and resume and resume[0] and report.get("iteration") == seed_iteration):
                        # A player already reviewed this exact seed. Rechecking
                        # its execution is not another correction round.
                        agent.signal_step_continue()
                        continue
                    if auto_finish or (not review_all and (not review.get("browser_ready") or (accept_passing and accepted))):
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
                        if max_iters is not None and report["iteration"] >= max_iters:
                            if accepted_report or p800_run_status(report) == "passed":
                                with (folder / "p800-improvement-notes.md").open("a") as notes:
                                    notes.write(f"\n- Player feedback: {feedback}\n")
                                agent.signal_step_continue()
                                continue
                            message = "Held after player feedback on the final requested build."
                            record("done", message, {"held": True})
                            if storage_ready:
                                record("storage_package", message, {"ready": False})
                            return
                        agent.add_user_feedback(feedback)
                    else:
                        agent.signal_step_continue()
            except Exception as error:
                record("exception", repr(error))


def live_backend(endpoint, model=None):
    """Use the served identifier for the selected model on the running endpoint."""
    with urlopen(endpoint.rstrip("/") + "/v1/models") as response:
        models = {item["id"]: item for item in json.load(response)["data"]}
    # Distributed MLX may advertise a checkpoint path but accept default_model.
    # Keep the configured alias so chat and batch use identical decoding settings.
    from backend import endpoint_is_omlx, mlx_cluster_endpoint
    for prefix in ("MLX_ERGO_CLUSTER", "MLX_CLUSTER"):
        alias = os.getenv(f"{prefix}_MODEL")
        expected = os.getenv(f"{prefix}_CHECKPOINT")
        if (alias and expected in models and model in (None, alias, expected)
                and mlx_cluster_endpoint(alias) == endpoint.rstrip("/")):
            return BackendInfo("mlx", alias, "running MLX cluster", endpoint, models[expected].get("max_model_len"))
    selected = mlx_server_api_model_id(model, endpoint) if model else next(iter(models), None)
    if selected not in models:
        raise ValueError(f"The selected server did not advertise {selected or 'a model'}.")
    provider = "mlx" if endpoint_is_omlx(endpoint) else "vllm"
    return BackendInfo(provider, selected, "running local model server", endpoint, models[selected].get("max_model_len"))


async def run(args):
    from backend import managed_ada_batch, prepare_ada_model
    if managed_ada_batch(args.model, args.endpoint):
        await asyncio.to_thread(prepare_ada_model)
    info = live_backend(args.endpoint, args.model)
    args.output.mkdir(exist_ok=True, parents=True)
    delivery = ("Ready-to-drag FPGA packages appear directly in the games folder. "
                if args.storage_ready else "Open the games folder for the Chrome files and FPGA packages. ")
    (args.output / "README.md").write_text(
        f"# Game batch\n\n{delivery}"
        "Each numbered folder here holds the request and log for one game. "
        "Review the test events for startup, controls and artwork separately.\n")
    print(f"P800 catalog results: {args.output.resolve()}", flush=True)
    if args.storage_ready:
        args.games_dir.mkdir(exist_ok=True, parents=True)
    await run_group(info, select_games(args.games, args.output), args)


async def run_group(info, rows, args, suite_review=None):
    from backend import batch_mode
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
        with batch_mode(info.model, info.endpoint):
            await asyncio.gather(*(build(row, active, info, args.output, args.accept_passing, args.games_dir,
                                    args.auto_finish, args.storage_ready, args.max_iters,
                                    args.resume_from, args.board_capabilities, review_all=args.review_all,
                                    suite_review=suite_review)
                               for row in rows))
    finally:
        p800.generate_assets = generate


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Working files and run report (default: games/p800/source)")
    parser.add_argument("--games-dir", type=Path, default=ROOT / "games/p800", help="One public board folder per title")
    parser.add_argument("--auto-finish", action="store_true", help="Run with WAIT off, including automatic gameplay repair.")
    parser.add_argument("--storage-ready", action="store_true",
                        help="Place only passing board packages directly in --games-dir, one folder per title.")
    parser.add_argument("--parallel", type=int)
    parser.add_argument("--max-iters", type=int, help="Build attempts per game for a controlled comparison.")
    parser.add_argument("--resume-from", type=Path, action="append", default=[],
                        help="Recheck the best saved revision from prior batches and repair it if needed.")
    parser.add_argument("--board-manifest", type=Path,
                        help="Check the linked game against this installed KU5P release's capabilities.json.")
    parser.add_argument("--report", action="store_true", help="Summarize an existing run without starting the local model.")
    parser.add_argument("--batch-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--review-all", action="store_true",
                        help="Wait for player feedback after every build, including startup failures.")
    parser.add_argument("--accept-passing", action="store_true",
                        help="Finish clean builds automatically and pause for playable warnings.")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8014")
    parser.add_argument("--model", help="Use this model's advertised ID or configured two-Mac name.")
    parser.add_argument("games", nargs="*", type=int)
    args = parser.parse_args()
    if args.report and not args.output:
        parser.error("--report requires a run directory in --output")
    if args.report:
        if not args.output.is_dir():
            parser.error("Choose an existing catalog run for --report.")
        print(write_report(args.output, select_games(args.games, args.output) if args.games or (args.output / "originals.json").exists() else (),
                           progress=not (args.output / "harness-review.md").is_file()))
        sys.exit(0)
    if args.parallel is None:
        args.parallel = p800_batch_parallelism(args.model, args.endpoint)
    if args.parallel < 1:
        parser.error("--parallel must be positive")
    if args.max_iters is not None and args.max_iters < 1:
        parser.error("--max-iters must be positive")
    if any(not prior.is_dir() for prior in args.resume_from):
        parser.error("--resume-from must be an existing batch directory.")
    args.board_capabilities = None
    if args.board_manifest:
        try:
            args.board_capabilities = json.loads(args.board_manifest.read_text())
            names = args.board_capabilities["limits"]["names"]
            if type(names) is not int or names < 1:
                raise ValueError("Native name capacity must be a positive integer.")
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(f"Invalid KU5P board manifest: {error}")
    if args.output is None:
        args.output = new_run(args.games_dir, "catalog")
    if args.batch_worker:
        asyncio.run(run(args))
    else:
        if args.output.exists() and any(p.name not in {"runner.log", "README.md", "originals.json"} for p in args.output.iterdir()):
            args.output = Path(tempfile.mkdtemp(prefix="run-", dir=args.output))
        try:
            rows = select_games(args.games, args.output)
            requested = [row["n"] for row in rows]
        except ValueError as error:
            parser.error(str(error))
        command = [sys.executable, str(Path(__file__).resolve()), "--batch-worker",
                   "--output", str(args.output.resolve()), "--endpoint", args.endpoint,
                   "--parallel", str(args.parallel), "--games-dir", str(args.games_dir.resolve())]
        if args.storage_ready:
            command.append("--storage-ready")
        if args.model:
            command.extend(("--model", args.model))
        if args.auto_finish:
            command.append("--auto-finish")
        if args.review_all:
            command.append("--review-all")
        if args.accept_passing:
            command.append("--accept-passing")
        if args.max_iters is not None:
            command.extend(("--max-iters", str(args.max_iters)))
        for prior in args.resume_from:
            command.extend(("--resume-from", str(prior.resolve())))
        if args.board_manifest:
            command.extend(("--board-manifest", str(args.board_manifest.resolve())))
        try:
            from backend import batch_mode
            with batch_mode(args.model, args.endpoint):
                for start in range(0, len(requested), args.parallel):
                    subprocess.run(command + [str(n) for n in requested[start:start+args.parallel]], check=True)
        finally:
            args.output.mkdir(parents=True, exist_ok=True)
            print(write_report(args.output, rows), flush=True)

"""Run a selection from the Game room picker with the native Agent_learning checks."""
import asyncio
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")
import backend
import game_portal
from prompt_library import effective_prompt
from eval.p800_project import render

BATCH_SIZE = 6
ATTEMPTS = 4


def prepare(root, provider, model, mode, selected):
    if not selected or mode not in ("regular", "p800"):
        raise ValueError("Choose a format and at least one game.")
    rows = []
    names = set()
    for row in selected:
        # A full catalog can contain titles that require a desktop browser.
        if mode == "p800" and row.get("browser_only") and not row.get("p800_enabled"):
            continue
        name = row["name"]
        if not re.fullmatch(r"[a-z0-9_-]+", name) or name in names or name == "source":
            raise ValueError(f"Invalid or duplicate game folder {name!r}")
        names.add(name)
        goal = effective_prompt(row, p800_mode=mode == "p800")
        if not goal or row["prompt"] not in goal:
            raise ValueError(f"{row['title']} has no complete brief for this mode.")
        rows.append(dict(row, batch=len(rows) // BATCH_SIZE + 1, mode=mode, needs=None,
                         sha256=hashlib.sha256(row["prompt"].encode()).hexdigest()))
    if not rows:
        raise ValueError("No compatible games selected. Choose Regular HTML for browser-only games.")
    now = datetime.now()
    project = root / now.strftime("suite-%Y%m%d-%H%M%S-%f")
    project.mkdir(parents=True)
    label = "800png" if mode == "p800" else "Regular HTML"
    title = f"{Path(model).name} · {label} · {now:%b %d %H:%M}"
    meta = dict(model=model, provider=provider, mode=mode, title=title, created=now.isoformat(),
                batch_size=BATCH_SIZE, corrections=ATTEMPTS - 1)
    (project / "suite.json").write_text(json.dumps(meta, indent=2))
    (project / "catalog.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    (project / "README.md").write_text(f"# {title}\n\nOpen [the room](index.html) for results. The catalog freezes the chosen briefs. Each game gets one build and up to three corrections. Reviews are automated.\n")
    work = project / "source"
    work.mkdir()
    (work / "README.md").write_text("# Test files\n\nEach numbered folder holds one brief, run log and source. Use the room to play or edit a game.\n")
    for row in rows:
        case = work / f"{row['n']:02d}-{row['name']}"
        case.mkdir()
        (case / "request.txt").write_text(effective_prompt(row, p800_mode=mode == "p800"))
    status(project, "Preparing model")
    return project


def status(project, text):
    game_portal._replace(project / "status.txt", text)
    render(project)


def launch(provider, model, mode, selected):
    project = prepare(game_portal.GAMES, provider, model, mode, selected)
    game_portal.refresh()
    command = [sys.executable, "-B", "-u", "-m", "eval.game_suite", str(project)]
    if sys.platform == "darwin":
        command[:0] = ["/usr/bin/caffeinate", "-i"]
    with (project / "runner.log").open("w") as log:
        subprocess.Popen(command, cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=log, stderr=subprocess.STDOUT)
    webbrowser.open((project / "index.html").as_uri())
    return project / "index.html"


async def resolve(provider, model):
    if provider == "mlx":
        if backend.mlx_cluster_endpoint(model):
            if not await backend.wait_for_mlx_cluster_server(model, allow_switch=True):
                raise ValueError("The selected model is still waiting for the current session.")
            return backend._mlx_backend_info_for_model(model, source="Game room")
        # The normal /models picker serves local checkpoints through oMLX.
        # In-process inference would silently serialize all six games.
        endpoint = await asyncio.to_thread(backend.ensure_omlx_server, model=model)
        return backend.BackendInfo("mlx", backend.omlx_api_model_id(model), "Game room",
                                   endpoint, backend._read_mlx_context_length(model))
    if provider == "vllm":
        info = next((i for i in backend.list_vllm_inventory() if i.model == model), None)
        if info is None:
            raise ValueError("The selected server is unavailable.")
        if backend.managed_ada_batch(model, info.endpoint):
            await asyncio.to_thread(backend.prepare_ada_model)
        return info
    endpoint = {"ollama": lambda: backend.ollama_endpoint_url(1), "openai": backend.openai_endpoint_url,
                "anthropic": backend.anthropic_endpoint_url}[provider]()
    return backend.BackendInfo(provider, model, "Game room", endpoint)


def observe(case, report):
    """Only verified playback evidence can generate a player correction."""
    review = report["p800_review"]
    findings = review.get("player_observations", []) + review.get("control_findings", [])
    summary = (f"Startup {report['p800_run_status']}. Checks passed {review['passed']}, "
               f"unconfirmed {review['unconfirmed']}, unavailable {review['unusable']}.")
    with (case / "playtest.md").open("a") as notes:
        notes.write(f"## Build {report['iteration']} · Automated review\n\n" + summary + "\n")
        for finding in findings:
            notes.write(finding + "\n")
        notes.write("\n")
    if report["p800_run_status"] == "passed":
        for finding in findings:
            if not re.search(r"[<>{}`]|=>|\b(?:function|window|state)\.", finding):
                return finding + " Please check this during play and keep the working controls."
    return ""


async def regular(row, info, work, slots):
    from agent import GameAgent
    from tools import LiveBrowser
    case = work / f"{row['n']:02d}-{row['name']}"
    goal = effective_prompt(row)
    if (case / "request.txt").read_text() != goal or row["prompt"] not in goal:
        raise ValueError("The saved brief changed.")
    (case / "README.md").write_text("# Browser build\n\nThe best HTML and its media stay together. Open the suite page to play or edit.\n")
    with (case / "events.jsonl").open("a", buffering=1) as log:
        def record(kind, text, data=None):
            log.write(json.dumps(dict(kind=kind, text=text, data=data or {}, time=time.time()), default=str) + "\n")
        record("batch_queue", "Waiting for model")
        async with slots:
            browser = LiveBrowser(run_seconds=3.0, headless=True, require_probe_evidence=True)
            try:
                record("phase", "Starting Chrome")
                await browser.start()
                coder = backend.make_backend(info)
                agent = GameAgent(backend=coder, out_path=case / (row["name"] + ".html"),
                                  browser=browser, max_iters=ATTEMPTS, restart_n=1)
                agent.set_step_mode(False)
                record("brief_verified", "Starting game", dict(sha256=hashlib.sha256(row["prompt"].encode()).hexdigest(),
                       request_sha256=hashlib.sha256(goal.encode()).hexdigest(), model=info.model))
                iteration = 0
                async for event in agent.run_with_restarts(goal):
                    data = event.data or {}
                    if event.kind == "test":
                        iteration += 1
                        probes = data.get("probes") or []
                        hits = sum(bool(p.get("ok")) for p in probes)
                        result = "passed" if data.get("ok") else "needs work"
                        with (case / "playtest.md").open("a") as notes:
                            notes.write(f"## Build {iteration} · Automated review\n\nChrome {result}. Checks passed {hits} of {len(probes)}.\n\n")
                        data = {key: data.get(key) for key in ("ok", "screenshot", "errors", "soft_warnings")}
                        data["iteration"] = iteration
                    if event.kind == "await_user":
                        agent.signal_step_continue()
                    elif event.kind == "question":
                        agent.add_user_answer("Use the original brief and continue with the automated checks.")
                    elif event.kind in ("phase", "test", "activity", "error", "player_feedback", "info"):
                        record(event.kind, event.text, data)
                record("done", "Finished")
            except Exception as exc:
                record("exception", str(exc))
            finally:
                await browser.close()


async def run(project):
    from eval import p800_catalog
    meta = json.loads((project / "suite.json").read_text())
    rows = json.loads((project / "catalog.json").read_text())
    work = project / "source"
    info = await resolve(meta["provider"], meta["model"])
    parallel = min(BATCH_SIZE, backend.p800_batch_parallelism(info.model, info.endpoint))
    args = SimpleNamespace(output=work, games_dir=project, parallel=parallel, max_iters=ATTEMPTS,
                           board_capabilities=None, accept_passing=False, auto_finish=True,
                           storage_ready=False, resume_from=(), review_all=False)
    for n in range(1, rows[-1]["batch"] + 1):
        group = [row for row in rows if row["batch"] == n]
        status(project, f"Batch {n} of {rows[-1]['batch']}")
        if meta["mode"] == "p800":
            await p800_catalog.run_group(info, group, args, suite_review=observe)
        else:
            slots = asyncio.Semaphore(parallel)
            await asyncio.gather(*(regular(row, info, work, slots) for row in group))
    status(project, "Finished")


async def main(project):
    with backend.batch_mode(json.loads((project / "suite.json").read_text())["model"]):
        await watch(project)


async def watch(project):
    job = asyncio.create_task(run(project))
    try:
        while not job.done():
            await asyncio.wait({job}, timeout=8)
            render(project)
        await job
    except Exception as exc:
        status(project, "Stopped · " + str(exc)[:240])
        raise


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))

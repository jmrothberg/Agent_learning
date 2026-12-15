"""Review supplied P800 revisions in bounded waves, using the selected local endpoint."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from eval import p800_catalog as catalog
from assets import jmr_title_stem
from prompt_library import effective_prompt


async def review(agent, row, report, folder, record):
    """Review play-N.json. For a direct replay, save play-N.png before play-N.txt."""
    turn = report["iteration"]
    seen = report["p800_review"]
    sequence = seen.get("play_sequence") or seen.get("frames", [])
    frames = [f for f in sequence if Path(f["path"]).is_file()]
    if not frames:
        record("review_unavailable", "No Chrome frames. Use the actual validation diagnostic.")
        return ""
    # Keep the local writer on Auto. The external reviewer sees the play frames,
    # never the code. Empty observations are valid when play shows no issue.
    request = folder / f"play-{turn}.json"
    reply = request.with_suffix(".txt")
    record("review_start", "Reviewing play frames", {"iteration": turn})
    payload = {"title": row["title"], "iteration": turn, "frames": frames,
               "observations": seen.get("player_observations", [])}
    temp = request.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2))
    temp.replace(request)
    # Keep Auto running if the separate reviewer disconnects. This is a
    # reviewer deadline only and never interrupts a model or a validation.
    try:
        async with asyncio.timeout(300):
            while not reply.is_file():
                if agent._ensure_stop_event().is_set():
                    raise asyncio.CancelledError
                await asyncio.sleep(1)
    except TimeoutError:
        request.rename(request.with_suffix(".expired"))
        record("review_unavailable", "No player observation received.", {"iteration": turn})
        return ""
    text = reply.read_text().strip()
    if re.search(r"[<>{}`]|=>", text):
        raise ValueError("Use plain player language.")
    evidence = {"iteration": turn, "frames": frames}
    capture = reply.with_suffix(".png")
    if text and capture.is_file() and not capture.is_symlink():
        from PIL import Image
        try:
            with Image.open(capture) as image:
                if image.format == "PNG" and image.size == (800, 600):
                    image.verify()
                    agent._next_image_bytes = capture.read_bytes()
                    evidence["player_capture"] = str(capture)
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            record("review_image_unavailable", "Unreadable player capture. Keeping the player note.")
    record("player_observation", text, evidence)
    return text


async def run(args):
    rows = catalog.select_games(args.games)
    if not 1 <= len(rows) <= 6:
        raise ValueError("Supply one group of at most six.")
    info = catalog.live_backend(args.endpoint, args.model)
    roots = sorted(args.saved.glob("round-*"), reverse=True)
    capabilities = json.loads(args.capabilities.read_text())
    active = asyncio.Semaphore(6)
    # Check the entire wave before starting any writer.
    seeds = {}
    for row in rows:
        name = f"{row['n']:02}-{row['name']}"
        if (args.output / name).exists():
            raise FileExistsError(f"Already started {name}")
        goal = effective_prompt(row, p800_mode=True)
        seed = catalog.held_revision(roots, name, goal, jmr_title_stem(row["name"]))
        if not seed or not seed[0] or not seed[2]:
            raise ValueError("No matching saved game and plan for " + name)
        seeds[name] = seed

    async def one(row):
        name = f"{row['n']:02}-{row['name']}"
        seed = seeds[name]
        print("Play", name, seed[0], flush=True)
        await catalog.build(
            row, active, info, args.output, accept_passing=False, games_dir=args.output / "storage",
            auto_finish=True, storage_ready=True, max_iters=3, prepared=seed,
            board_capabilities=capabilities, player_review=review,
        )
        catalog.write_report(args.output, rows, progress=True)
        print("Finished", name, flush=True)

    from backend import batch_mode
    with batch_mode(info.model, info.endpoint):
        await asyncio.gather(*(one(row) for row in rows))
    catalog.write_report(args.output, rows)


if __name__ == "__main__":
    catalog.load_dotenv(catalog.ROOT / ".env")
    os.environ.pop("MLX_DEEPSEEK_CLUSTER_STARTUP_LOG", None)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    for key in ("output", "saved", "capabilities"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("games", type=int, nargs="+")
    asyncio.run(run(parser.parse_args()))

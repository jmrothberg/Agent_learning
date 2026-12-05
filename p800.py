"""Agent_learning target for the single KU5P and its native Chrome player."""

import asyncio
import json
import os
import re
from pathlib import Path
import shutil
import sys
import tempfile

from assets import (
    generate_assets,
    jmr_atlas_layout,
    jmr_title_stem,
    materialize_jmr_png_sheets,
    parse_assets_block,
)
from patches import apply_patches, extract_patches


def machine_root():
    return Path(__file__).resolve().parent / "p800_runtime"


def preview_path(source):
    return source.with_suffix(".p800.html")


def candidate(reply, source):
    from agent_stream import StreamMaterializeMixin

    edits = extract_patches(reply)
    if edits and source and "<html_file>" not in reply:
        result = apply_patches(source, edits)
        if result.failed:
            raise ValueError("Patch did not match the current source: " + result.failed[0][2])
        html = result.text
    else:
        html = StreamMaterializeMixin._extract_html(reply)
        if not html:
            raise ValueError("Return a complete HTML document inside <html_file>.")
    if "jmr-toolbox: resident-v2" not in html:
        html = "<!-- jmr-toolbox: resident-v2 -->\n" + html
    if "jmr-clean-ui:" not in html:
        html = "<!-- jmr-clean-ui: session-v3-explicit -->\n" + html
    return html


def unfinished_document(reply):
    """Keep visible HTML that a model reply ended before completing."""
    from agent_helpers import _strip_thinking

    reply = _strip_thinking(reply)
    start = re.search(r"<!doctype\s+html\b|<html(?:\s|>)", reply, re.I)
    if start is None or re.search(r"</html\s*>", reply[start.start():], re.I):
        return ""
    return reply[start.start():]


def join_continuation(partial, reply):
    # Repeat the last (possibly half-written) line, so token boundaries and
    # transport-level whitespace stripping cannot change a JS identifier.
    prefix, newline, line = partial.rstrip("\n").rpartition("\n")
    more = re.sub(r"^\s*<continuation>\s*\n?", "", reply).lstrip()
    more = re.sub(r"</continuation>\s*$", "", more, flags=re.I)
    if not more.startswith(line.lstrip()) or len(more.rstrip()) <= len(line.strip()):
        raise ValueError("Continuation must repeat the last saved line and extend it.")
    return prefix + newline + line[:len(line) - len(line.lstrip())] + more


def plan_probes(agent, reply):
    probes = agent._extract_probes(reply, include_controls=True)
    if not probes:
        # Small coders sometimes return the same plan as a JSON object or array.
        for block in re.findall(r"```(?:json)?\s*(.*?)```", reply, re.S):
            try:
                doc = json.loads(block)
            except ValueError:
                continue
            items = doc.get("probes") if isinstance(doc, dict) else doc
            if isinstance(items, list):
                probes = agent._extract_probes("<probes>" + json.dumps(items) + "</probes>", include_controls=True)
                if probes:
                    break
    # Accept the planner's expanded spelling of the native canvas-size check.
    for probe in probes:
        if re.fullmatch(
            r"\s*p800\.canvas\.width\s*===?\s*800\s*&&\s*"
            r"p800\.canvas\.height\s*===?\s*600\s*;?\s*", probe["expr"]
        ):
            probe["expr"] = "p800.canvas"
    return probes


async def run_probe(page, game, expr):
    if expr == "p800.canvas":
        return await game.evaluate("""() => {
            const canvas = document.querySelector('canvas');
            return canvas.width === 800 && canvas.height === 600;
        }""")
    if expr == "p800.moveRight":
        # Sample equal frame counts so automatic scrolling cannot pass as input.
        sample = """async () => {
            for (let i = 0; i < 4; i++) await new Promise(requestAnimationFrame);
            return state.player.x;
        }"""
        start = await game.evaluate("state.player.x")
        idle = await game.evaluate(sample)
        await page.keyboard.down("ArrowRight")
        try:
            moved = await game.evaluate(sample)
        finally:
            await page.keyboard.up("ArrowRight")
        return moved > idle and moved - idle > idle - start
    return await game.evaluate(expr)


async def check_probe(page, game, probe):
    before = await game.evaluate(probe["before"]) if "before" in probe else None
    if "click" in probe:
        x, y = probe["click"]
        screen = page.locator("#screen")
        box = await screen.bounding_box()
        if box is None:
            raise ValueError("The game screen is hidden.")
        await screen.click(position={"x": x * box["width"] / 800, "y": y * box["height"] / 600})
    key, frames = probe.get("controls", (None, 0))
    if key:
        await page.keyboard.down(key)
    try:
        await game.evaluate(
            """async n => {
            for (let i = 0; i < n; i++) await new Promise(requestAnimationFrame);
        }""",
            frames,
        )
        if "before" in probe:
            return await game.evaluate("before => (" + probe["expr"] + ")", before)
        return await run_probe(page, game, probe["expr"])
    finally:
        if key:
            await page.keyboard.up(key)


async def playtest(preview, probes, stem, on_ready, warnings):
    """Run probes in the game realm, where the resident Toolbox is linked."""
    from playwright.async_api import async_playwright, Error as BrowserError

    page_errors = []
    async with async_playwright() as pw:
        chrome = shutil.which("google-chrome") or shutil.which("google-chrome-stable")
        mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        if not chrome and mac_chrome.is_file():
            chrome = str(mac_chrome)
        browser = await pw.chromium.launch(executable_path=chrome)
        try:
            page = await browser.new_page()
            def on_page_error(exc):
                page_errors.append(str(exc))

            page.on("pageerror", on_page_error)
            page.on("console", lambda msg: warnings.append(msg.text) if msg.type == "error" else None)
            await page.goto(preview.resolve().as_uri(), wait_until="domcontentloaded")
            await page.wait_for_selector("iframe", state="attached", timeout=8000)
            game = page.frames[-1]
            await game.wait_for_function(
                'typeof _tbSRole !== "undefined" && _tbSRole === 8', timeout=5000
            )
            ready = await game.evaluate("""() => {
                const c = document.querySelector('canvas');
                return c.width === 800 && c.height === 600 && _tbSViewport === 0 &&
                    typeof tbCopyBits === 'function' && toolbox(0,0,0,0) === 0x17fff;
            }""")
            if not ready:
                raise ValueError("Use game role 8, viewport 0 and the 800 × 600 resident Toolbox.")
            status = page.locator("#status")
            if await status.evaluate("el => el.classList.contains('error')"):
                raise ValueError(await status.inner_text())
            if page_errors:
                raise ValueError("P800 startup: " + "; ".join(page_errors))
            page.remove_listener("pageerror", on_page_error)
            page.on("pageerror", lambda exc: warnings.append(str(exc)))
            await on_ready()
            if not await game.evaluate("name => _tbSProgram.toUpperCase() === name", stem + ".HTM"):
                warnings.append(
                    f'Call tbSessionProgram("{stem}.HTM") so Game → Restart launches this game.'
                )
            for probe in probes:
                try:
                    frames = probe.get("controls", [None, 0])[1]
                    passed = await asyncio.wait_for(check_probe(page, game, probe), 12 + frames / 30)
                    if passed is not True:
                        warnings.append(f"Failed game probe {probe['name']}: {probe['expr']}")
                except Exception as exc:
                    warnings.append(f"Game probe {probe['name']}: {exc}")
            sound_button = page.locator("#sound")
            await sound_button.click()
            await page.wait_for_function(
                "document.querySelector('#sound').textContent === 'Sound on'", timeout=3000
            )
            await sound_button.click()
            if await page.locator("#status").evaluate("el => el.classList.contains('error')"):
                warnings.append(await page.locator("#status").inner_text())
        except BrowserError as exc:
            raise ValueError(f"P800 Chrome check: {exc}") from exc
        finally:
            await browser.close()


async def validate(source, stem, probes, root, sheets=(), *, browser=None):
    """Open the portable game on startup. Run gameplay probes in a separate browser."""
    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
        preview = Path(tmp) / "preview.html"
        export = Path(tmp) / "for_storage"
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(root / "tools/p800_preview.py"),
            str(source.resolve()),
            str(preview),
            "--stem",
            stem,
            "--export-dir",
            str(export.resolve()),
            *(arg for sheet in sheets for arg in ("--sheet", sheet)),
            cwd=root,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await proc.communicate()
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        if proc.returncode:
            raise ValueError("KU5P compile/model: " + (err or out).decode(errors="replace")[-2000:])
        published = False

        async def publish():
            nonlocal published
            target = preview_path(source)
            destination = source.parent / "for_storage"
            destination.mkdir(exist_ok=True)
            # The new build can drop all sprites during a continuation.
            if not (export / (stem + ".ARTX")).exists():
                (destination / (stem + ".ARTX")).unlink(missing_ok=True)
            for item in export.iterdir():
                item.replace(destination / item.name)
            preview.replace(target)
            published = True
            if browser is not None:
                await browser.open_url(target.resolve().as_uri())

        warnings = []
        try:
            await playtest(preview, probes, stem, publish, warnings)
        except (ValueError, TimeoutError) as exc:
            if not published:
                raise
            warnings.append(f"Gameplay checks incomplete: {exc or 'timed out'}")
        return warnings


async def run_game(agent, goal, *, continuation=False, plan_only=False, patch_only=False):
    from agent import AgentEvent
    import backend as backend_module

    root = machine_root()
    path = agent.out_path
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = jmr_title_stem(path.stem)
    if stem == "FINDER":
        stem = "FINDGAME"
    guide = (root / "P800.md").read_text().split("\n## Maintainer handoff", 1)[0]
    planning, _, examples = guide.partition("\n## A working starter")
    board_rules = planning.partition("\n## Plan the game")[0].strip()
    board_rules += f'\nUse tbSessionProgram("{stem}.HTM") for this game.'
    starter_match = re.search(r"```html\s*\n(.*?)\n```", examples, re.S)
    starter = starter_match[1].replace('tbSessionProgram("PADDLE.HTM")', f'tbSessionProgram("{stem}.HTM")') if starter_match else ""
    backend = agent.get_backend("coder")
    info = backend.info
    managed_ada = getattr(backend_module, "managed_ada_model", None)
    ada_qwen = info.name == "vllm" and managed_ada is not None and managed_ada(info.model, info.endpoint)
    retry_empty_build = False
    stop = agent._ensure_stop_event()
    stop.clear()

    token_callback = agent._role_token_cb("coder")
    token_callback.on_thinking = agent._thinking_cb_wrapper

    async def ask(task, instructions, *, stream=False, stage="p800_probe"):
        nonlocal retry_empty_build
        if stop.is_set():
            raise asyncio.CancelledError
        messages = [dict(role="system", content=instructions), dict(role="user", content=task)]
        if ada_qwen and stream:
            stream_stage = "p800_plan"
            if stage == "p800_build":
                stream_stage = "fix" if source else "first_build"
                if retry_empty_build:
                    stream_stage = "p800_direct_retry"
            if stage == "p800_continue":
                stream_stage = "p800_direct_retry"
            agent._messages = messages
            text = await agent._stream(token_callback, stage=stream_stage)
            if stop.is_set():
                raise asyncio.CancelledError
            agent._trace({"kind": "assistant_reply", "stage": stage, "content": text})
            if stage == "p800_build":
                retry_empty_build = not text.strip()
                if retry_empty_build:
                    raise ValueError("The model returned no visible code.")
            return text
        response = await backend.stream_chat(
            messages, options={"num_ctx": agent.num_ctx, "_stage": stage}, cancel_event=stop,
            on_token=token_callback if stream else None,
        )
        if stop.is_set():
            raise asyncio.CancelledError
        if getattr(response, "crashed", False) or getattr(response, "stalled", False):
            raise RuntimeError(getattr(response, "error_message", None) or "P800 model stream stopped.")
        agent._trace({
            "kind": "assistant_reply", "stage": stage, "content": response.text,
            "completion_tokens": getattr(response, "completion_tokens", None),
            "thinking_chunks": getattr(response, "thinking_tokens", None),
            "max_tokens_hit": getattr(response, "max_tokens_hit", None),
        })
        if stage == "p800_build" and not response.text.strip():
            reason = "The model returned no visible output."
            if getattr(response, "max_tokens_hit", False):
                reason = "The model reached its output limit before returning any visible output."
            raise ValueError(reason)
        return response.text

    if not continuation:
        agent._goal = goal
        agent._p800_sheets = {}
        agent._p800_poses = {}
    source = ""
    if continuation or patch_only or agent.seed_file:
        seed = path if continuation else (agent.seed_file or path)
        source = seed.read_text()
    brief = agent._goal if continuation else goal
    yield AgentEvent("phase", "Planning P800 game")
    game_request = "Game request: " + brief
    if continuation:
        game_request += "\nRequested change: " + goal
    plan_request = game_request
    if source:
        plan_request += "\nCurrent game source for designing the probes:\n" + source
    plan_request += "\nReturn the planning tags now."
    yield AgentEvent("activity", "streaming", {"role": "coder", "label": "P800 plan"})
    plan = await ask(plan_request, planning, stream=True, stage="p800_plan")
    yield agent._activity_idle_event()
    probes = plan_probes(agent, plan)
    plan_warnings = []
    if not probes:
        note = "No usable gameplay probes in the plan. Manual play is available after startup."
        plan_warnings.append(note)
        yield AgentEvent("info", note)
    elif not any("click" in p or "controls" in p or p["expr"] == "p800.moveRight" or "dispatchEvent" in p["expr"] for p in probes):
        plan_warnings.append("The plan did not exercise player input. Try the controls in the preview.")
    yield AgentEvent("plan", plan)
    if plan_only:
        return
    specs = parse_assets_block(plan, max_assets="all")
    sheets = getattr(agent, "_p800_sheets", {}) if continuation else {}
    if specs:
        yield AgentEvent("activity", "generating_assets", {
            "role": "coder", "label": f"Generating {len(specs)} P800 sprite poses",
        })
        poses = await asyncio.to_thread(generate_assets, specs, path.parent / "p800_poses")
        # A continuation keeps the indices of every previously published sheet.
        known = getattr(agent, "_p800_poses", {}) if continuation else {}
        all_poses = {**known, **poses}
        if known and list(all_poses) != list(known):
            # Pack new poses as additional sheets so existing handles stay stable.
            fresh = {k: v for k, v in poses.items() if k not in known}
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                extra = materialize_jmr_png_sheets(fresh, tmp, stem)
                ordered = list(dict.fromkeys(extra.values()))
                index = len(set(sheets.values()))
                if index + len(ordered) > 16:
                    raise ValueError("P800 continuation would exceed 16 sheets.")
                for i, old in enumerate(ordered, index):
                    dst = path.parent / f"{stem}-{i}.png"
                    shutil.copyfile(old, dst)
                    sheets.update({k: dst for k, v in extra.items() if v == old})
        else:
            sheets = materialize_jmr_png_sheets(all_poses, path.parent, stem)
        agent._p800_poses = all_poses
        yield agent._activity_idle_event()
    agent._p800_sheets = sheets
    layout = jmr_atlas_layout(sheets, stem)
    sheet_names = [item["file"] for item in layout]
    # The edited request is authoritative. Replaying planner prose here also
    # replayed invented method names and prompted the coder to plan again.
    task = game_request + "\n"
    state_paths = sorted({field for probe in probes for field in re.findall(r"\bstate(?:\.\w+)+", probe["expr"])})
    if state_paths:
        task += "Keep these gameplay values observable: " + ", ".join(state_paths) + "\n"
    if any(probe["expr"] == "p800.moveRight" for probe in probes):
        task += "The movement check reads state.player.x.\n"
    if layout:
        task += (
            f"Sheet layout: {json.dumps(layout)}\n"
            'The packer already has the ordered sheet filenames.\n'
            'Use literal handles such as atlas.src="jmr:spr:0" and drawImage with the supplied crop.\n'
        )
    missing = [item["name"] for item in specs if item["name"] not in sheets]
    if missing:
        yield AgentEvent(
            "error", "Could not generate or pack requested PNG poses: " + ", ".join(missing)
        )
        return
    errors = []
    source_diagnostic = ""
    reply_diagnostic = ""
    partial = ""
    attempt = 0
    attempts_available = agent.max_iters
    while attempt < attempts_available:
        attempt += 1
        yield AgentEvent("phase", f"P800 build {attempt}/{attempts_available}")
        instructions = board_rules
        prompt = task
        if source:
            prompt += "\nCurrent HTML:\n" + source
        else:
            instructions += "\n\nStarter:\n" + starter
        if source_diagnostic:
            prompt += "\nCurrent file failed:\n" + source_diagnostic
        if reply_diagnostic:
            prompt += "\nPrevious reply could not be used:\n" + reply_diagnostic
        if source and not reply_diagnostic:
            prompt += (
                "\nReturn the edits in <patch> blocks. Copy SEARCH text exactly from the current HTML.\n"
                "<patch>\n<<<<<<< SEARCH\nold lines\n=======\nnew lines\n>>>>>>> REPLACE\n</patch>"
            )
        else:
            prompt += "\nReturn the complete playable HTML. Begin with <html_file> and end with </html_file>."
        yield AgentEvent("activity", "streaming", {"role": "coder", "label": f"P800 build {attempt}"})
        warnings = plan_warnings.copy()
        wrote_source = False
        try:
            if not partial:
                reply = await ask(prompt, instructions, stream=True, stage="p800_build")
                partial = unfinished_document(reply) if not extract_patches(reply) else ""
            while partial:
                yield AgentEvent("info", "Continuing the saved P800 source from its last line.")
                # Include the current function and a symbol index. Older code stays on
                # disk/in memory, so the whole growing game need not fit in one request.
                functions = list(re.finditer(r"^function\s+\w+\s*\([^)]*\)", partial, re.M))
                tail = partial[functions[-1].start():] if functions else partial
                resume = (task + "\nDefined functions: " + ", ".join(m[0] for m in functions)
                          + "\nSaved source ending:\n" + tail
                          + "\nReturn <continuation> followed by the last saved line in full, "
                          "starting with its exact characters. Then finish the remaining source "
                          "through </html>. End with </continuation>.")
                if reply_diagnostic:
                    resume += "\n" + reply_diagnostic
                more = await ask(resume, board_rules, stream=True, stage="p800_continue")
                reply = join_continuation(partial, more)
                partial = unfinished_document(reply)

            yield agent._activity_idle_event()
            source = candidate(reply, source)
            path.write_text(source)
            wrote_source = True
            reply_diagnostic = ""
            source_diagnostic = ""
            agent._current_file = source
            agent._save_snapshot(source)
            yield AgentEvent("code", str(path), {"size": len(source.encode())})
            yield AgentEvent("activity", "testing", {"role": "coder", "label": "Checking P800 build and controls"})
            warnings.extend(await validate(path, stem, probes, root, sheet_names, browser=agent.browser))
            errors = []
        except (ValueError, TimeoutError) as exc:
            diagnostic = f"P800 check: {exc or 'timed out'}"
            if wrote_source:
                source_diagnostic = diagnostic
            else:
                reply_diagnostic = diagnostic
            errors = [msg for msg in (source_diagnostic, reply_diagnostic) if msg]
        yield agent._activity_idle_event()
        report = {"ok": not errors, "errors": errors, "soft_warnings": warnings, "iteration": attempt}
        agent._last_test_report = report
        agent._trace({"kind": "p800_validation", **report})
        yield AgentEvent(
            "test",
            "\n".join(errors or warnings) or "KU5P compile/model and native Chrome probes passed.",
            report,
        )
        if agent._step_mode:
            yield AgentEvent("await_user", "Try the game if it opened. Press Enter to continue, or describe what happened.", {"just_finished_iter": attempt, "materialized": wrote_source})
            while agent._step_mode and agent._step_pause_should_wait() and not stop.is_set():
                await asyncio.sleep(0.1)
            if stop.is_set():
                raise asyncio.CancelledError
            agent._step_continue = False
            if agent._user_force_done and errors:
                yield AgentEvent("error", "Stopped before this build passed startup.")
                return
            if agent.has_pending_user_input() and not agent._user_force_done:
                notes = list(agent._pending_feedback)
                if agent._pending_answer:
                    notes.append(agent._pending_answer)
                agent._pending_feedback.clear()
                agent._pending_answer = None
                task += "\nPlayer feedback:\n" + "\n".join(notes) + "\n"
                attempts_available = max(attempts_available, attempt + 1)
                continue
        if not errors:
            if not warnings:
                agent._save_best(source)
            label = "P800 preview with warnings" if warnings else "P800 preview"
            message = f"{label}: {preview_path(path)}"
            message += f"\nFiles to copy to storage: {path.parent / 'for_storage'}"
            yield AgentEvent("done", message)
            return
    yield AgentEvent("error", "P800 repair budget exhausted. " + "\n".join(errors))

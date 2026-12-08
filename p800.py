"""Agent_learning target for the single KU5P and its native Chrome player."""

import asyncio
import base64
from html import escape, unescape
from html.parser import HTMLParser
import json
import os
import re
from pathlib import Path
import shutil
import sys
import tempfile

from assets import (
    generate_assets,
    is_repeating_surface,
    jmr_atlas_layout,
    jmr_title_stem,
    materialize_jmr_png_sheets,
    parse_assets_block,
)
from p800_sprites import backdrop_warnings, check_poses
from patches import apply_patches, extract_patches


def machine_root():
    return Path(__file__).resolve().parent / "p800_runtime"


def preview_path(source):
    return source.with_suffix(".p800.html")


def failed_preview_path(source):
    return source.with_name(source.stem + "-failed.p800.html")


class P800ValidationError(ValueError):
    preview = None
    stage = "browser"


class GameplayFault(P800ValidationError):
    """The running program itself stopped during a player action."""

    stage = "gameplay"


class P800ModelStreamError(RuntimeError):
    """The model connection failed while handling a P800 turn."""


class UnmatchedModelEdits(ValueError):
    def __init__(self, result):
        self.draft = result.text
        details = []
        for index, edit, reason in result.failed:
            details.append(f"Edit {index + 1}: {reason}\nYour unmatched SEARCH:\n{edit.search}"
                           f"\nYour proposed replacement:\n{edit.replace}")
        super().__init__("Use the unpublished draft below. Resubmit the missing edits with "
                         "unique anchors, including their surrounding context.\n" + "\n".join(details))


def recover_restarted_document(html):
    """Take the final complete document after abandoned stream prefixes."""
    class Boundaries(HTMLParser):
        def __init__(self):
            super().__init__()
            self.doctype = None
            self.starts = []
            self.ends = []

        def handle_decl(self, decl):
            if decl.lower().split() == ["doctype", "html"]:
                self.doctype = self.getpos()

        def handle_starttag(self, tag, attrs):
            if tag == "html":
                self.starts.append(self.doctype or self.getpos())
                self.doctype = None

        def handle_endtag(self, tag):
            if tag == "html":
                self.ends.append(self.getpos())

    boundaries = Boundaries()
    boundaries.feed(html)
    if len(boundaries.starts) > 1 and len(boundaries.ends) == 1:
        line, column = boundaries.starts[-1]
        if (line, column) < boundaries.ends[0]:
            lines = html.splitlines(keepends=True)
            return lines[line - 1][column:] + "".join(lines[line:])
    return html


def candidate(reply, source):
    from agent_stream import StreamMaterializeMixin

    edits = extract_patches(reply)
    html = None
    if not edits or not source or "<html_file>" in reply:
        html = StreamMaterializeMixin._extract_html(reply)
    if html:
        # A restarted stream can leave partial document prefixes before the
        # coder's final complete document. Keep that document as emitted.
        html = recover_restarted_document(html)
    elif edits and source:
        result = apply_patches(source, edits)
        if result.failed:
            raise UnmatchedModelEdits(result)
        html = result.text
    else:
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
    if more.startswith(line.lstrip()) and len(more.rstrip()) > len(line.strip()):
        return prefix + newline + line[:len(line) - len(line.lstrip())] + more
    # Some models echo the entire shown function first. Accept only a
    # byte-for-byte suffix ending at the cut, so earlier lines cannot change.
    first, separator, _ = more.partition("\n")
    if separator and first:
        saved = partial.rstrip("\n")
        for match in re.finditer(r"(?m)^" + re.escape(first) + r"$", saved):
            overlap = saved[match.start():]
            if more.startswith(overlap) and len(more.rstrip()) > len(overlap):
                return saved + more[len(overlap):]
    raise ValueError("Continuation must repeat the last saved line and extend it.")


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
        if probe["expr"].strip() == "!!p800.canvas" or re.fullmatch(
            r"""\s*(?:typeof\s+p800\s*!==?\s*(['"])undefined\1\s*&&\s*)?"""
            r"(?:(?:!!)?p800\.canvas\s*&&\s*)?p800\.canvas\.width\s*===?\s*800\s*&&\s*"
            r"p800\.canvas\.height\s*===?\s*600\s*;?\s*", probe["expr"]
        ):
            probe["expr"] = "p800.canvas"
    # A planner can put the start button's own outcome in its prerequisites.
    # Only reorder the first input's exact state comparison. Preserve independent
    # prerequisites (for example, waiting for a countdown before accelerating).
    first = next((check for check in probes if player_action(check)), None)
    if (first and first.get("controls") and first.get("wait_until") == first["expr"]
            and re.fullmatch(r"state(?:\.\w+)+", first.get("before", ""))
            and re.fullmatch(re.escape(first["before"]) + r"""\s*===?\s*(?:['"][\w -]+['"]|\d+|true|false)""",
                             first["expr"])):
        first["wait_after_input"] = first.pop("wait_until")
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


async def check_probe(page, game, probe, evidence=None):
    from tools import _normalize_probe_expr

    if probe.get("input_error"):
        raise ValueError(probe["input_error"])
    # Planning replies sometimes encode comparison operators as HTML entities
    # inside JSON. Restore the expression before wrapping it in JavaScript.
    expr = _normalize_probe_expr(unescape(probe["expr"]))
    if probe.get("wait_until"):
        wait_until = _normalize_probe_expr(unescape(probe["wait_until"]))
        if evidence is not None:
            evidence["waiting_for"] = wait_until
        await game.wait_for_function(wait_until)
        if evidence is not None:
            evidence.pop("waiting_for", None)
    before = await game.evaluate(_normalize_probe_expr(unescape(probe["before"]))) if "before" in probe else None
    if "before" in probe and before is None:
        # Playwright maps both JS null and undefined to None. A null
        # selection is a valid initial state, an absent field is not.
        field = _normalize_probe_expr(unescape(probe["before"]))
        if await game.evaluate(f"typeof ({field}) === 'undefined'"):
            raise ValueError(f"Missing starting value for {field} before input.")
    if evidence is not None and "before" in probe:
        evidence["before_value"] = before
    if "click" in probe or "drag" in probe:
        screen = page.locator("#screen")
        await screen.scroll_into_view_if_needed()
        box = await screen.bounding_box()
        if box is None:
            raise ValueError("The game screen is hidden.")
        def screen_xy(point):
            return (box["x"] + point[0] * box["width"] / 800,
                    box["y"] + point[1] * box["height"] / 600)
        if "click" in probe:
            await page.mouse.click(*screen_xy(probe["click"]))
        if "drag" in probe:
            start, end = probe["drag"]
            await page.mouse.move(*screen_xy(start))
            await page.mouse.down()
            try:
                await page.mouse.move(*screen_xy(end), steps=8)
            finally:
                await page.mouse.up()
    if "type_from" in probe:
        word = await game.evaluate(probe["type_from"])
        if not isinstance(word, str) or not word:
            raise ValueError("The displayed text for the typing action is empty or unavailable.")
        for char in word:
            await page.keyboard.press("Space" if char == " " else char)
        if evidence is not None:
            evidence["typed_text"] = word
    controls = probe.get("controls", ())
    held = None
    try:
        for key, frames in zip(controls[::2], controls[1::2]):
            if held is not None:
                await page.keyboard.up(held)
            held = key
            if key is not None:
                await page.keyboard.down(key)
            await game.evaluate("""async n => {
                for (let i = 0; i < n; i++) await new Promise(requestAnimationFrame);
            }""", frames)
        if probe.get("wait_frames") or probe.get("wait_after_input"):
            if held is not None:
                await page.keyboard.up(held)
                held = None
        if probe.get("wait_after_input"):
            if evidence is not None:
                evidence["waiting_after_input"] = expr
            await game.wait_for_function(expr)
            if evidence is not None:
                evidence.pop("waiting_after_input", None)
        if probe.get("wait_frames"):
            await game.evaluate("""async n => {
                for (let i = 0; i < n; i++) await new Promise(requestAnimationFrame);
            }""", probe["wait_frames"])
        if "before" in probe:
            return await game.evaluate("before => (" + expr + ")", before)
        return await run_probe(page, game, expr)
    finally:
        if held is not None:
            await page.keyboard.up(held)


def player_action(check):
    return (any(key in check for key in ("click", "drag", "controls", "type_from"))
            or check["expr"] == "p800.moveRight" or "dispatchEvent" in check["expr"])


async def playtest(preview, probes, stem, on_ready, warnings, observe=None, *, capture_root=None):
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
            status = page.locator("#status")
            try:
                await page.wait_for_function("""() => {
                    const status = document.querySelector('#status');
                    const realm = document.querySelector('iframe')?.contentWindow;
                    return status?.classList.contains('error') || realm?._tbSRole === 8;
                }""")
            except BrowserError as exc:
                detail = " | ".join(page_errors or [await status.inner_text()])
                raise ValueError(f"P800 startup did not reach game role 8. Player reported: {detail}") from exc
            if await status.evaluate("el => el.classList.contains('error')"):
                raise ValueError(await status.inner_text())
            game = page.frames[-1]
            ready = await game.evaluate("""() => {
                const c = document.querySelector('canvas');
                return c.width === 800 && c.height === 600 && _tbSViewport === 0 &&
                    typeof tbCopyBits === 'function' && toolbox(0,0,0,0) === 0x17fff;
            }""")
            if not ready:
                raise ValueError("Use game role 8, viewport 0 and the 800 × 600 resident Toolbox.")
            if page_errors:
                raise ValueError("P800 startup: " + "; ".join(page_errors))
            page.remove_listener("pageerror", on_page_error)
            page.on("pageerror", lambda exc: warnings.append(str(exc)))
            registered = await game.evaluate("_tbSProgram.toUpperCase()")
            if registered != stem + ".HTM":
                raise ValueError(f"Game → Restart opens {registered or 'no title'}. "
                                 f"The exported game is {stem}.HTM. Register that exact filename.")
            # Read the visible player surface, not the game's emulated canvas.
            # Keep evidence local to this build, even when the preview is replaced.
            frames_dir = None
            frame_count = 0

            async def capture(label):
                nonlocal frames_dir, frame_count
                if capture_root is None or frame_count >= 9:
                    return
                try:
                    png = await page.evaluate("document.querySelector('#screen').toDataURL('image/png')")
                    if frames_dir is None:
                        frames_dir = Path(tempfile.mkdtemp(prefix="play-", dir=capture_root))
                    tag = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:48]
                    path = frames_dir / f"{frame_count:02d}-{tag}.png"
                    path.write_bytes(base64.b64decode(png.split(",", 1)[1]))
                except (BrowserError, OSError, ValueError, IndexError) as exc:
                    warnings.append(f"Could not save the play frames: {exc}")
                    frame_count = 9
                    return
                frame_count += 1
                if observe is not None:
                    observe({"kind": "p800_frame", "label": label, "path": str(path)})

            if capture_root is not None:
                await page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
            await capture("Opening")
            await on_ready()
            for probe in probes:
                evidence = {"kind": "p800_player_check", "probe": probe, "passed": False}
                try:
                    frames = sum(probe.get("controls", [])[1::2]) + probe.get("wait_frames", 0)
                    passed = await asyncio.wait_for(check_probe(page, game, probe, evidence), 12 + frames / 30)
                    evidence["passed"] = passed is True
                    if passed is False:
                        warnings.append(f"Gameplay check did not confirm {probe['name']}.")
                    elif passed is not True:
                        evidence["error"] = "The check returned a value instead of true or false."
                        warnings.append(f"Unusable gameplay check {probe['name']}: {evidence['error']}")
                except Exception as exc:
                    if not str(exc) and "waiting_for" in evidence:
                        evidence["error"] = f"Timed out before input waiting for {evidence['waiting_for']}."
                    elif not str(exc) and "waiting_after_input" in evidence:
                        evidence["error"] = f"Timed out after input waiting for {evidence['waiting_after_input']}."
                    else:
                        evidence["error"] = str(exc) or "Timed out waiting for game frames."
                    # Keep the complete browser stack in the trace. The player
                    # needs to know whether the test or the game stopped.
                    detail = evidence["error"].splitlines()[0]
                    if missing := re.search(r"ReferenceError: ([\w$]+) is not defined", detail):
                        warnings.append(f"Could not verify {probe['name']}. The check looked for "
                                        f"{missing[1]}, which the game does not expose.")
                    else:
                        warnings.append(f"Could not run gameplay check {probe['name']}: {detail}")
                if observe is not None:
                    observe(evidence)
                if await status.evaluate("el => el.classList.contains('error')"):
                    raise GameplayFault(f"After {probe['name']}: {await status.inner_text()}")
                if player_action(probe) and "waiting_for" not in evidence:
                    await capture(probe["name"])
            sound_button = page.locator("#sound")
            await sound_button.click()
            await page.wait_for_function(
                "document.querySelector('#sound').textContent === 'Sound on'", timeout=3000
            )
            await sound_button.click()
            if await page.locator("#status").evaluate("el => el.classList.contains('error')"):
                raise GameplayFault(await status.inner_text())
        except BrowserError as exc:
            raise ValueError(f"P800 Chrome check: {exc}") from exc
        finally:
            await browser.close()


def named_array_locations(html, length):
    """Locate original native array literals matching a hardware-model fault."""
    import esprima

    matches = []
    for script in re.finditer(r"<script\b([^>]*)>(.*?)</script>", html, re.S | re.I):
        if re.search(r"""data-ku5p-logic|data-host\s*=\s*["']chrome["']""", script[1], re.I):
            continue
        try:
            tree = esprima.parseScript(script[2], loc=True).toDict()
        except (esprima.Error, RecursionError):
            continue
        offset = html.count("\n", 0, script.start(2))
        nodes = [tree]
        while nodes:
            node = nodes.pop()
            if isinstance(node, list):
                nodes.extend(node)
            elif isinstance(node, dict):
                array = node.get("init") or {}
                if (node.get("type") == "VariableDeclarator" and array.get("type") == "ArrayExpression"
                        and len(array["elements"]) == length and node["id"].get("name")):
                    matches.append(f'{node["id"]["name"]} at HTML line {offset + array["loc"]["start"]["line"]}')
                nodes.extend(value for value in node.values() if isinstance(value, (dict, list)))
    return matches


def capacity_feedback(diagnostic):
    """Send precise resource failures back through the local agent's repair loop."""
    limits = (
        (r"name count (\d+) > NAME_CAP (\d+)|string table overflow \((\d+) > (\d+)\)",
         "names", "Reuse labels and colors. Draw changing scores directly with fillText."),
        (r"name bytes (\d+) > NAME_BYTES (\d+)", "string bytes",
         "Shorten long strings and avoid retaining changing text."),
        (r"object slots (\d+) > (\d+)", "object fields",
         "Group related fields into smaller records."),
        (r"array length (\d+) > (\d+)", "array elements",
         "Use a packed numeric buffer for large grids or split the collection."),
    )
    for pattern, unit, advice in limits:
        if match := re.search(pattern, diagnostic):
            used, limit = (int(v) for v in match.groups() if v is not None)
            return f"\n{used} {unit}, {used-limit} over the {limit} limit. {advice}"
    return ""


async def validate(source, stem, probes, root, sheets=(), *, browser=None, observe=None, public_folder=None):
    """Open the portable game on startup. Run gameplay probes in a separate browser."""
    from tools import native_canvas_runtime_error

    runtime_error = native_canvas_runtime_error(source.read_text(encoding="utf-8"))
    if runtime_error:
        error = P800ValidationError(runtime_error)
        error.stage = "board"
        raise error
    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
        preview = Path(tmp) / "preview.html"
        export = Path(tmp) / "for_storage"

        def save_failed_preview(error, candidate):
            if not candidate.is_file():
                return
            banner = (
                '<aside role="status" style="padding:6px 12px;background:#632b13;color:#fff">'
                '<strong>Chrome only · KU5P validation failed</strong> · '
                f'{escape(str(error).splitlines()[0])}</aside>'
            )
            marked = Path(tmp) / "failed.html"
            marked.write_text(candidate.read_text().replace("<body>", "<body>\n" + banner, 1))
            error.preview = marked.replace(failed_preview_path(source))

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(root / "tools/p800_preview.py"),
            str(source.resolve()),
            str(preview),
            "--stem",
            stem,
            "--export-dir",
            str(export.resolve()),
            "--preview-on-inconclusive",
            "--preview-on-failure",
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
            diagnostic = (err or out).decode(errors="replace").strip()
            diagnostic += capacity_feedback(diagnostic)
            if "16-slot call scope" in diagnostic:
                diagnostic += "\nReduce the named function’s parameter count. Group related arguments."
            size = re.search(r"array length (\d+) > \d+", diagnostic)
            if size:
                matches = named_array_locations(source.read_text(), int(size[1]))
                if matches:
                    diagnostic += "\nMatching native array literals: " + ", ".join(matches)
            error = P800ValidationError("KU5P compile/model: " + diagnostic)
            error.stage = "board"
            save_failed_preview(error, preview)
            raise error
        certification = json.loads(out.decode())
        if observe is not None:
            observe({"kind": "p800_board_check", "model_status": certification["model_status"],
                     "usage": certification.get("usage", {}),
                     "program_sha256": certification.get("program_sha256")})
        published = False

        async def publish():
            nonlocal published
            target = preview_path(source)
            preview.replace(target)
            published = True
            if observe is not None:
                observe({"kind": "p800_browser_ready"})
            if browser is not None:
                await browser.open_url(target.resolve().as_uri())

        warnings = [certification["model_warning"]] if "model_warning" in certification else []
        try:
            await playtest(preview, probes, stem, publish, warnings, observe,
                           capture_root=source.parent if observe is not None else None)
        except GameplayFault as exc:
            candidate = preview_path(source) if published else preview
            save_failed_preview(exc, candidate)
            if published and exc.preview:
                candidate.unlink()
            raise
        except (ValueError, TimeoutError) as exc:
            if not published:
                error = P800ValidationError(str(exc) or "Chrome startup timed out.")
                save_failed_preview(error, preview)
                raise error from exc
            warnings.append(f"Gameplay checks incomplete: {exc or 'timed out'}")
        destination = source.parent / "for_storage"
        if export.is_dir() and public_folder is not None:
            from p800_library import publish as publish_game
            publish_game(export, public_folder, source, sheets=sheets)
        elif public_folder is not None and published:
            # Keep an unverified Chrome revision accessible alongside the last board package.
            label = public_folder.name + ("-preview-only" if any(public_folder.glob("*.HTML")) else "")
            preview_copy = Path(tmp) / "top-preview.html"
            shutil.copyfile(preview_path(source), preview_copy)
            preview_copy.replace(public_folder.parent / (label + ".p800.html"))
        elif export.is_dir():
            destination.mkdir(exist_ok=True)
            # The new build can drop all sprites during a continuation.
            if not (export / (stem + ".ARTX")).exists():
                (destination / (stem + ".ARTX")).unlink(missing_ok=True)
            for item in export.iterdir():
                item.replace(destination / item.name)
        if observe is not None and export.is_dir():
            observe({"kind": "p800_board_export"})
        return warnings


def seed_sheets(seed, output, stem):
    """Restore pack order and crop names when a saved game is opened for editing."""
    seed_stem = jmr_title_stem(seed.stem)
    manifest = seed.with_suffix(".p800-atlas.json")
    if manifest.is_file():
        layout = json.loads(manifest.read_text())
    else:
        # Builds predating the manifest have numbered sheets alongside the game.
        files = sorted((int(m[1]), f) for f in seed.parent.glob(f"{seed_stem}-*.png")
                       if (m := re.fullmatch(re.escape(seed_stem) + r"-(\d+)\.png", f.name)))
        layout = [{"file": f.name, "names": [f.stem]} for _, f in files]
    sheets = {}
    for index, item in enumerate(layout):
        filename = item["file"]
        if filename != f"{seed_stem}-{index}.png":
            raise ValueError(f"Expected sheet {seed_stem}-{index}.png, found {filename}.")
        src = seed.parent / filename
        dst = output / f"{stem}-{index}.png"
        if not src.is_file():
            raise ValueError(f"Missing saved P800 sheet: {filename}")
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        for name in item["names"]:
            sheets[name] = dst
    return sheets


def game_reference(guide, request):
    """Select only the applicable rows of the bundled board reference."""
    topics = {
        "Packed buffers": r"tile ?map|grid|pathfind|voxel|large array|flood fill|raycast|Uint(?:8|16)Array|Int16Array",
        "Paint": r"gradient|glow|composit|alpha|lighting|ellipse|translucen",
        "Canvas": r"rotate|rotation|scale|transform|perspective|3[dD]\b",
        "Redraw": r"ray.?cast|first.person|scroll|camera|perspective|3d\b|ghosting|trails?\b|redraw|offscreen|drawImage",
        "WAV clips": r"\bwav\b|\.wav|new Audio|currentTime|audio clip",
        "Versioned arrays and sets": r"\bnew\s+Set\s*\(|\bArray\.(?:from|isArray)\s*\(|\.(?:splice|slice|shift|flatMap)\s*\(|array spread",
        "Versioned records": r"object spread|object methods|\bObject\.(?:keys|entries)\s*\(",
        "Versioned bindings": r"data-ku5p-logic|destructur",
        "Ordinary text and storage": r"localStorage|persist|save game|high score",
    }
    selected = {label for label, pattern in topics.items() if re.search(pattern, request, re.I)}
    if selected.intersection({"Versioned arrays and sets", "Versioned records"}):
        selected.add("Versioned bindings")
    rows = []
    for line in guide.splitlines():
        if not line.startswith("| "):
            continue
        fields = line.split("|", 2)
        label = fields[1].strip()
        if label in selected:
            rows.append(fields[2].rstrip(" |"))
    if "Versioned bindings" in selected:
        rows.append("Keep managed records in the logic block. Share numbers and booleans with the drawing script.")
    if re.search(r"\b(?:pointer\w*|drag(?:s|ged|ging)?|dblclick|double.click|click\w*|mouse\w*)\b", request, re.I):
        rows.append("Use tbSessionListen for pointerdown, pointermove, pointerup and dblclick. "
                    "Use clientX/Y in screen pixels and setPointerCapture on the canvas during drags.")
    return "\n".join(rows)


def describe_asset(spec, art_reference, *, surface):
    """Keep a whole scene description out of individual tiles and poses."""
    spec["_p800_art"] = "tile" if surface else "scene" if spec["name"].startswith("bg_") else "sprite"
    if art_reference:
        spec["art_reference"] = art_reference
    # Children inherit the subject, without the parent's rendering directions.
    spec["_p800_subject"] = spec["prompt"]
    if (not surface and art_reference and len(art_reference.split()) <= 20
            and art_reference.casefold() not in spec["prompt"].casefold()):
        spec["prompt"] += ". Match " + art_reference + "."


async def run_game(agent, goal, *, continuation=False, plan_only=False, patch_only=False):
    from agent import AgentEvent
    from backend import managed_ada_model

    root = machine_root()
    path = agent.out_path
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = jmr_title_stem(path.stem)
    if stem == "FINDER":
        stem = "FINDGAME"
    guide = (root / "P800.md").read_text().split("\n## Maintainer handoff", 1)[0]
    intro, _, examples = guide.partition("\n## A working starter")
    board_rules, _, plan_rules = intro.partition("\n## Plan the game")
    planning = board_rules.partition("\n## Build the game")[0] + plan_rules
    board_rules = board_rules.strip()
    board_rules += f'\nUse tbSessionProgram("{stem}.HTM") for this game.'
    starter_match = re.search(r"```html\s*\n(.*?)\n```", examples, re.S)
    starter = starter_match[1].replace('tbSessionProgram("PADDLE.HTM")', f'tbSessionProgram("{stem}.HTM")') if starter_match else ""
    backend = agent.get_backend("coder")
    info = backend.info
    ada_qwen = info.name == "vllm" and managed_ada_model(info.model, info.endpoint)
    retry_empty_build = False
    stop = agent._ensure_stop_event()
    stop.clear()

    token_callback = agent._role_token_cb("coder")
    token_callback.on_thinking = agent._thinking_cb_wrapper

    async def ask(task, instructions, *, stream=False, stage="p800_probe", retry=False):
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
            if stage in ("p800_continue", "p800_plan_retry"):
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
        options = {"num_ctx": agent.num_ctx, "_stage": stage, "_p800_mode": True}
        if retry:
            options["_p800_retry"] = True
        if stage in ("p800_plan", "p800_plan_retry") and (limit := agent._plan_stage_max_tokens()):
            options["max_tokens"] = limit
        response = await backend.stream_chat(
            messages, options=options, cancel_event=stop,
            on_token=token_callback if stream else None,
        )
        if stop.is_set():
            raise asyncio.CancelledError
        if (getattr(response, "connection_failed", False) or getattr(response, "crashed", False)
                or getattr(response, "stalled", False)):
            raise P800ModelStreamError(getattr(response, "error_message", None) or "P800 model stream stopped.")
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
    sheets = dict(getattr(agent, "_p800_sheets", {}))
    if continuation or patch_only or agent.seed_file:
        seed = path if continuation else (agent.seed_file or path)
        source = seed.read_text()
        if not sheets:
            sheets = seed_sheets(getattr(agent, "_p800_seed_assets", seed), path.parent, stem)
            if seed.parent != path.parent:
                for wav in seed.parent.glob("*"):
                    if wav.is_file() and wav.suffix.lower() == ".wav":
                        shutil.copyfile(wav, path.parent / wav.name)
    brief = agent._goal if continuation else goal
    yield AgentEvent("phase", "Planning P800 game")
    game_request = "Game request: " + brief
    if continuation:
        game_request += "\nRequested change: " + goal
    outline_path = Path(__file__).resolve().parent / "memory" / "implementation_outlines.jsonl"
    outlines = {}
    for line in outline_path.read_text().splitlines():
        row = json.loads(line)
        if "p800" in row:
            outlines[row["id"].removeprefix("outline-")] = row["p800"]
    declared = re.search(r"\bGame class: ([a-z0-9-]+)\.", brief)
    recipe = outlines.get(declared[1]) if declared else None
    art_match = re.search(r"\bArt reference: (.+?)(?:\. Game class:|$)", brief)
    art_reference = art_match[1].strip().rstrip(".") if art_match else ""
    planning += ("\nReturn <art_reference>medium and palette only</art_reference>. "
                 "Keep vectors as strokes.")
    plan_request = game_request
    if recipe:
        plan_request += "\nGame-class planning advice: " + recipe["mechanic"] + "\nPlaytest idea: " + recipe["playtest"]
    else:
        plan_request += ("\nSelect the closest class for this request in <game_class>...</game_class>: "
                         + ", ".join(outlines))

    if source:
        plan_request += ("\nTest the existing controls and state fields. Preserve the actual opening. "
                         "Only dismiss an intro if the current game has one.\nCurrent game source for designing the probes:\n" + source)
    if sheets:
        plan_request += ("\nExisting packed sheets: " + json.dumps(jmr_atlas_layout(sheets, stem))
                         + "\nRequest only new art needed for the player's change. Preserve the existing handles.")
    plan_request += "\nReturn the planning tags now."
    yield AgentEvent("activity", "streaming", {"role": "coder", "label": "P800 plan"})
    plan = await ask(plan_request, planning, stream=True, stage="p800_plan")
    needs_art = "Artwork method: generated PNGs." in brief and not sheets
    if not plan.strip():
        plan = await ask(plan_request + "\nYour last reply contained no visible plan. Return the planning tags directly.",
                         planning, stream=True, stage="p800_plan_retry")
    if not plan.strip():
        yield AgentEvent("error", "The local planner returned no visible P800 plan on retry.")
        return
    if needs_art and not parse_assets_block(plan, max_assets="all"):
        # Preserve the accepted plan and ask only for the missing asset roster.
        repair = (game_request + "\nReturn one <assets>...</assets> block containing a JSON array. "
                  "Cover the requested subjects and poses, using their art reference.")
        roster = await ask(repair, planning, stream=True, stage="p800_plan_retry")
        if not re.search(r"<assets>", roster, re.I):
            roster = f"<assets>{roster.strip()}</assets>"
        if not parse_assets_block(roster, max_assets="all"):
            yield AgentEvent("error", "The local planner did not supply the requested sprite roster on retry.")
            return
        plan = re.sub(r"<assets>.*?(?:</assets>|$)", "", plan, flags=re.I | re.S) + "\n" + roster
    yield agent._activity_idle_event()
    if not recipe:
        selected = re.search(r"<game_class>\s*([a-z0-9-]+)\s*</game_class>", plan)
        recipe = outlines.get(selected[1]) if selected else None
    if recipe:
        board_rules += "\n" + recipe["mechanic"]
    style = re.search(r"<art_reference>([^<>]+)</art_reference>", plan)
    if style:
        art_reference = style[1].strip()
    probes = plan_probes(agent, plan)
    if not any(player_action(probe) for probe in probes):
        request = (plan_request + "\nThe plan is missing a playable control check. Return only "
                   "<probes> with a JSON array. Give a real player input and an observable "
                   "result, including any start-screen input or wait. Keep the other planning decisions.")
        extra = await ask(request, planning, stream=True, stage="p800_plan_retry")
        actions = [probe for probe in plan_probes(agent, extra) if player_action(probe)]
        if actions:
            probes.extend(actions)
            plan = re.sub(r"<probes>.*?</probes>", "", plan, flags=re.I | re.S)
            plan += "\n<probes>" + json.dumps(probes) + "</probes>"
    plan_warnings = []
    if not probes:
        note = "No usable gameplay probes in the plan. Manual play is available after startup."
        plan_warnings.append(note)
        yield AgentEvent("info", note)
    elif not any(player_action(probe) for probe in probes):
        plan_warnings.append("The plan did not exercise player input. Try the controls in the preview.")
    yield AgentEvent("plan", plan)
    if plan_only:
        return
    specs = parse_assets_block(plan, max_assets="all")
    specs = [spec for spec in specs if spec["name"] not in sheets]
    opaque_surfaces = {spec["name"] for spec in specs if is_repeating_surface(spec)}
    for spec in specs:
        describe_asset(spec, art_reference, surface=spec["name"] in opaque_surfaces)
    if specs:
        yield AgentEvent("activity", "generating_assets", {
            "role": "coder", "label": f"Generating {len(specs)} P800 sprite poses",
        })
        render_errors = {}
        poses = await asyncio.to_thread(generate_assets, specs, path.parent / "p800_poses", errors=render_errors)
        rejected = set(poses)
        poses = await asyncio.to_thread(check_poses, poses, render_errors, opaque_surfaces=opaque_surfaces)
        rejected.difference_update(poses)
        missing_poses = [spec for spec in specs if spec["name"] not in poses]
        if missing_poses:
            names = [spec["name"] for spec in missing_poses]
            agent._trace({"kind": "p800_art_retry", "missing": names, "causes": render_errors.copy()})
            yield AgentEvent("info", "Retrying missing sprite poses: " + ", ".join(names))
            # Derived frames need the original parent descriptions. Successful
            # poses are exact cache hits when resubmitting that dependency list.
            retry_specs = specs if any(spec.get("from_image") for spec in missing_poses) else missing_poses
            retry_specs = [dict(spec, _p800_retry_art=True)
                           if spec["name"] in rejected else spec for spec in retry_specs]
            recovered = await asyncio.to_thread(generate_assets, retry_specs, path.parent / "p800_poses",
                                                errors=render_errors)
            poses.update(await asyncio.to_thread(check_poses, recovered, render_errors, opaque_surfaces=opaque_surfaces))
            poses = {spec["name"]: poses[spec["name"]] for spec in specs if spec["name"] in poses}
        # A continuation keeps the indices of every previously published sheet.
        if sheets:
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                extra = materialize_jmr_png_sheets(poses, tmp, stem)
                ordered = list(dict.fromkeys(extra.values()))
                index = len(set(sheets.values()))
                if index + len(ordered) > 16:
                    raise ValueError("The combined art needs more than the KU5P's 16 sheet handles.")
                for i, old in enumerate(ordered, index):
                    dst = path.parent / f"{stem}-{i}.png"
                    shutil.copyfile(old, dst)
                    sheets.update({k: dst for k, v in extra.items() if v == old})
        else:
            sheets = materialize_jmr_png_sheets(poses, path.parent, stem)
        yield agent._activity_idle_event()
        failed = [spec["name"] for spec in specs if spec["name"] not in poses]
        if failed:
            details = [name + ": " + render_errors.get(name, "no PNG returned") for name in failed]
            yield AgentEvent("error", "Could not generate requested sprites. " + " | ".join(details))
            return
    agent._p800_sheets = sheets
    layout = jmr_atlas_layout(sheets, stem)
    if layout or path.with_suffix(".p800-atlas.json").exists():
        path.with_suffix(".p800-atlas.json").write_text(json.dumps(layout, indent=2))
    sheet_names = [item["file"] for item in layout]
    plan_warnings.extend(backdrop_warnings(layout, path.parent))
    # The edited request is authoritative. Replaying planner prose here also
    # replayed invented method names and prompted the coder to plan again.
    task = game_request + "\n"
    state_paths = sorted({field for probe in probes for expression in (probe["expr"], probe.get("before", ""), probe.get("wait_until", ""), probe.get("type_from", ""))
                          for field in re.findall(r"\bstate(?:\.\w+|\[\d+\])+", expression)})
    if source:
        task += "Preserve the current controls, opening and game state unless the player requests a change.\n"
    elif state_paths:
        task += "Keep these gameplay values observable: " + ", ".join(state_paths) + "\n"
    actions = [{k: value for k, value in probe.items() if k in ("name", "controls", "click", "drag", "type_from", "wait_frames", "wait_until")}
               for probe in probes if any(k in probe for k in ("controls", "click", "drag", "type_from"))]
    if actions and not source:
        task += ("Planned player actions, in order: " + json.dumps(actions, ensure_ascii=False)
                 + "\nUse the same controls, screen locations and initial scene in the game and its on-screen help. "
                 "The player's requested game rules and controls take precedence.\n")
    if not source and any(probe["expr"] == "p800.moveRight" for probe in probes):
        task += "The movement check reads state.player.x.\n"
    if layout:
        sprite_sheets = []
        for index, sheet in enumerate(layout):
            width, height = sheet["cell_w"], sheet["cell_h"]
            sprite_sheets.append({
                "file": sheet["file"],
                "handle": f"jmr:spr:{index}",
                "crops": {name: [frame * width, 0, width, height]
                          for frame, name in enumerate(sheet["names"])},
            })
        task += (
            f"Packed sprite sheets: {json.dumps(sprite_sheets)}\n"
            "Each sheet needs its own Image with the listed literal handle. "
            "Draw each named sprite using its sheet and the listed source rectangle "
            "in x, y, width, height order. The packer already knows the filenames. "
            "Draw using the supplied dimensions without checking browser image properties "
            "such as complete or naturalWidth.\n"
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
    draft = None
    attempt = 0
    attempts_available = agent.max_iters
    player_notes = []
    gameplay_repair_used = False
    while attempt < attempts_available:
        attempt += 1
        yield AgentEvent("phase", f"P800 build {attempt}/{attempts_available}")
        instructions = board_rules
        hints = game_reference(guide, "\n".join((game_request, plan, draft or source or "", source_diagnostic)))
        if hints:
            instructions += "\n" + hints
        prompt = task
        if draft is not None:
            prompt += "\nUnpublished draft including the matched edits from your reply:\n" + draft
        elif source:
            prompt += "\nCurrent HTML:\n" + source
        else:
            if recipe:
                instructions += "\nReusable example to adapt: " + recipe["example"]
            instructions += "\n\nStarter:\n" + starter
        if source_diagnostic:
            prompt += "\nCurrent file failed:\n" + source_diagnostic
        if reply_diagnostic:
            prompt += "\nPrevious reply could not be used:\n" + reply_diagnostic
        if player_notes:
            prompt += "\nPlayer feedback, in order received:\n" + "\n".join(player_notes)
        if source or draft is not None:
            prompt += (
                "\nReturn the edits in <patch> blocks. Copy SEARCH text exactly from the current HTML.\n"
                "<patch>\n<<<<<<< SEARCH\nold lines\n=======\nnew lines\n>>>>>>> REPLACE\n</patch>"
            )
        else:
            prompt += "\nReturn the complete playable HTML. Begin with <html_file> and end with </html_file>."
        yield AgentEvent("activity", "streaming", {"role": "coder", "label": f"P800 build {attempt}"})
        warnings = plan_warnings.copy()
        wrote_source = False
        failure_preview = None
        last_preview = getattr(agent, "_p800_published_preview", None) or preview_path(path)
        review = {"preview": "previous" if last_preview.is_file() else "unavailable",
                  "board": "not_checked", "exported": False,
                  "passed": 0, "unconfirmed": 0, "unusable": 0}
        failed_actions = []

        def record_check(event):
            agent._trace(event)
            kind = event["kind"]
            if kind == "p800_board_check":
                review["board"] = event["model_status"]
            elif kind == "p800_browser_ready":
                review["preview"] = "ready"
            elif kind == "p800_board_export":
                review["exported"] = True
            elif kind == "p800_frame":
                review.setdefault("frames", []).append({"label": event["label"], "path": event["path"]})
            elif kind == "p800_player_check":
                outcome = "unusable" if event.get("error") else "passed" if event["passed"] else "unconfirmed"
                review[outcome] += 1
                if outcome == "unconfirmed" and player_action(event["probe"]):
                    failed_actions.append(event["probe"]["name"])
        try:
            # Try a focused edit before escalating a repeated failure to reasoning.
            needs_reasoning = attempt > 2 or (attempt > 1 and bool(player_notes))
            if not partial:
                reply = await ask(prompt, instructions, stream=True, stage="p800_build", retry=needs_reasoning)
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
                more = await ask(resume, instructions, stream=True, stage="p800_continue", retry=needs_reasoning)
                reply = join_continuation(partial, more)
                partial = unfinished_document(reply)

            yield agent._activity_idle_event()
            try:
                source = candidate(reply, draft if draft is not None else source)
            except UnmatchedModelEdits as exc:
                draft = exc.draft
                raise
            draft = None
            path.write_text(source)
            wrote_source = True
            reply_diagnostic = ""
            source_diagnostic = ""
            agent._current_file = source
            agent._save_snapshot(source)
            yield AgentEvent("code", str(path), {"size": len(source.encode())})
            yield AgentEvent("activity", "testing", {"role": "coder", "label": "Checking P800 build and controls"})
            warnings.extend(await validate(path, stem, probes, root, sheet_names, browser=agent.browser, observe=record_check,
                                           public_folder=getattr(agent, "_p800_public_folder", None)))
            errors = []
        except (ValueError, TimeoutError) as exc:
            diagnostic = f"P800 check: {str(exc) or 'timed out'}"
            failure_preview = getattr(exc, "preview", None)
            review["failure"] = getattr(exc, "stage", "browser") if wrote_source else "reply"
            if review["failure"] == "board":
                review["board"] = "rejected"
            if wrote_source:
                source_diagnostic = diagnostic
            else:
                reply_diagnostic = diagnostic
            errors = [msg for msg in (source_diagnostic, reply_diagnostic) if msg]
        yield agent._activity_idle_event()
        report = {"ok": not errors, "errors": errors, "soft_warnings": warnings,
                  "iteration": attempt, "p800_review": review}
        if failure_preview:
            review["preview"] = "draft"
            report["failed_preview"] = str(failure_preview)
            agent._p800_published_preview = failure_preview
        agent._last_test_report = report
        agent._trace({"kind": "p800_validation", **report})
        yield AgentEvent(
            "test",
            "\n".join(errors or warnings) or "KU5P compile/model and native Chrome probes passed.",
            report,
        )
        if failure_preview:
            yield AgentEvent("info", f"Chrome-only preview of failed build: {failure_preview} (use /open).")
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
                player_notes.extend(notes)
                attempts_available = max(attempts_available, attempt + 1)
                continue
        if not errors:
            if (not agent._step_mode and not agent._user_force_done and not gameplay_repair_used
                    and attempt < attempts_available and failed_actions):
                gameplay_repair_used = True
                source_diagnostic = (
                    "The browser replayed these player actions and did not observe the expected results:\n"
                    + "\n".join(f"- {name}" for name in failed_actions)
                    + "\nFix the observable behavior. Preserve working controls and gameplay."
                )
                agent._trace({"kind": "p800_auto_gameplay_repair", "iteration": attempt,
                              "checks": failed_actions})
                yield AgentEvent("info", "Auto is sending failed player checks back to the coder for one repair.")
                continue
            if not warnings:
                agent._save_best(source)
            label = "P800 preview with warnings" if warnings else "P800 preview"
            preview = preview_path(path)
            directory = getattr(agent, "_p800_public_folder", None)
            unverified = any(w.startswith("KU5P startup unverified:") for w in warnings)
            if directory is not None:
                suffix = "-preview-only" if unverified and any(directory.glob("*.HTML")) else ""
                preview = directory.parent / (directory.name + suffix + ".p800.html")
            agent._p800_published_preview = preview
            message = f"{label}: {preview}"
            if unverified:
                message += "\nChrome preview only for this build. KU5P startup still needs full verification."
            else:
                directory = directory or path.parent / "for_storage"
                message += f"\nFiles to copy to storage: {directory}"
            yield AgentEvent("done", message)
            return
    yield AgentEvent("error", "P800 reached its iteration count. " + "\n".join(errors))

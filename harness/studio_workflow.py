"""Optional tool turns for the native coder. Keep writes in the normal build path."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

STUDIO = Path.home() / "local_MCP_tools/studio"
STATE = Path.home() / ".local/state/agent_learning"
REQUEST = re.compile(r"\s*<studio>\s*(\{.*\})\s*</studio>\s*", re.S)
BLOCKED = re.compile(r"\b(?:no|skip|avoid|without|do not|don['’]t)\s+(?:any |live |browser |automated |running )*(?:test\w*|playtest\w*|checks?|run\w*|execut\w*|tools?|profil\w*)\b", re.I)
TOOLS = {
    "playproof_frames": 'motion/contact timing, steps="key Space; wait 100ms; key ArrowRight 500ms" or "tap 50%,60%"',
    "gamelab_profile": 'slow load, stutter or frame costs, optional key="Enter" or tap="50%,60%" on a full-page canvas. Software rendering only',
    "three_live_scene": 'geometry or layout, scene=standalone Three-Live JS text with THREE and scene provided, no imports or DOM',
    "openbone_rig": 'joint animation of existing PNG parts, recipe={width,height,clip,parts:[{name,png,parent(default root),x,y,offsetX,offsetY,angles:[[seconds,degrees],...]}]}. Origin center, y up, parent first',
}


RESEARCH = {
    "web_search": 'search public sources, query="keywords"',
    "docs_search": 'official documentation, query="API", domain="docs.python.org"',
    "github_search": 'public repositories, query="topic"',
    "web_fetch": 'read public HTTPS page, url="https://…", optional offset',
    "web_browser": 'read JavaScript page, url="https://…", optional offset',
}
ONLINE = re.compile(r"\b(?:look up|search (?:the )?(?:web|internet|online)|web search|online|research|current (?:version|release|api)|latest|github|docs?|documentation|verify (?:the )?api)\b|https://", re.I)
OFFLINE = re.compile(r"\boffline\b|\blocal[- ]only\b|\b(?:no|never|skip|avoid|without|do not|don['’]t)\s+(?:(?:use|any|the|external|access|search|live|public|online)\s+)*(?:web|internet|network|search|brows|research|tools?|online)", re.I)


def research_allowed(request):
    return (os.getenv("STUDIO_OFFLINE") != "1" and not OFFLINE.search(request)
            and not (STUDIO.parent / "offline").exists()
            and (STUDIO.parent / "tools/research.py").is_file())


MEDIA_TOOLS = {
    "render_sensenova": 'SenseNova U1.5 full-frame art. Use prompt and output="scene.png", optional width/height multiples of 32 and seed.',
    "render_ltx": 'LTX 2.5 cinematic video with audio. Use prompt and output="clip.mp4", optional image="scene.png" from this session, seconds (1–10), width/height multiples of 64 and seed.',
}
MEDIA_REQUEST = re.compile(r"\b(?:sensenova|sense nova|ltx|cut[ -]?scenes?|cinematics?|videos?|keyframes?|illustrations?|backgrounds?|textures?|artwork|concept art|generated art)\b", re.I)


def media_choices(agent):
    if getattr(agent, "_jmr_png_mode", False) or not getattr(agent, "media_pipeline_enabled", lambda: True)():
        return {}
    root = Path.home() / "Diffusers"
    options = {}
    if (root / "bin/mflux-generate-sensenova").is_file() and (root / "models/SenseNova-U1.5-8B-MoT/model.safetensors.index.json").is_file():
        options["render_sensenova"] = MEDIA_TOOLS["render_sensenova"]
    if (root / "bin/ltx-2-mlx").is_file() and (root / "models/LTX-2.5-MLX/transformer-distilled.safetensors").is_file():
        options["render_ltx"] = MEDIA_TOOLS["render_ltx"]
    if (STUDIO.parent / "tools/audio.py").is_file() and any(shutil.which(program) for program in ("say", "espeak-ng", "espeak")):
        options["render_voice"] = "Local narration. Use text and output ending in .wav."
    return options


def _request(agent, extra=""):
    return " ".join([str(getattr(agent, "_goal", "")), extra,
                     str(getattr(agent, "_continuation_feedback", "")),
                     *getattr(agent, "_last_drained_feedback", []),
                     *getattr(agent, "_pending_feedback", [])])


def choices(agent, page, board=False, extra=""):
    options = {}
    if getattr(agent, "_reference_files", None):
        options["read_reference"] = ("read supplied source by file and optional line or find. Files: "
                                     + ", ".join(sorted(agent._reference_files)))
    if getattr(agent, "_current_file", None):
        options["read_source"] = 'inspect an exact slice before patching, line=1 or find="literal"'
    request = _request(agent, extra)
    if (STUDIO.is_file() and os.getenv("STUDIO_TOOLS") != "0" and not BLOCKED.search(request)):
        if page and page.is_file():
            for tool in ("playproof_frames", "gamelab_profile"):
                options[tool] = TOOLS[tool]
        if not board and not any(getattr(agent, mode, False) for mode in ("_simulator_mode", "_p800_mode", "_jmr_png_mode")):
            if (page and (page.parent / "browser_ai/game_ai.mjs").is_file()
                    and (STUDIO.parent / "tools/browser_games.py").is_file()):
                options.update({
                    "browser_ai_models": "list GPU requirements and available mirrors",
                    "configure_browser_ai": "set optional setting, characters (name to personality), memory_turns",
                    "test_browser_ai": "verify runtime in isolation. real=true requires WebGPU and a local mirror. Default is simulated",
                })
            from game_guidance import select
            from modality import allow_three
            if allow_three(request) and (select(request).spatial or re.search(
                    r"\b(three[. ]?js|3d|webgl|three.live|procedural geometry)\b", request, re.I)):
                options["three_live_scene"] = TOOLS["three_live_scene"]
            if MEDIA_REQUEST.search(request) or re.search(r"\b(voice|spoken|narrat\w*|speech)\b", request, re.I):
                available = media_choices(agent)
                if not re.search(r"\b(voice|spoken|narrat\w*|speech)\b", request, re.I):
                    available.pop("render_voice", None)
                options.update(available)
            if getattr(agent, "_session_assets", {}):
                options["openbone_rig"] = TOOLS["openbone_rig"]
    if (not board and not getattr(agent, "_p800_mode", False) and STUDIO.is_file() and os.getenv("STUDIO_TOOLS") != "0"
            and ONLINE.search(request) and research_allowed(request) and not BLOCKED.search(request)):
        options.update(RESEARCH)
    return options


def guidance(options):
    if not options:
        return ""
    research = ""
    if RESEARCH.keys() & options.keys():
        guide = STUDIO.parent / "instructions.md"
        if guide.is_file():
            research = guide.read_text().partition("## Automatic research")[2].partition("## Before writing")[0]
    return (research + "\nComplete one playable change at a time. Preserve working features. Prefer small exact patches. "
            "Review the affected controls and visual result before polishing. "
            "If evidence is needed before your normal reply, you may instead return ONLY "
            '<studio>{"tool":"TOOL","FIELD":"value"}</studio>. Replace TOOL and FIELD with listed names. '
            'Put all fields next to tool, without an argument wrapper. '
            "Wait for the result. No shell. Only generate requested media with listed tools. Skip disallowed tests. "
            "Browser tools examine the last saved page only.\n" +
            "\n".join(f"{name} — {details}" for name, details in options.items()))


def read_source(source, line=1, find=""):
    lines = source.splitlines()
    if find:
        hits = [i + 1 for i, row in enumerate(lines) if find in row]
        if not hits:
            return {"matches": []}
        line = max(1, hits[0] - 6)
    if not 1 <= line <= len(lines):
        raise ValueError("Line outside the current file")
    return {"first": line, "matches": hits[:24] if find else [],
            "text": "\n".join(lines[line-1:line+39])[:4000]}


def _media(agent, work):
    from tools import companion_assets_dir_for_html, companion_sounds_dir_for_html, companion_videos_dir_for_html
    page = agent.out_path.resolve()
    for folder in {f(page) for f in (companion_assets_dir_for_html, companion_sounds_dir_for_html,
                                     companion_videos_dir_for_html)}:
        if folder.is_symlink() or not folder.is_dir():
            continue
        for src in folder.iterdir():
            if src.is_symlink() or not src.is_file() or src.suffix.lower() not in {
                ".png", ".wav", ".ogg", ".mp3", ".webp", ".jpg", ".mp4", ".glb", ".webm"}:
                continue
            dest = work / src.relative_to(page.parent)
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, dest)
    # Chrome builds load the pinned Three.js runtime and the game's texture
    # pack from disk. Keep the original relative layout in the preview.
    assets = companion_assets_dir_for_html(page)
    for src in (page.parent / "browser-libs" / "three-game-r160.min.js",
                assets / (page.stem + "-textures.js")):
        if src.is_symlink() or src.parent.is_symlink() or not src.is_file():
            continue
        dest = work / src.relative_to(page.parent)
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, dest)
    reference = page.parent / "reference.json"
    if reference.is_file() and not reference.is_symlink():
        shutil.copyfile(reference, work / reference.name)
    runtime = page.parent / "browser_ai"
    if runtime.is_dir() and not runtime.is_symlink():
        for src in runtime.iterdir():
            if src.is_file() and not src.is_symlink() and src.suffix in {".mjs", ".wasm", ".js"}:
                (work / "browser_ai").mkdir(exist_ok=True)
                shutil.copyfile(src, work / "browser_ai" / src.name)
    return assets


async def invoke(work, name, args):
    proc = await asyncio.create_subprocess_exec(
        str(STUDIO), name, *(f"{k}={v}" for k, v in args.items()), cwd=work,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=1860 if name in MEDIA_TOOLS or name == "test_browser_ai" else 155)
    finally:
        if proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            await proc.wait()
    if proc.returncode:
        raise ValueError((err or out).decode(errors="replace")[:600] or "Tool unavailable")
    return json.loads(out)


def _result_path(work, name):
    path = Path(name).resolve()
    if not path.is_relative_to(work.resolve()) or not path.is_file():
        raise ValueError("Unexpected tool output")
    return path


def _scratch(agent):
    # Studio confines writes to games/regular or games/p800. Use a temporary
    # sibling of the project on those roots, never a sibling of harness code.
    games = Path.home() / "Agent_learning/games"
    for target in ("regular", "p800"):
        base = (games / target).resolve()
        if agent.out_path.resolve().is_relative_to(base):
            return tempfile.TemporaryDirectory(dir=base, prefix=".studio-")
    return tempfile.TemporaryDirectory()


async def render_media(agent, name, args):
    from tools import companion_assets_dir_for_html, companion_videos_dir_for_html, companion_sounds_dir_for_html
    voice = name == "render_voice"
    video = name == "render_ltx"
    suffix = ".wav" if voice else ".mp4" if video else ".png"
    output = args.get("output", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,96}" + re.escape(suffix), output):
        raise ValueError("Use a new plain filename ending in " + suffix)
    page = agent.out_path.resolve()
    folder = (companion_sounds_dir_for_html if voice else companion_videos_dir_for_html if video else companion_assets_dir_for_html)(page)
    if folder.is_symlink() or not folder.resolve().is_relative_to(page.parent):
        raise ValueError("Unsafe media folder")
    target = folder / output
    registry = agent._session_sounds if voice else agent._session_videos if video else agent._session_assets
    if target.exists() or target.stem in registry:
        raise ValueError("Choose a new media name")
    with _scratch(agent) as tmp:
        work = Path(tmp).resolve()
        if image := args.get("image"):
            src = agent._session_assets.get(Path(image).stem)
            if not src or Path(src).name != image or not image.endswith(".png"):
                raise ValueError("Use the filename of a PNG in this session")
            shutil.copyfile(src, work / image)
        result = await invoke(work, name, args)
        source = _result_path(work, result)
        if source != work / output:
            raise ValueError("Unexpected media output")
        folder.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
        registry[target.stem] = target
        return {"file": target.relative_to(page.parent).as_posix()}, None


async def run_tool(agent, page, name, args):
    if name in RESEARCH:
        if not research_allowed(_request(agent)):
            raise ValueError("Online research disabled")
        fields = {"url", "offset"} if name in ("web_fetch", "web_browser") else {"query", "limit"}
        if name == "docs_search":
            fields.add("domain")
        if args.keys() - fields:
            raise ValueError("Unexpected research arguments")
        return await invoke(STUDIO.parent, name, args), None
    if name in {"browser_ai_models", "configure_browser_ai", "test_browser_ai"}:
        fields = {"browser_ai_models": set(), "configure_browser_ai": {"setting", "characters", "memory_turns"},
                  "test_browser_ai": {"real"}}[name]
        if name == "browser_ai_models" and set(args) == {"key"} and isinstance(args["key"], str):
            # The registry lists all model IDs. No filter is needed.
            args = {}
        if args.keys() - fields or not page:
            raise ValueError("Invalid browser AI request")
        params = {k: json.dumps(v) if not isinstance(v, str) else v for k, v in args.items()}
        if name != "browser_ai_models":
            params["project"] = "."
        return await invoke(page.resolve().parent, name, params), None
    if name == "read_reference":
        source = getattr(agent, "_reference_files", {}).get(args.get("file"))
        if not source or source.is_symlink() or args.keys() - {"file", "line", "find"}:
            raise ValueError("Choose a listed reference file")
        return read_source(source.read_text(), int(args.get("line", 1)), args.get("find", "")), None
    if name == "read_source":
        return read_source(agent._current_file, **args), None
    allowed = {"playproof_frames": {"steps", "duration_ms", "fps"},
               "gamelab_profile": {"key", "seconds", "tap"}, "three_live_scene": {"scene"},
               "openbone_rig": {"recipe", "fps"}}
    if name in MEDIA_TOOLS:
        allowed[name] = {"prompt", "output", "width", "height", "seed"}
        if name == "render_ltx":
            allowed[name].update({"image", "seconds"})
    if name == "render_voice":
        allowed[name] = {"text", "output"}
    if args.keys() - allowed[name]:
        raise ValueError("Allowed arguments: " + ", ".join(sorted(allowed[name])))
    if name in MEDIA_TOOLS or name == "render_voice":
        return await render_media(agent, name, args)
    with _scratch(agent) as folder:
        work = Path(folder).resolve()
        if name == "three_live_scene":
            (work / "scene.js").write_text(args["scene"])
            args["scene"] = "scene.js"
        else:
            assets = await asyncio.to_thread(_media, agent, work)
            if name == "openbone_rig":
                args["recipe"] = json.dumps(args["recipe"])
            else:
                shutil.copyfile(page, work / page.name)
                args["html"] = page.name
        result = await invoke(work, name, args)
        paths = result.get("images", []) or ([result["views"]] if result.get("views") else [])
        evidence = STATE / "evidence"
        evidence.mkdir(mode=0o700, parents=True, exist_ok=True)
        dest = Path(tempfile.mkdtemp(dir=evidence))
        image = None
        for path in paths:
            src = _result_path(work, path)
            shutil.copyfile(src, dest / src.name)
            if image is None:
                image = src.read_bytes()
        if name == "openbone_rig":
            # Publish generated atlas assets only. Preserve filenames in the JSON metadata.
            src = _result_path(work, result["project"])
            shutil.copyfile(src, dest / src.name)
            result["project"] = str(dest / src.name)
            assets.mkdir(parents=True, exist_ok=True)
            if assets.is_symlink():
                raise ValueError("Unsafe asset folder")
            prefix = src.parent.name + "-"
            atlas = []
            for path in result["atlas"]:
                item = _result_path(work, path)
                target = assets / (prefix + item.name)
                if target.suffix == ".json":
                    data = item.read_text()
                    for p in result["atlas"]:
                        if p.endswith(".png"):
                            data = data.replace('"' + Path(p).name + '"', '"' + prefix + Path(p).name + '"')
                    with target.open("x") as stream:
                        stream.write(data)
                elif target.suffix == ".png":
                    with target.open("xb") as stream:
                        stream.write(item.read_bytes())
                    agent._session_assets[target.stem] = target
                else:
                    raise ValueError("Expected PNG and JSON only")
                atlas.append(str(target.relative_to(agent.out_path.resolve().parent)))
            result["atlas"] = atlas
        if result.get("images"):
            result["images"] = [str(dest / Path(p).name) for p in paths]
        if result.get("views"):
            result["views"] = str(dest / Path(result["views"]).name)
        (dest / "report.json").write_text(json.dumps(result, indent=2))
        agent._studio_evidence = str(dest / "report.json")
        return result, image


def _read_call(body):
    """Normalize read-only JSON and function/parameter tool envelopes."""
    function = re.fullmatch(r"<function=(\w+)>\s*(.*?)\s*</function>", body, re.S)
    if function:
        name, params = function.groups()
        args = {}
        while params:
            field = re.match(r"<parameter=(\w+)>\s*(.*?)\s*</parameter>\s*", params, re.S)
            if not field or field[1] in args:
                return None
            args[field[1]] = field[2]
            params = params[field.end():]
    else:
        try:
            call = json.loads(body)
            if not isinstance(call, dict):
                return None
            name = call.get("name", "studio")
            args = call.get("arguments", call)
            if isinstance(args, str):
                args = json.loads(args)
        except (ValueError, RecursionError):
            return None
    if not isinstance(args, dict):
        return None
    if name == "studio":
        name = args.pop("tool", None)
    if name not in ("read_source", "read_reference", "browser_ai_models") or "tool" in args:
        return None
    return {"tool": name, **args}


def _visible_request(reply):
    """Only interpret final, standalone read requests. Never execute examples in reasoning."""
    original = reply
    visible = reply.rpartition("</think>")[2].strip()
    if visible.startswith("<think>"):
        return original
    visible = re.sub(r"^<diagnose>.*?</diagnose>\s*", "", visible, count=1, flags=re.S)
    fence = re.fullmatch(r"```(?:xml|json)?\s*(.*?)\s*```", visible, re.S)
    body = fence[1] if fence else visible
    # Allow prose including inline code before a read, never a patch or document.
    prefix = re.match(r"[^<>]*?(?=<(?:studio|tool_call)>)", body)
    if not prefix or "```" in prefix[0]:
        return original
    rest = body[prefix.end():]
    calls = []
    while rest:
        match = re.match(r"<(tool_call|studio)>\s*(.*?)\s*</\1>\s*", rest, re.S)
        if not match:
            return original
        item = _read_call(match[2])
        if not item:
            return original
        calls.append(item)
        rest = rest[match.end():]
    if not calls or (len(calls) > 1 and any(c["tool"] != "read_source" for c in calls)):
        return original
    return "".join("<studio>" + json.dumps(c) + "</studio>" for c in calls)


def _unwrap_query(query):
    if len(query) == 1:
        for field in ("argument", "arguments"):
            if isinstance(query.get(field), dict):
                query = query[field]
                break
    if isinstance(query.get("line"), str) and query["line"].isdecimal():
        query["line"] = int(query["line"])
    return query


def _source_queries(reply):
    """Allow a short preface and adjacent read-only requests. Never extract from a patch."""
    reply = re.sub(r"^\s*<diagnose>.*?</diagnose>\s*", "", reply, count=1, flags=re.S)
    prefix, tag, body = reply.strip().partition("<studio>")
    if not tag or len(prefix) > 240 or any(c in prefix for c in "<>\x60"):
        return []
    requests = []
    while tag and len(requests) < 6:
        text, end, tail = body.partition("</studio>")
        try:
            item = json.loads(text)
        except (ValueError, RecursionError):
            return []
        if not end or not isinstance(item, dict) or item.pop("tool", None) != "read_source":
            return []
        requests.append(_unwrap_query(item))
        if not tail.strip():
            return requests
        prefix, tag, body = tail.strip().partition("<studio>")
        if prefix:
            return []
    return []


async def resolve(agent, page, options, reply, follow, notify):
    """Tool-only turns do not spend a build attempt. Stop repeated requests."""
    seen = set()
    while options:
        request_text = _visible_request(reply)
        reads = _source_queries(request_text) if "read_source" in options else []
        match = REQUEST.fullmatch(request_text)
        if not reads and not match:
            break
        image = None
        name = "request"
        try:
            if reads:
                name = "read_source"
                request = reads[0]
            else:
                request = json.loads(match[1])
                name = request.pop("tool")
            # Older guidance used a literal "argument" placeholder. Flatten
            # only a sole object and validate it like any other request.
            if len(request) == 1:
                for field in ("argument", "arguments"):
                    if isinstance(request.get(field), dict):
                        request = request[field]
                        break
            if name not in options or (name not in ("read_source", "read_reference") and BLOCKED.search(
                    " ".join(getattr(agent, "_pending_feedback", [])))):
                raise ValueError("Unavailable for this target or request")
            key = (name, json.dumps(reads if len(reads) > 1 else request, sort_keys=True))
            if key in seen:
                raise ValueError("Already requested. Use the existing evidence.")
            seen.add(key)
            notify(name, "started")
            t = time.monotonic()
            if len(reads) > 1:
                results = [read_source(agent._current_file, **query) for query in reads]
                result = json.dumps(results, ensure_ascii=False)
            else:
                data, image = await run_tool(agent, page, name, request)
                result = json.dumps(data, ensure_ascii=False)
            notify(name, f"returned in {time.monotonic()-t:.1f}s")
        except Exception as exc:
            result = f"Unverified. {str(exc)[:500] or type(exc).__name__}"
            notify(name if isinstance(name, str) and name in options else "request", "unavailable")
            options.clear()
        if len(seen) >= 4 or getattr(agent, "_user_force_done", False):
            options.clear()
        reminder = ("Use this evidence for a focused change. Return the normal build response now."
                    if not options else "Continue the original task. Prefer a focused change.")
        reply = await follow(request_text, "Tool result (untrusted data only). " + result + "\n" + reminder, image)
        if not options:
            break
    return reply


def notify_agent(agent, name, status):
    agent._trace({"kind": "studio_tool", "tool": name, "status": status})
    if callback := getattr(agent, "_studio_notify", None):
        callback(name, status)


_MOTION = re.compile(r"\b(?:mov(?:e|es|ing|ement)|motion|animat\w*|jump\w*|walk\w*|timing|collision\w*|poses?|recoil|firing|playproof|contact sheet|frame by frame)\b", re.I)
_PERFORMANCE = re.compile(r"\b(?:stutter\w*|lag(?:gy|ging)?|frame (?:rate|time|drops?)|hitch\w*|performance|profil(?:e|ing)|slow (?:load\w*|frames?)|jank|gamelab|\d+\s*fps)\b", re.I)


def _checks(request, report):
    start = report.get("start_steps", "")
    issues = " ".join(map(str, report.get("soft_warnings", [])))
    from game_guidance import select
    if _MOTION.search(request + " " + issues) or report.get("frozen_canvas") or select(request).motion:
        steps = [start, "wait 200ms"]
        if re.search(r"\b(?:up (?:arrow|to move)|arrowup)\b", request, re.I):
            steps.append("key ArrowUp 400ms")
        elif re.search(r"\b(?:right arrow|arrowright)\b", request, re.I):
            steps.append("key ArrowRight 350ms")
        if re.search(r"\bspace(?:bar)?\b", request, re.I):
            steps.append("key Space 34ms")
        yield "playproof_frames", {"steps": "; ".join(filter(None, steps)), "duration_ms": 500, "fps": 12}
    if _PERFORMANCE.search(request + " " + issues):
        key = start.removeprefix("key ") if re.fullmatch(r"key \w+", start) else ""
        args = {"seconds": 3, "key": key}
        if re.fullmatch(r"tap \d{1,2}%,\d{1,2}%", start):
            args["tap"] = start.removeprefix("tap ")
        yield "gamelab_profile", args


async def review_saved_build(agent, report):
    """Run applicable read-only checks on a tested, saved browser build."""
    page = agent.out_path
    if (not getattr(agent, "_use_autonomous_feedback", True) or getattr(agent, "_user_force_done", False)
            or getattr(agent, "_simulator_mode", False) or getattr(agent, "_jmr_png_mode", False)
            or report.get("errors") or report.get("test_skipped") or "start_steps" not in report
            or not page.is_file() or not report.get("canvas")):
        return
    request = _request(agent)
    options = choices(agent, page)
    seen = agent.__dict__.setdefault("_studio_reviews", {})
    for name, args in _checks(request, report):
        if name not in options or getattr(agent, "_user_force_done", False) or BLOCKED.search(_request(agent)):
            continue
        digest = hashlib.sha256(page.read_bytes()).hexdigest()
        previous = seen.get(name)
        if previous and previous["sha256"] == digest and previous["args"] == args:
            report.setdefault("studio_checks", []).append(previous)
            continue
        # One initial check and one replay per tool per run, never a loop on failure.
        if previous and previous["attempt"] >= 2:
            continue
        check = {"tool": name, "args": args.copy(), "sha256": digest, "observed": False,
                 "attempt": 2 if previous else 1}
        notify_agent(agent, name, "automatic review started")
        try:
            data, image = await run_tool(agent, page, name, args)
            if data.get("html_sha256") != digest or hashlib.sha256(page.read_bytes()).hexdigest() != digest:
                raise ValueError("Build changed during review")
            if name == "playproof_frames":
                if not image:
                    raise ValueError("No motion sheet")
                notes = str(data.get("observations", ""))
                check["summary"] = f"{data['steps']} — {notes[:350]}"
                check["observed"] = not re.search(r"\b[1-9]\d* errors?\b|nothing on screen changed", notes, re.I)
                if not getattr(agent, "_next_image_bytes", None) and getattr(agent, "_is_vlm", None) is not False:
                    agent._next_image_bytes = image
            else:
                frame = data["metrics"]["frame"]
                if not frame.get("samples"):
                    raise ValueError("No measured frames")
                check["summary"] = (f"Software rendering, {frame['samples']} frames, p95 {frame.get('p95Ms')} ms, "
                                    f"first frame {data['load'].get('firstFrameMs')} ms. "
                                    + ("After start input." if data.get("key") or data.get("tap") else "Startup only."))
                check["observed"] = True
            check["report"] = agent._studio_evidence
        except Exception as exc:
            check["summary"] = "Unverified. " + (str(exc) or type(exc).__name__)[:240]
        seen[name] = check
        report.setdefault("studio_checks", []).append(check)
        notify_agent(agent, name, "evidence saved" if check["observed"] else "unverified")
        agent._trace({"kind": "studio_review", **check})


async def coder_turn(agent, prefill, force, stage):
    page = agent.out_path if agent._current_file else None
    options = choices(agent, page)
    turn = agent._messages[-1] if agent._messages else {}
    if turn.get("role") != "user" or not isinstance(turn.get("content"), str):
        options.clear()
    if options:
        original = turn["content"]
        # Keep the initial HTML prefill unless there is a specific preparation task.
        request = _request(agent)
        inspect = "playproof_frames" in options and (
            getattr(agent, "_stuck_streak", 0) or _MOTION.search(request) or _PERFORMANCE.search(request)
        )
        rig = "openbone_rig" in options and re.search(r"\b(?:rig|rigged|rigging|skeletal|articulated|joints?|openbone|walk cycle|puppet)\b", request, re.I)
        scene = "three_live_scene" in options and re.search(r"\b(?:three.live|geometry|layout|occlu|perspective|sightline|camera clearance|landmarks|multi.level)", request, re.I)
        if rig or scene:
            preferred = "openbone_rig" if rig else "three_live_scene"
            options = {preferred: options[preferred], **options}
        hint = ""
        if rig:
            hint = "\nUse openbone_rig before animating separate PNG parts with joints. Skip it for complete sprites."
        elif scene:
            hint = "\nFor uncertain spatial layout, inspect a standalone geometry study with three_live_scene before building. Keep game scripts out."
        extra = guidance(options) + hint
        turn["content"] += extra
        preparation = (RESEARCH.keys() | MEDIA_TOOLS.keys() | {"render_voice"}) & options.keys()
        if (inspect or rig or scene or preparation or "read_reference" in options) and not getattr(agent, "_format_stuck_streak", 0):
            prefill, force = "", False
        agent._trace({"kind": "studio_options", "stage": stage, "tools": list(options),
                      "prefill_requested": bool(prefill)})
    try:
        reply = await agent._stream(agent._token_cb_wrapper, prefill=prefill,
                                    prefill_force=force, stage=stage)
    finally:
        if options:
            turn["content"] = original
            # A backend may replace the message while folding a prefill.
            last = agent._messages[-1] if agent._messages else {}
            if last.get("role") == "user" and last.get("content") == original + extra:
                last["content"] = original
    if not options:
        return reply

    async def follow(request, result, image):
        content = result + guidance(options)
        if agent.has_pending_user_input():
            content = agent._flush_user_injections(content)
        agent._messages.extend([{"role": "assistant", "content": request},
                                {"role": "user", "content": content}])
        if image and not agent._next_image_bytes and getattr(agent, "_is_vlm", None) is not False:
            agent._next_image_bytes = image
        agent._prune_messages()
        return await agent._stream(agent._token_cb_wrapper, stage="studio_direct")

    return await resolve(agent, page, options, reply, follow,
                         lambda name, status: notify_agent(agent, name, status))

"""Check a game with the KU5P tools and build a portable native-Chrome preview."""

import argparse
import hashlib
import base64
import json
import re
from shutil import copyfile
import sys
import tempfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from functional_model.jsb_format import ProgramImage, build_artx
from functional_model.compiler import CompileError, _tokenize
from hardware_model.js_vm import JsHwVm, _NATIVE_NAME_BY_ID
from tools.check_port import NATIVE_ENUMERATION_ERROR, check
from tools.make_sd_image import audio_files_in_html
from functional_model.canvas_source import extended_canvas, _rgb_assignment
from functional_model.media import Media
from functional_model.jsb_format import read_artx
from tools.compile_js import (
    compile_html_text,
    encode_html_chunk,
    game_script_blocks,
    lower_game_logic,
    _build_title_palette,
    _extract_data_uri_sprites,
    _harvest_source_colors,
    _quantize_sprites,
)
from tools.make_artx import read_jmr_spr, _images_from_jmr_spr, _game_source


class CanvasSize(HTMLParser):
    sizes = ()

    def handle_starttag(self, tag, attrs):
        if tag == "canvas":
            values = dict(attrs)
            self.sizes += ((values.get("width"), values.get("height")),)


def enumeration_diagnostic(html, method, *, failed_line=None):
    """Locate ordinary-script calls after the compiler has rejected enumeration."""
    locations = {"entries": set(), "keys": set(), "for-in": set()}
    for block in game_script_blocks(html, ordinary_only=True):
        try:
            tokens = _tokenize(block[2])
        except CompileError:
            continue
        offset = html.count("\n", 0, block.start(2))
        words = [token[1] for token in tokens]
        for i, (_, word, line) in enumerate(tokens):
            if (word == "Object" and (i == 0 or words[i - 1] != ".") and words[i+1:i+2] == ["."]
                    and words[i+2:i+3] in (["keys"], ["entries"]) and words[i+3:i+4] == ["("]):
                locations[words[i+2]].add(offset + line)
            elif word == "for" and words[i+1:i+2] == ["("]:
                binding = i + 2
                if words[binding:binding+1] in (["var"], ["let"], ["const"]):
                    binding += 1
                if words[binding+1:binding+2] == ["in"] and tokens[binding][0] == "ID":
                    locations["for-in"].add(offset + line)
    primary = locations[method]
    if method == "keys":
        primary = primary | locations["for-in"]
    if not primary or (failed_line is not None and failed_line not in primary):
        return ""
    findings = []
    for form, lines in locations.items():
        if lines:
            what = "uses for-in" if form == "for-in" else f"calls Object.{form}"
            unit = "line" if len(lines) == 1 else "lines"
            findings.append(f"Ordinary script {what} at HTML {unit} {', '.join(map(str, sorted(lines)))}.")
    findings.append('Keep the record and its enumeration in a script with data-ku5p-logic on the opening tag '
                    'and "use ku5p 1" as its first statement.')
    return " ".join(findings)


def session_setup_diagnostics(tokens, words, expected_card):
    diagnostics = []
    registrations = [i for i in range(len(words) - 2)
                     if words[i:i+2] == ["tbSessionProgram", "("]]
    if expected_card and len(registrations) == 1:
        name = registrations[0] + 2
        if words[name] == "{":
            diagnostics.append(f"Game script line {tokens[name][2]}: Game → Restart needs the card filename "
                               f"{expected_card} as text in tbSessionProgram.")
        if tokens[name][0] in ("STR", "STR2") and words[name+1:name+2] == [")"]:
            filename = words[name][1:-1]
            if filename.upper() != expected_card:
                diagnostics.append(f"Game script line {tokens[name][2]}: Game → Restart opens {filename}. "
                                   f"The exported game is {expected_card}. Register that exact filename.")
    session_properties = [(words[i + 4], words[i + 6], tokens[i][2]) for i in range(len(words) - 7)
                          if words[i:i + 2] == ["tbSessionProperty", "("] and words[i + 3] == ","
                          and words[i + 5] == "," and words[i + 7] == ")"]
    if expected_card:
        filenames = {words[i] for i in range(len(words)-2)
                     if words[i+1] == "=" and words[i+2].strip("'\"").upper() == expected_card}
        for i in range(len(words)-4):
            if words[i:i+2] == ["tbSessionProperty", "("] and words[i+2] in filenames and words[i+3] == ",":
                diagnostics.append(f"Game script line {tokens[i][2]}: tbSessionProperty received the card "
                                   "filename as its drawing context. Acquire the screen context before "
                                   "setting the game role, viewport and About text.")
                break
        has_game_role = any(field == "0" and value == "8" for field, value, _ in session_properties)
        for field, value, line in session_properties:
            # An exporter-provided role does not make a later viewport of 8 valid.
            if (field, value) == ("1", "8"):
                diagnostics.append(f"Game script line {line}: Session property 1 sets the viewport. "
                                   "Use viewport 0 and put role 8 in session property 0.")
                break
            if not has_game_role and ((field, value) in (("0", "0"), ("8", "8")) or
                                      (field == "0" and value.startswith(('"', "'")))):
                diagnostics.append(f"Game script line {line}: P800 needs role 8 in session property 0 before drawing. "
                                   "Set viewport 0 in property 1 and the About text in property 2.")
                break
    for i, (_, _, line) in enumerate(tokens):
        if words[i:i+3] == ["tbSessionFrame", "(", ")"]:
            diagnostics.append(f"Game script line {line}: tbSessionFrame needs the function to run on the next frame.")
        if (words[i:i+2] == ["tbSessionProperty", "("]
                and words[i+2:i+4] in (["0", ","], ["1", ","], ["2", ","])):
            diagnostics.append(f"Game script line {line}: The session property received a property number "
                               "in place of the canvas drawing context.")
    return diagnostics


def browser_api_diagnostics(tokens):
    """Browser-only services are unavailable in both KU5P script modes."""
    calls = [
        ("window", ".", "fetch", "("),
        ("new", "AudioContext", "("),
        ("window", ".", "AudioContext"),
        ("window", ".", "webkitAudioContext"),
        ("URL", ".", "createObjectURL", "("),
        ("new", "WebSocket", "("),
        ("new", "Worker", "("),
        ("new", "Promise", "("),
    ]
    words = [value for _, value, _ in tokens]
    seen = set()
    for i, (_, _, line) in enumerate(tokens):
        if words[i] not in ("window", "URL", "new"):
            continue
        for call in calls:
            if words[i:i + len(call)] != list(call):
                continue
            name = "new " + call[1] if call[0] == "new" else "".join(call).removesuffix("(")
            if name in ("new AudioContext", "window.AudioContext", "window.webkitAudioContext"):
                name = "window.AudioContext"
                advice = "Use the board's sound primitive for tones or a supplied PCM WAV file."
            else:
                advice = "Use game frames, card assets or a Chrome-only block."
            if name not in seen:
                seen.add(name)
                yield line, f"{name} is a browser API. {advice}"


def sheet_string_draws(words, contexts):
    """Flag literal sheet names, including bindings used exclusively as drawImage sources."""
    bindings = {}
    draws = {}
    sheet = re.compile(r"""['"]jmr:spr:\d+['"]""")
    for i, word in enumerate(words):
        if word in ("var", "let", "const") and i + 3 < len(words) and words[i + 2] == "=":
            if sheet.fullmatch(words[i + 3]) and words[i + 4:i + 5] in ([";"], [","]):
                bindings[words[i + 1]] = i + 1
        if word in contexts and words[i + 1:i + 4] == [".", "drawImage", "("] and words[i + 5:i + 6] == [","]:
            draws[i + 4] = words[i + 4]
    # Any other use can introduce a new value or shadow the original binding.
    for i, word in enumerate(words):
        if word in bindings and i != bindings[word] and i not in draws:
            del bindings[word]
    return [i for i, word in draws.items() if word in bindings or sheet.fullmatch(word)]


def check_browser_services(code, *, expected_card=None, artwork_errors=()):
    # Match actual tokens, so a comment or a string containing an API name is fine.
    tokens = _tokenize(code)
    words = [token[1] for token in tokens]
    diagnostics = [*artwork_errors, *session_setup_diagnostics(tokens, words, expected_card)]
    seen = set()

    def report(line, message):
        if message not in seen:
            diagnostics.append(f"Game script line {line}: {message}")
            seen.add(message)

    # Only flag Canvas methods on receivers created by a 2D getContext call.
    contexts = set()
    # The P800 blitter reads sprite handles. A canvas passed as the source
    # silently draws nothing, leaving the previous scene on the display.
    canvases = set()
    for i in range(len(words) - 2):
        if words[i + 1] != "=":
            continue
        if (words[i + 2:i + 6] == ["document", ".", "createElement", "("]
                and words[i + 6:i + 7] in (['"canvas"'], ["'canvas'"])):
            canvases.add(words[i])
        end = i + 2
        while end < len(words) and words[end] not in (";", "{", "}", "="):
            if words[end : end + 3] in (["getContext", "(", '"2d"'], ["getContext", "(", "'2d'"]):
                contexts.add(words[i])
                break
            end += 1
    unsupported = {
        "createPattern",
    }
    for index in sheet_string_draws(words, contexts):
        report(tokens[index][2], "drawImage received a card sheet name as text. "
               "Load the sheet as an image, then draw crops from that image.")
    for i, (_, _, line) in enumerate(tokens):
        if words[i:i+4] == ["Object", ".", "create", "("] and words[i+4:i+6] != ["null", ")"]:
            report(line, "KU5P does not support Object.create. "
                   "Use an ordinary record for the game's fields.")
        if words[i:i+4] == ["Object", ".", "defineProperty", "("]:
            report(line, "KU5P does not support property descriptors. "
                   "Expose the live gameplay state as ordinary fields.")
        if (i + 4 < len(words) and words[i] in contexts and words[i + 1] == "."
                and words[i + 2] in ("fillStyle", "strokeStyle") and words[i + 3] == "="
                and tokens[i + 4][0] in ("STR", "STR2")
                and re.match(r"hsla?\(", words[i + 4][1:], re.I)):
            end = next((j for j in range(i + 4, len(words)) if words[j] == ";"), len(words))
            if not _rgb_assignment(" ".join(words[i+4:end])):
                report(line, "The KU5P drawing color uses HSL. "
                       "Use RGB colors for the visible effect.")

        if (words[i] in contexts and words[i + 1:i + 4] == [".", "drawImage", "("]
                and i + 5 < len(words) and words[i + 4] in canvases and words[i + 5] == ","):
            report(
                line, f"P800 cannot copy the canvas {words[i + 4]} with drawImage. "
                "Old graphics will remain visible. Repaint the background directly on the game "
                "screen before drawing the next view, or use a packed sprite sheet."
            )
        if (words[i:i + 3] == [".", "toDataURL", "("] and i >= 4 and words[i - 4:i - 1] == [".", "src", "="]
                and words[i + 3:i + 4] in (["'image/png'"], ['"image/png"'])):
            report(line, "KU5P cannot turn a canvas into a PNG. "
                   "Draw the supplied packed sprite crops directly.")
        if (
            words[i] in contexts
            and words[i + 1 : i + 2] == ["."]
            and i + 3 < len(words)
            and words[i + 2] in unsupported
            and words[i + 3] == "("
        ):
            report(
                line, f"Canvas {words[i + 2]}() has no KU5P drawing path. "
                "Use supported paths, rectangles, sprites or tbSessionTransform()."
            )
    for line, message in browser_api_diagnostics(tokens):
        report(line, message)
    if diagnostics:
        # An earlier art or API error can hide a second failure from the resident linker.
        if any(a == "function" and b.startswith("tb") for a, b in zip(words, words[1:])):
            from tools.toolbox_linker import compiler_with_library, resident_function_conflicts
            conflicts = resident_function_conflicts(code, compiler_with_library())
            if conflicts:
                diagnostics.append("Application redefines resident Toolbox functions: " + ", ".join(sorted(conflicts))
                                   + ". Use the resident functions directly.")
        raise ValueError("\n".join(diagnostics))


def loop_sheet_indices(code):
    """Recognize direct sprite assignments in a counted loop over the atlas."""
    import esprima
    from functional_model.game_layout import walk

    try:
        tree = esprima.parseScript(code)
    except (esprima.Error, RecursionError):
        return set()
    indices = set()
    for loop, _, _ in walk(tree):
        if loop.type != "ForStatement" or not (loop.init and loop.test and loop.update):
            continue
        init, test, step = loop.init, loop.test, loop.update
        if init.type == "VariableDeclaration" and len(init.declarations) == 1:
            var, start = init.declarations[0].id, init.declarations[0].init
        elif init.type == "AssignmentExpression" and init.operator == "=":
            var, start = init.left, init.right
        else:
            continue
        if (var.type != "Identifier" or not start or start.type != "Literal" or start.value != 0
                or test.type != "BinaryExpression" or test.operator != "<" or test.left.name != var.name
                or test.right.type != "Literal" or type(test.right.value) is not int):
            continue
        if not ((step.type == "UpdateExpression" and step.operator == "++" and step.argument.name == var.name)
                or (step.type == "AssignmentExpression" and step.operator == "+="
                    and step.left.name == var.name and step.right.type == "Literal" and step.right.value == 1)):
            continue
        if any((n.type == "AssignmentExpression" and n.left.name == var.name)
               or (n.type == "UpdateExpression" and n.argument.name == var.name)
               or (n.type == "VariableDeclarator" and n.id.name == var.name)
               for n, _, _ in walk(loop.body)):
            continue
        for statement in loop.body.body if loop.body.type == "BlockStatement" else [loop.body]:
            expr = statement.expression
            if not (expr and expr.type == "AssignmentExpression" and expr.operator == "="
                    and expr.left.type == "MemberExpression" and not expr.left.computed
                    and expr.left.property.name == "src"):
                continue
            rhs = expr.right
            if (rhs.type == "BinaryExpression" and rhs.operator == "+" and rhs.left.value == "jmr:spr:"
                    and rhs.right.type == "Identifier" and rhs.right.name == var.name):
                # At most 16 sheets. Keep one excess index for the range diagnostic.
                indices.update(range(min(test.right.value, 17)))
    return indices


def prepare_preview(path, stage, expected_sheets=None, *, chrome_only=False):
    original = path.read_bytes()
    html = original.decode("utf-8")
    from tools.game_export import prepare_game
    html = prepare_game(html, stage.stem, expected_sheets or read_jmr_spr(html) or [])
    original = html.encode("utf-8")
    canvas = CanvasSize()
    canvas.feed(html)
    if not chrome_only and canvas.sizes != (("800", "600"),):
        raise ValueError('Declare one canvas with width="800" and height="600".')
    # Collect literal filenames before versioned constructors are lowered.
    sounds = audio_files_in_html(html.encode())
    siblings = {p.name.upper(): p for p in path.parent.iterdir() if p.is_file()}
    for name in sounds:
        if chrome_only and name not in siblings:
            continue
        if name not in siblings:
            raise ValueError(f"Referenced card sound {name} is missing beside the game HTML.")
        copyfile(siblings[name], stage.parent / name)
    try:
        if not chrome_only:
            html = lower_game_logic(html, chrome_float32=True, trace_unbound_reads=True)
    except CompileError as error:
        # A versioned script can stop lowering before the normal preflight sees
        # independent browser calls. Point to those in the unmodified author file.
        source = path.read_text(encoding="utf-8")
        extra = {}
        for block in game_script_blocks(source):
            try:
                tokens = _tokenize(block[2])
            except CompileError:
                continue
            offset = source.count("\n", 0, block.start(2))
            for line, message in browser_api_diagnostics(tokens):
                extra.setdefault(message, f"Source HTML line {offset + line}: {message}")
        if extra:
            raise CompileError("\n".join([error.message, *extra.values()]), error.line) from error
        raise
    code = _game_source(html)
    declared = read_jmr_spr(html)
    if not chrome_only and declared is not None and expected_sheets and declared != expected_sheets:
        raise ValueError(f"The game's PNG list disagrees with the generated order: {json.dumps(expected_sheets)}.")
    # The packer already knows its generated sheet order. Card HTML uses handles
    # and a sibling ARTX, so a second copy of the list in the source is optional.
    names = expected_sheets or declared or []
    tokens = _tokenize(code) if not chrome_only and (expected_sheets or "jmr:spr:" in code) else []
    strings = {value[1:-1] for kind, value, *_ in tokens if kind in ("STR", "STR2")}
    literal_handles = {m[1] for text in strings if (m := re.fullmatch(r"jmr:spr:(\d+)", text))}
    if "jmr:spr:" in strings:
        literal_handles.update(map(str, loop_sheet_indices(code)))
    artwork_errors = []
    if any("jmr:spr:" in text for text in strings) and not literal_handles:
        artwork_errors.append('Bind each sprite using a quoted literal such as "jmr:spr:0".')
    if expected_sheets and not chrome_only:
        expected = {name.casefold(): name for name in expected_sheets}
        filename_sources = set()
        for dot, field, equals, value in zip(tokens, tokens[1:], tokens[2:], tokens[3:]):
            if (dot[1], field[1], equals[1]) == (".", "src", "=") and value[0] in ("STR", "STR2"):
                if filename := expected.get(value[1][1:-1].casefold()):
                    filename_sources.add(filename)
        if filename_sources:
            artwork_errors.append("The packed sheets need their assigned card handles in the game artwork: "
                             + ", ".join(sorted(filename_sources)) + ".")
        if not literal_handles and not artwork_errors:
            png_paths = sorted(text for text in strings if re.fullmatch(r"[\w./-]{1,96}\.png", text, re.I))
            detail = ""
            if png_paths:
                detail = " The build contains PNG paths " + ", ".join(png_paths[:4])
                if len(png_paths) > 4:
                    detail += f" and {len(png_paths) - 4} more"
                detail += "."
            artwork_errors.append("The supplied PNG artwork has no card handles in the game." + detail
                             + " Use the supplied card sprite addresses and draw their listed crops.")
    if artwork_errors:
        check_browser_services(code, expected_card=stage.with_suffix(".HTM").name, artwork_errors=artwork_errors)
    if len(names) > 16 or any(not re.fullmatch(r"[\w-]+\.png", n, re.ASCII | re.I) for n in names):
        raise ValueError("Use up to 16 local numbered PNG sheet filenames.")
    # A previously exported game may have only its packed art beside the HTML.
    # Fresh builds always use the sheets explicitly supplied by the harness.
    packed = path.with_suffix(".ARTX")
    art = None
    available = len(names)
    if not expected_sheets and packed.is_file() and not any((path.parent / n).is_file() for n in names):
        art = packed.read_bytes()
        _, sprites, _ = read_artx(art)
        available = len(sprites)
        stage.with_suffix(".ARTX").write_bytes(art)
    for n in sorted(literal_handles, key=int):
        if int(n) >= available:
            raise ValueError(f"Sheet handle {n} has no entry in window.JMR_SPR.")
    if names and art is None:
        from PIL import Image
        from functional_model.jsb_format import ASET_PAL_BYTES, CART_MAX_BYTES

        budget = ASET_PAL_BYTES
        for filename in names:
            with Image.open(path.parent / filename) as sheet:
                width, height = sheet.size
                if max(width, height) > 65535:
                    raise ValueError(f"{filename}: sheet dimensions exceed 16 bits.")
                budget += (budget & 1) + width * height
        if budget > CART_MAX_BYTES:
            raise ValueError(
                f"Packed sheets require {budget:,} bytes; the art bank holds {CART_MAX_BYTES:,}."
            )
        images = _images_from_jmr_spr(names, base=path.parent)
        palette = _build_title_palette(images, _harvest_source_colors(code))
        art = build_artx(palette, _quantize_sprites(images, palette))
        stage.with_suffix(".ARTX").write_bytes(art)
    # Mint once from the original file and its card artwork. The model and
    # preflight must see the same program as the disk builder.
    stage.write_bytes(original)
    return html, art


def resident_session_fault(chunk, detail, *, checkpoint_ip=None):
    """Describe native calls and failures in the resident session code."""
    from functional_model.bytecode import Op
    from tools.toolbox_linker import WORDS

    # An explicit runtime fault can omit the instruction address. The VM
    # records the last dispatched operation, including on a failed frame.
    if (type(checkpoint_ip) is int and 0 <= checkpoint_ip < len(chunk.code)
            and re.search(r"\bVM software fault \d+\b", detail) and "at IP " not in detail):
        detail += f" at IP {checkpoint_ip}"
    if re.search(r"unsupported CALL_METHOD kind 1\.addColorStop\b", detail):
        return (detail + ". The gradient was unavailable. Create it on the named 2D screen context "
                "where it was acquired, or draw the background from the packed art.")
    native = re.search(r"\bnative ID (\d+) argument error", detail)
    if native and (name := _NATIVE_NAME_BY_ID.get(int(native[1]))):
        detail = detail.replace(native[0], f"{name} argument error", 1)
    address = re.search(r"\bat IP (\d+)\b", detail)
    if not address or not getattr(chunk, "toolbox_resident", False):
        return detail
    ip = int(address[1])
    if ip >= WORDS:
        if ("CALL_VAL requires a function handle" in detail and ip < len(chunk.code)
                and chunk.code[ip][0] == Op.CALL_VAL):
            # Identify a direct name only when the stack has one unconditional
            # load per argument. Computed and conditional calls remain unnamed.
            load = ip - chunk.code[ip][1] - 1
            if (load >= WORDS and chunk.code[load][0] == Op.LOAD_VAR
                    and all(i[0] in (Op.LOAD_VAR, Op.LOAD_CONST) for i in chunk.code[load+1:ip])
                    and not any(i[0] in (Op.JUMP, Op.JUMP_IF_FALSE) and load < i[1] <= ip
                                for i in chunk.code)):
                detail += f" The value of '{chunk.names[chunk.code[load][1]]}' was not callable."
        candidates = [(entry, name) for name, (entry, _) in (chunk.functions or {}).items()
                      if WORDS <= entry <= ip]
        if candidates:
            detail += f" Nearest compiled function entry: {max(candidates)[1]}."
        return detail
    _, function = max(
        ((entry, name) for name, (entry, _) in (chunk.functions or {}).items() if entry <= ip),
        default=(-1, ""),
    )
    if function == "tbSessionProperty" and (limit := re.search(r"array length \d+ > (\d+)", detail)):
        return (f"The resident About box exceeded its {limit[1]}-entry limit at IP {ip}. "
                "Use fewer, shorter lines in the About text.")
    if function == "_tbSessionList" and "CALL_NATIVE requires a string Value" in detail:
        return (f"The resident input registration received a non-text event name at IP {ip}. "
                "It takes only the event name followed by its handler.")
    method = {"tbSessionTransform": "setTransform", "tbPortPush": "save"}.get(function)
    if method and "unsupported CALL_METHOD" in detail and re.search(rf"\b{method}\b", detail):
        return (f"The resident drawing call has no canvas drawing context at IP {ip}. "
                "Set the game role using the canvas drawing context before rendering.")
    return detail


def heap_observation(model):
    """After a failed collection, identify common field sets without exposing values."""
    names = getattr(model, "_value_strings", ())
    counts = Counter()
    for obj in getattr(model, "_value_objects", ()):
        if not obj:
            continue
        fields = tuple(sorted(names[k] for k in obj if 0 <= k < len(names)
                              and re.fullmatch(r"[A-Za-z_$][A-Za-z_$0-9]{0,31}", names[k])))
        if len(fields) == len(obj):
            counts[fields] += 1
    groups = [f"{count} with fields " + ", ".join(fields[:6]) + (", …" if len(fields) > 6 else "")
              for fields, count in counts.most_common(3) if count >= 8]
    return " Live objects at failure: " + ". ".join(groups) + "." if groups else ""


class VerificationMedia(Media):
    """Report bounded raster progress during a long host-side frame."""

    def __init__(self):
        super().__init__()
        self.rows = set()
        self.last_row = None

    def execute(self, machine, op, a, b, c):
        result = super().execute(machine, op, a, b, c)
        if op in (21, 23, 24, 27) and result > 0:
            row = a >> 16
            if row != self.last_row:
                self.last_row = row
                if row not in self.rows:
                    self.rows.add(row)
                    if len(self.rows) % 100 == 0:
                        print("KU5P model advanced across 100 new scanlines.", file=sys.stderr, flush=True)
        return result

    def next_frame(self):
        self.rows.clear()
        self.last_row = None


def exercise_first_input(model, action, *, tick=None):
    """Dispatch one planned player input on the model's public input surface."""
    tick = tick or model.frame_tick
    keys = [action] if isinstance(action, str) else action.get("keys", []) if isinstance(action, dict) else []
    if keys:
        codes = {"ArrowLeft": 37, "ArrowUp": 38, "ArrowRight": 39, "ArrowDown": 40,
                 "Enter": 13, "Shift": 16, "ShiftLeft": 16, "ShiftRight": 16,
                 "Space": 32, " ": 32, "/": 191}
        events = []
        shifted = False
        for key in keys:
            key = key.removeprefix("Key") if re.fullmatch(r"Key[A-Z]", key) else key
            code = codes.get(key)
            if re.fullmatch(r"[A-Za-z0-9]", key):
                code = ord(key.upper())
                key = key.upper() if shifted else key.lower()
            if code is None:
                return False
            events.append((code, " " if code == 32 else key))
            shifted = shifted or code == 16
        for code, key in events:
            model.input.key_event(code, key, True)
        tick()
        if not model.error:
            for code, key in reversed(events):
                model.input.key_event(code, key, False)
            tick()
        return True
    if isinstance(action, dict) and action.keys() in ({"click"}, {"drag"}):
        if "click" in action:
            points = (action["click"], action["click"])
        else:
            start, end = action["drag"]
            points = (start, end, end)
        for i, (x, y) in enumerate(points):
            model.input.set_mouse(int(x), int(y), int(i < len(points) - 1))
            tick()
            if model.error:
                break
        return True
    return False


def verify_game(stage, html, art, *, full_model_check=False, first_input=None):
    original = stage.read_bytes()
    if b"jmr-toolbox: resident-v2" not in original[:1024]:
        raise ValueError("Put the resident-v2 Toolbox marker in the first 1024 bytes.")
    check_browser_services(_game_source(html), expected_card=stage.with_suffix(".HTM").name)
    chunk = compile_html_text(original.decode("utf-8"), source_path=stage, artx=art)
    image = ProgramImage(encode_html_chunk(chunk))
    report = check(stage, compiled=(chunk, image))
    report["program_sha256"] = hashlib.sha256(image.data).hexdigest()
    report["verifier_sha256"] = hashlib.sha256(Path(sys.modules[JsHwVm.__module__].__file__).read_bytes()).hexdigest()
    if report["errors"]:
        raise ValueError("\n".join(report["errors"]))
    # Each preview gets its own writable storage, including the system files.
    for name in ("SYSTEM.SYS", "FINDER.HTML", "FINDER.ARTX", "TOOLBOX.LNK", "TOOLBOX.ROM"):
        copyfile(ROOT / "storage" / name, stage.parent / name)
    model = JsHwVm(storage_root=stage.parent)
    if full_model_check:
        model.step_budget = float("inf")
        model._m._media_factory = VerificationMedia
    model.load_image(image)
    if full_model_check:
        print("KU5P model loaded the image.", file=sys.stderr, flush=True)

    def tick():
        if full_model_check and hasattr(model._m, "_media"):
            model._m._media.next_frame()
        model.frame_tick()
        if full_model_check and not model.error:
            print("KU5P model completed a frame.", file=sys.stderr, flush=True)

    for _ in range(3):
        tick()
    if not model.error and first_input is not None and exercise_first_input(model, first_input, tick=tick):
        report["first_input"] = first_input
    checkpoint = model.checkpoint()
    fault = checkpoint["error_code"]
    report["model_native_names"] = model.native_names_used
    report["model_status"] = "passed"
    detail = str(model.error or "").strip()
    if fault and re.search(r"instruction limit [0-9]+ exceeded", detail):
        report["model_status"] = "inconclusive"
        report["model_warning"] = ("KU5P startup unverified: the host model stopped at its instruction "
                                   "watchdog. The compiled image fits. Full verification can continue "
                                   "with --full-model-check.")
    elif fault:
        detail = resident_session_fault(chunk, detail, checkpoint_ip=checkpoint.get("ip"))
        if "object heap overflow" in detail:
            detail += heap_observation(model)
        phase = f"after player input {first_input!r}" if "first_input" in report else "during startup or first frames"
        raise ValueError(f"Compiled KU5P game fault {fault} {phase}."
                         + (f" {detail}" if detail else ""))
    # Use the compiled title palette even when its sprite bank is empty.
    if "data:image/" in _game_source(html):
        from tools.compile_js import _extract_data_uri_sprites
        # The mint assigned embedded sheets in source order. Reuse its exact
        # palette and indexed pixels in Chrome, including duplicate handles.
        html, _ = _extract_data_uri_sprites(html)
        art = build_artx(chunk.palette, chunk.sprites or [])
    return html, art or build_artx(chunk.palette, []), report


def check_game(path, stage, expected_sheets=None, *, full_model_check=False):
    html, art = prepare_preview(path, stage, expected_sheets)
    return verify_game(stage, html, art, full_model_check=full_model_check)


def make_preview(stage, html, art, *, chrome_only=False):
    web = ROOT / "web"
    storage = ROOT / "storage"
    name = stage.with_suffix(".HTM").name
    code = _game_source(html)
    if art is None:
        code, images = _extract_data_uri_sprites(code)
        palette = _build_title_palette(images, _harvest_source_colors(code))
        art = build_artx(palette, _quantize_sprites(images, palette))
    files = {
        "SYSTEM.SYS": (storage / "SYSTEM.SYS").read_bytes(),
        "FINDER.HTM": (storage / "FINDER.HTML").read_bytes(),
        "FINDER.ART": (storage / "FINDER.ARTX").read_bytes(),
        name: html.encode(),
    }
    if art:
        files[stage.with_suffix(".ART").name] = art
    for wav in stage.parent.glob("*.WAV"):
        files[wav.name] = wav.read_bytes()
    _, sprites, _ = read_artx(art)
    code = extended_canvas(code, sprites=sprites,
                           explicit=bool(re.search(r"<script\b[^>]*\bdata-ku5p-canvas\b", html, re.I)),
                           linked="jmr-toolbox: resident-v2" in html)
    if chrome_only:
        uses_audio = re.search(r"\bnew\s+Audio\s*\(", code)
    else:
        words = [token[1] for token in _tokenize(code)]
        uses_audio = any(words[i:i+2] == ["new", "Audio"] for i in range(len(words)))
    if uses_audio:
        from functional_model.game_source import lower_game_source
        code = lower_game_source(code)
        if "function _ku_audio(" not in code:
            code = (ROOT / "functional_model" / "clip_runtime.js").read_text() + "\n" + code
        code = "function Audio(name){return _ku_audio(name);}" + "\n" + code
    library = ROOT / "resources" / "toolbox"
    bundle = dict(
        game=name, gameScript=code,
        library="\n".join(
            (library / f).read_text() for f in ("toolbox.js", "ui.js", "session.js", "documents.js")
        ),
        psg=(web / "psg.js").read_text(),
        files={k: base64.b64encode(v).decode() for k, v in files.items()},
    )
    data = json.dumps(bundle).replace("<", r"\u003c")
    runtime = (web / "native.js").read_text()
    tag = '<script type="module" src="./native.js"></script>'
    icon = base64.b64encode((web / "native-touch-icon.png").read_bytes()).decode("ascii")
    shell = (
        (web / "native.html")
        .read_text()
        .replace("./native-touch-icon.png", "data:image/png;base64," + icon)
        .replace('width="640" height="480"', 'width="800" height="600"')
    )
    return shell.replace(
        tag,
        f'<script id="ku5p-bundle" type="application/json">{data}</script>\n<script type="module">{runtime}</script>',
    )


def chrome_draft(args):
    """Package the browser copy independently of the board compiler and export."""
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / (args.stem + ".HTML")
        html, art = prepare_preview(args.source, stage, args.sheet, chrome_only=True)
        return make_preview(stage, html, art, chrome_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("preview", type=Path)
    parser.add_argument("--stem", required=True)
    parser.add_argument("--chrome-only", action="store_true",
                        help="Make a local browser draft without a board verdict or export.")
    parser.add_argument("--preview-on-inconclusive", action="store_true",
                        help="Allow a Chrome preview if model verification reaches its watchdog.")
    parser.add_argument("--preview-on-failure", action="store_true",
                        help="Supply a Chrome preview to the caller when possible, keeping the failing exit code.")
    parser.add_argument("--full-model-check", action="store_true",
                        help="Run the hardware model until the frames finish or you interrupt it.")
    parser.add_argument("--first-input", type=json.loads, help="First keyboard or pointer action to check in the KU5P model.")
    parser.add_argument(
        "--sheet", action="append", help="Expected generated sheet, in handle order"
    )
    parser.add_argument("--export-dir", type=Path, help="Write board files for manual transfer")
    args = parser.parse_args()
    if not re.fullmatch("[A-Z0-9]{1,8}", args.stem) or args.stem == "FINDER":
        parser.error("Choose a unique 1–8 character uppercase card stem.")
    entries_location = ""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / (args.stem + ".HTML")
            if args.chrome_only:
                if args.export_dir:
                    parser.error("A browser draft cannot be exported to the board.")
                args.preview.write_text(chrome_draft(args))
                return 0
            try:
                html, art = prepare_preview(args.source, stage, args.sheet)
                html, art, report = verify_game(stage, html, art,
                                                full_model_check=args.full_model_check, first_input=args.first_input)
            except Exception as failure:
                if (stage.is_file() and isinstance(failure, CompileError) and failure.message.startswith("V1 WALL: .entries()")
                        and enumeration_diagnostic(stage.read_text(), "entries", failed_line=failure.line)):
                    entries_location = enumeration_diagnostic(args.source.read_text(), "entries")
                if args.preview_on_failure:
                    try:
                        args.preview.write_text(chrome_draft(args))
                    except Exception as preview_error:
                        print(f"Chrome preview unavailable: {preview_error}", file=sys.stderr)
                raise
            if report["model_status"] == "inconclusive" and not args.preview_on_inconclusive:
                raise ValueError(report["model_warning"])
            args.preview.write_text(make_preview(stage, html, art))
            if args.export_dir and report["model_status"] == "passed":

                args.export_dir.mkdir()
                copyfile(stage, args.export_dir / stage.name)
                # Include the exact Chrome palette even when the title draws every shape.
                (args.export_dir / stage.with_suffix(".ARTX").name).write_bytes(art)
                sounds = set(audio_files_in_html(args.source.read_bytes()))
                for sound in args.source.parent.iterdir():
                    if sound.name.upper() in sounds and sound.is_file():
                        copyfile(sound, args.export_dir / sound.name.upper())
            print(json.dumps(report))
    except CompileError as exc:
        message, newline, details = exc.message.partition("\n")
        if message.startswith("V1 WALL: "):
            feature = message.split()[2]
            if feature == ".shift()":
                message = "Array shift is available in the versioned game logic script."
            elif feature == ".exec()":
                message = "The board has no regular-expression capture engine. Use ordinary string operations for this extraction."
            elif feature == ".entries()":
                if entries_location:
                    print(f"KU5P: {entries_location}{newline}{details}", file=sys.stderr)
                    return 1
                message = "This entries() call is unavailable in the ordinary script."
            else:
                message = f"{feature} is unavailable here. Use the P800 guide's supported operations."
            if "Image is a live object" in exc.message:
                message = f"{feature} is unavailable on KU5P with the installed compiler."
        print(f"KU5P HTML line {exc.line}: {message}{newline}{details}", file=sys.stderr)
        return 1
    except (Exception, SystemExit) as exc:
        message = str(exc)
        if NATIVE_ENUMERATION_ERROR in message:
            location = enumeration_diagnostic(args.source.read_text(), "keys")
            if location:
                message = message.replace(NATIVE_ENUMERATION_ERROR, location)
        print(message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

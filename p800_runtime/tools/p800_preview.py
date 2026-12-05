"""Check a game with the KU5P tools and build a portable native-Chrome preview."""

import argparse
import base64
import json
import re
from shutil import copyfile
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from functional_model.jsb_format import ProgramImage, build_artx
from functional_model.compiler import CompileError, _tokenize
from hardware_model.js_vm import JsHwVm
from tools.check_port import check
from tools.compile_js import (
    compile_html_text,
    encode_html_chunk,
    lower_game_logic,
    _build_title_palette,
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


def check_browser_services(code):
    # Match actual tokens, so a comment or a string containing an API name is fine.
    tokens = _tokenize(code)
    calls = [
        ("window", ".", "fetch", "("),
        ("new", "AudioContext", "("),
        ("new", "WebSocket", "("),
        ("new", "Worker", "("),
        ("new", "Promise", "("),
    ]
    words = [token[1] for token in tokens]
    # Only flag Canvas methods on receivers created by a 2D getContext call.
    contexts = set()
    for i in range(len(words) - 2):
        if words[i + 1] != "=":
            continue
        end = i + 2
        while end < len(words) and words[end] not in (";", "{", "}", "="):
            if words[end : end + 3] in (["getContext", "(", '"2d"'], ["getContext", "(", "'2d'"]):
                contexts.add(words[i])
                break
            end += 1
    unsupported = {
        "createRadialGradient",
        "createPattern",
    }
    for i, (_, _, line) in enumerate(tokens):
        if (
            words[i] in contexts
            and words[i + 1 : i + 2] == ["."]
            and i + 3 < len(words)
            and words[i + 2] in unsupported
            and words[i + 3] == "("
        ):
            raise ValueError(
                f"Game script line {line}: Canvas {words[i + 2]}() has no KU5P drawing path. "
                "Use supported paths, rectangles, sprites or tbSessionTransform()."
            )
        for call in calls:
            if words[i : i + len(call)] == list(call):
                raise ValueError(
                    f"Game script line {line}: {''.join(call[:-1])} is a browser API. "
                    "Use game frames, card assets or a Chrome-only block."
                )


def check_game(path, stage, expected_sheets=None):
    html = path.read_text()
    canvas = CanvasSize()
    canvas.feed(html)
    if canvas.sizes != (("800", "600"),):
        raise ValueError('Declare one canvas with width="800" and height="600".')
    if "jmr-toolbox: resident-v2" not in html.encode()[:1024].decode(errors="ignore"):
        raise ValueError("Put the resident-v2 Toolbox marker in the first 1024 bytes.")
    html = lower_game_logic(html)
    code = _game_source(html)
    check_browser_services(code)
    declared = read_jmr_spr(html)
    if declared is not None and expected_sheets and declared != expected_sheets:
        raise ValueError(f"The game's PNG list disagrees with the generated order: {json.dumps(expected_sheets)}.")
    # The packer already knows its generated sheet order. Card HTML uses handles
    # and a sibling ARTX, so a second copy of the list in the source is optional.
    names = expected_sheets or declared or []
    literal_handles = set(re.findall(r"""["']jmr:spr:(\d+)["']""", code))
    if "jmr:spr:" in code and not literal_handles:
        raise ValueError('Bind each sprite using a quoted literal such as "jmr:spr:0".')
    if len(names) > 16 or any(not re.fullmatch(r"[\w-]+\.png", n, re.ASCII | re.I) for n in names):
        raise ValueError("Use up to 16 local numbered PNG sheet filenames.")
    for n in literal_handles:
        if int(n) >= len(names):
            raise ValueError(f"Sheet handle {n} has no entry in window.JMR_SPR.")
    art = None
    if names:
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
    stage.write_text(html)
    report = check(stage)
    if report["errors"]:
        raise ValueError("\n".join(report["errors"]))
    chunk = compile_html_text(html, source_path=stage)
    # Each preview gets its own writable storage, including the system files.
    for system_file in (ROOT / "storage").iterdir():
        copyfile(system_file, stage.parent / system_file.name)
    model = JsHwVm(storage_root=stage.parent)
    model.load_image(ProgramImage(encode_html_chunk(chunk)))
    for _ in range(3):
        model.frame_tick()
    fault = model.checkpoint()["error_code"]
    if fault:
        detail = str(model.error or "").strip()
        raise ValueError(f"Compiled KU5P game fault {fault} during startup or first frames."
                         + (f" {detail}" if detail else ""))
    # Use the compiled title palette even when its sprite bank is empty.
    return html, art or build_artx(chunk.palette, []), report


def make_preview(stage, html, art):
    web = ROOT / "web"
    storage = ROOT / "storage"
    name = stage.with_suffix(".HTM").name
    files = {
        "SYSTEM.SYS": (storage / "SYSTEM.SYS").read_bytes(),
        "FINDER.HTM": (storage / "FINDER.HTML").read_bytes(),
        "FINDER.ART": (storage / "FINDER.ARTX").read_bytes(),
        name: html.encode(),
    }
    if art:
        files[stage.with_suffix(".ART").name] = art
    library = ROOT / "resources" / "toolbox"
    bundle = dict(
        game=name,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("preview", type=Path)
    parser.add_argument("--stem", required=True)
    parser.add_argument(
        "--sheet", action="append", help="Expected generated sheet, in handle order"
    )
    parser.add_argument("--export-dir", type=Path, help="Write board files for manual transfer")
    args = parser.parse_args()
    if not re.fullmatch("[A-Z0-9]{1,8}", args.stem) or args.stem == "FINDER":
        parser.error("Choose a unique 1–8 character uppercase card stem.")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / (args.stem + ".HTML")
            html, art, report = check_game(args.source, stage, args.sheet)
            args.preview.write_text(make_preview(stage, html, art))
            if args.export_dir:
                from tools.make_sd_image import audio_files_in_html

                args.export_dir.mkdir()
                copyfile(args.source, args.export_dir / stage.name)
                packed = stage.with_suffix(".ARTX")
                if packed.exists():
                    copyfile(packed, args.export_dir / packed.name)
                sounds = set(audio_files_in_html(args.source.read_bytes()))
                for sound in args.source.parent.iterdir():
                    if sound.name.upper() in sounds and sound.is_file():
                        copyfile(sound, args.export_dir / sound.name.upper())
            print(json.dumps(report))
    except CompileError as exc:
        message = exc.message
        if message.startswith("V1 WALL: "):
            feature = message.split()[2]
            message = f"{feature} is unavailable here. Use the P800 guide's supported operations."
            if "Image is a live object" in exc.message:
                message += " Draw the loaded sheet using its known cell dimensions."
        print(f"KU5P HTML line {exc.line}: {message}", file=sys.stderr)
        return 1
    except (Exception, SystemExit) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

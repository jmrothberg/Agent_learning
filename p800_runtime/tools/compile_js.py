#!/usr/bin/env python3
"""Compile storage/*.JS → .JSB (legacy smoke). HTML titles compile in memory
on RUN — this tool does not write a sidecar next to the HTML.
"""

from __future__ import annotations

import argparse
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from functional_model.jsb_format import encode_chunk, read_artx  # noqa: E402

STORAGE = ROOT / "storage"
VECTORS = ROOT / "vectors"

# Legacy fixed 8 (palette entries 0..7 stay frozen; monitor glass uses them).
_PAL8 = [
    (0, 0, 0),
    (255, 255, 255),
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (0, 255, 255),
    (255, 0, 255),
]


def _extract_data_uri_sprites(src: str):
    """Replace data:image/…;base64,… with jmr:spr:N; keep FULL-RES RGBA sheets.

    ARCHITECTURE (2026-08-13): the old path downscaled sheets (`w*h > 180000`)
    and quantized to 8 colors so pixels fit code BRAM — that trap is removed.
    Sheets stay full quality; they are quantized against the per-title
    256-entry palette (_quantize_sprites) and ride the ProgramImage ASET section into
    the external SRAM asset bank, never into code BRAM.
    """
    import base64
    from io import BytesIO

    images = []  # PIL RGBA images (None = undecodable → 1×1 blank)
    seen: dict = {}  # identical data URIs share one sprite handle (dedup)
    pat = re.compile(r"data:image/[a-zA-Z0-9+./;=,_-]+")

    def repl(m):
        uri = m.group(0)
        if "," not in uri:
            return uri
        header, b64 = uri.split(",", 1)
        if "base64" not in header.lower():
            return uri
        if uri in seen:
            return f"jmr:spr:{seen[uri]}"
        try:
            from PIL import Image as PILImage

            blob = base64.b64decode(b64)
            im = PILImage.open(BytesIO(blob)).convert("RGBA")
        except Exception:
            im = None
        n = len(images)
        images.append(im)
        seen[uri] = n
        return f"jmr:spr:{n}"

    return pat.sub(repl, src), images


def _resolve_artx_bytes(html: str, source_path=None, artx=None):
    """Find NAME.ARTX for a title whose HTML already has jmr:spr:N handles.

    Prefer caller-supplied bytes, then a sibling of source_path, then a
    storage/ HTML whose text matches (tests that compile_html_text(read_text())
    without a path). Card 8.3 truncates .ARTX → .ART; try both suffixes.
    """
    if artx is not None:
        return artx
    paths = []
    if source_path is not None:
        p = Path(source_path)
        paths.append(p.with_suffix(".ARTX"))
        paths.append(p.with_suffix(".ART"))
        paths.append(STORAGE / (p.stem + ".ARTX"))
        paths.append(STORAGE / (p.stem + ".ART"))
    for cand in paths:
        if cand.is_file():
            return cand.read_bytes()
    if not STORAGE.is_dir():
        return None
    html_len = len(html.encode("utf-8"))
    for hp in STORAGE.glob("*.HTML"):
        artx_path = hp.with_suffix(".ARTX")
        if not artx_path.is_file():
            continue
        try:
            if hp.stat().st_size != html_len:
                continue
            if hp.read_text(encoding="utf-8") == html:
                return artx_path.read_bytes()
        except OSError:
            continue
    return None


# String literals that might be CSS colors ('#fff', 'rgb(…)', 'orange', …)
_COLOR_TOKEN = re.compile(
    r"""['"](#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?(?:[0-9a-fA-F]{2})?"""
    r"""|rgba?\([^)'"]*\)|[a-zA-Z]{3,20})['"]"""
)


def _harvest_source_colors(src: str, cap: int = 120):
    """Exact fillStyle/strokeStyle colors from the JS source → palette seeds."""
    from functional_model.canvas_engine import parse_css_color

    out = []
    seen = set()
    for m in _COLOR_TOKEN.finditer(src):
        rgb = parse_css_color(m.group(1))
        if rgb and rgb not in seen:
            seen.add(rgb)
            out.append(rgb)
            if len(out) >= cap:
                break
    return out


def _build_title_palette(images, harvested):
    """256-entry title palette: 0..7 legacy fixed, then harvested source
    colors (exact fillStyle hits), then adaptive colors from the sheets."""
    pal = list(_PAL8)
    for rgb in harvested:
        if rgb not in pal and len(pal) < 256:
            pal.append(rgb)
    room = 256 - len(pal)
    if room > 0 and any(im is not None for im in images):
        from PIL import Image as PILImage

        samples = []
        for im in images:
            if im is None:
                continue
            w, h = im.size
            step = max(1, (w * h) // 65536)  # cap work per sheet
            for px in list(im.getdata())[::step]:
                r, g, b, a = px
                if a >= 16:
                    samples.append((r, g, b))
        if samples:
            strip = PILImage.new("RGB", (len(samples), 1))
            strip.putdata(samples)
            q = strip.quantize(colors=room)
            qp = q.getpalette()[: room * 3]
            for i in range(0, len(qp), 3):
                rgb = (qp[i], qp[i + 1], qp[i + 2])
                if rgb not in pal and len(pal) < 256:
                    pal.append(rgb)
    while len(pal) < 256:
        pal.append((0, 0, 0))
    return pal


def _quantize_sprites(images, pal):
    """RGBA sheets → full-res 8-bpp indices in the title palette; alpha<16 → 0.

    Quantizes against entries 1..255 (temp palette shifted by one) so opaque
    black maps to ink, never to transparent index 0. All Pillow C paths —
    no per-pixel Python loop over Donkey-size sheets.
    """
    from PIL import Image as PILImage

    pimg = PILImage.new("P", (1, 1))
    flat = []
    for r, g, b in pal[1:256]:
        flat.extend((r, g, b))
    pimg.putpalette(flat)
    out = []
    for im in images:
        if im is None:
            out.append((1, 1, b"\x00"))
            continue
        w, h = im.size
        q = im.convert("RGB").quantize(palette=pimg, dither=0)
        q = q.point(lambda i: i + 1 if i < 255 else 255)
        mask = im.getchannel("A").point(lambda a: 255 if a < 16 else 0)
        q.paste(0, mask=mask)
        out.append((w, h, q.tobytes()))
    return out


def compile_one(src_path: Path, out_dir: Path | None = None) -> Path:
    # exec32 retirement: standalone .JS sidecar builds are not a product
    # path (HTML compile-on-RUN only). Refuse rather than mint a .JSB /
    # invaders_jsb.hex nobody should boot.
    raise SystemExit(
        f"refusing {src_path.name}: .JS sidecar compiles are retired with "
        "exec32 — HTML titles compile on RUN (encode_html_chunk)"
    )


def _js_line_to_html(spans, js_line: int) -> int:
    """Map 1-based JS line in joined <script> bodies to HTML file line."""
    if js_line <= 0 or not spans:
        return js_line or 0
    remain = js_line
    for i, (h0, n) in enumerate(spans):
        if remain <= n:
            return h0 + remain - 1
        remain -= n
        if i + 1 < len(spans):
            # "\\n".join adds one line between scripts
            if remain == 1:
                return spans[i + 1][0]
            remain -= 1
    h0, n = spans[-1]
    return h0 + n - 1


def _stub_sound_calls(src: str) -> str:
    """Replace sound(...) with _stub(...) so minted .JSH has no nid 42.

    Used only by make_sd_image -soundoff (old bits that lack the native
    fault 5 on unknown nid). Default mint keeps sound() as CALL_NATIVE 42.
    Word-boundary + '(' so comments like "the sound native" stay put.
    """
    return re.sub(r"\bsound\s*\(", "_stub(", src)


_SCRIPT_BLOCK = re.compile(r'''(<script\b(?:[^>"']|"[^"]*"|'[^']*')*>)(.*?)</script\s*>''', re.I | re.S)


class _ScriptTag(HTMLParser):
    attrs = {}

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.attrs = dict(attrs)


def _script_attributes(block):
    script = _ScriptTag()
    script.feed(block[1])
    return script.attrs


def _versioned_logic(attrs):
    return "data-ku5p-logic" in attrs or (attrs.get("type") or "").lower() == "data-ku5p-logic"


def game_script_blocks(html, *, ordinary_only=False):
    """Yield code for the resident game, excluding HTML data and Chrome-only scripts."""
    for block in _SCRIPT_BLOCK.finditer(html):
        attrs = _script_attributes(block)
        if (attrs.get("data-host") or "").lower() == "chrome":
            continue
        if ordinary_only and _versioned_logic(attrs):
            continue
        kind = (attrs.get("type") or "").split(";", 1)[0].strip().lower()
        if kind not in ("application/json", "application/ld+json", "text/plain"):
            yield block


def _shared_buffer_reads(html):
    """Bridge read-only references from ordinary canvas scripts to managed typed buffers."""
    import esprima
    from functional_model.game_layout import walk
    from functional_model.game_source import CONSTRUCTOR, PACKED

    shared = set()
    ordinary = []
    getters = {}
    for block in game_script_blocks(html):
        attrs = _script_attributes(block)
        if "src" in attrs:
            continue
        if not _versioned_logic(attrs):
            ordinary.append(block)
            continue
        if not CONSTRUCTOR.search(block[2]):
            continue
        try:
            tree = esprima.parseScript(block[2])
        except (esprima.Error, RecursionError):
            continue
        globals_ = {d.id.name for stmt in tree.body if stmt.type == "VariableDeclaration"
                    and stmt.kind == "var" for d in stmt.declarations if d.id.type == "Identifier"}
        for node, parent, _ in walk(tree):
            if node.type != "NewExpression" or node.callee.name not in PACKED:
                continue
            target = (parent.id if parent.type == "VariableDeclarator" else
                      parent.left if parent.type == "AssignmentExpression" and parent.right is node else None)
            if target and target.name in globals_:
                shared.add(target.name)
        for fn in tree.body:
            if fn.type == "FunctionDeclaration" and not fn.params and len(fn.body.body) == 1:
                stmt = fn.body.body[0]
                if stmt.type == "ReturnStatement" and stmt.argument and stmt.argument.type == "Identifier":
                    getters[fn.id.name] = stmt.argument.name
    if not shared:
        return html
    # Permit a binding to an explicit getter, but reject ambiguous shadows or writes.
    reads = {name: [] for name in shared}
    declared, bound = set(), set()
    for block in ordinary:
        if not any(name in block[2] for name in shared):
            continue
        try:
            tree = esprima.parseScript(block[2], range=True)
        except (esprima.Error, RecursionError):
            return html
        for n,m,o in walk(tree):
            if n.type != "Identifier" or n.name not in reads:
                continue
            if m.type == "VariableDeclarator" and m.id is n and n.name not in declared:
                declared.add(n.name)
                if not m.init or m.init.type == "Literal" and m.init.value is None:
                    continue
            if (m.type == "AssignmentExpression" and m.left is n and m.operator == "="
                    and m.right.type == "CallExpression" and not m.right.arguments
                    and getters.get(m.right.callee.name) == n.name and not reads[n.name]):
                bound.add(n.name)
                continue
            if (m.type != "MemberExpression" or m.object is not n or o.callee is m
                    or (o.type == "AssignmentExpression" and o.left is m)
                    or o.type == "UpdateExpression" or o.operator == "delete"):
                del reads[n.name]
            elif m.computed:
                base = block.start(2)
                a,b = m.range
                x,y = m.property.range
                reads[n.name].extend([(base+a,base+x,"_ku_get("+n.name+",("), (base+y,base+b,"))")])
    for name in declared - bound:
        reads.pop(name, None)
    for start,end,replacement in sorted((edit for group in reads.values() for edit in group), reverse=True):
        html = html[:start] + replacement + html[end:]
    return html


def lower_game_logic(html, *, chrome_float32=False, trace_unbound_reads=False):
    """Prepare an explicitly marked versioned module in a mixed Canvas game."""
    from functional_model.compiler import CompileError
    from functional_model.modern_source import DIRECTIVE, lower_source

    def lower(match):
        attrs = _script_attributes(match)
        if (attrs.get("data-host") or "").lower() == "chrome" or "src" in attrs:
            return match[0]
        body = match[2]
        directive = DIRECTIVE.match(body)
        if not _versioned_logic(attrs):
            if not directive:
                return match[0]
            if "data-ku5p-canvas" in attrs:
                # An explicitly ordinary drawing block stays ordinary when the
                # combined scripts are compiled again. Preserve source positions.
                start = match.start(2) - match.start()
                end = start + directive.end()
                return match[0][:start] + re.sub(r"[^\r\n]", " ", directive[0]) + match[0][end:]
        if not directive:
            raise ValueError('Start data-ku5p-logic with "use ku5p 1";')
        try:
            lowered = lower_source(body, chrome_float32=chrome_float32, trace_unbound_reads=trace_unbound_reads)
        except CompileError as error:
            line = html.count("\n", 0, match.start(2)) + error.line if error.line else 0
            raise CompileError(error.message, line) from error
        return '<script>\n' + lowered + '\n</script>'

    result = _SCRIPT_BLOCK.sub(lower, html)
    if "function _ku_get(" in result and "function _ku_packedRead(" in result:
        bridged = _shared_buffer_reads(html)
        if bridged != html:
            result = _SCRIPT_BLOCK.sub(lower, bridged)
    return result


def _original_error_line(html, error):
    """Map an error after JS lowering to a unique token sequence in the input HTML."""
    from functional_model.compiler import _tokenize, CompileError
    anchor = getattr(error, "source_anchor", None)
    if not anchor:
        return None
    context, offset = anchor
    locations = []
    for script in game_script_blocks(html):
        try:
            tokens = _tokenize(script[2])
        except CompileError:
            continue
        words = [t[1] for t in tokens]
        for i, word in enumerate(words):
            if word == context[0] and words[i:i + len(context)] == context:
                locations.append(html.count("\n", 0, script.start(2)) + tokens[i + offset][2])
    return locations[0] if len(locations) == 1 else None


def compile_html_text(html: str, *, sound: bool = True, source_path=None, artx=None):
    """Compile-on-RUN: current HTML <script> → Chunk. CompileError.line is HTML line.

    sound=True (default): sound() is nid 42. sound=False: those calls
    become _stub (make_sd_image -soundoff). Chrome Web Audio stays out
    either way — data-host=chrome is never minted.

    Art: leftover data:image URIs still decode+quantize (un-migrated titles).
    If the source already has jmr:spr:N and no data URIs, sprites+palette
    come from NAME.ARTX — same bytes the host mint already quantized, so
    the emitted .JSH stays identical. Do not re-quantize that path.
    """
    from functional_model.compiler import CompileError, compile_source

    input_html = html
    html = lower_game_logic(html)
    marker="jmr-toolbox: resident-v2"
    if "jmr-toolbox: resident-v1" in html:
        raise CompileError("Relink this legacy resident-v1 client for the clean resident-v2 ROM",1)
    marker_at=html.find(marker)
    if marker_at>=0 and len(html[:marker_at+len(marker)].encode("utf-8"))>1024:
        raise CompileError("Put the resident Toolbox marker in the first 1024 bytes",html[:marker_at].count("\n")+1)
    spans = []
    bodies = []
    # data-host=chrome is a browser-only Web Audio player. Always skip it
    # on mint so AudioContext never lands in the .JSH. Card audio is the
    # sound() native (nid 42), default-on; -soundoff stubs those calls.
    for m in game_script_blocks(html):
        body = m.group(2)
        if not sound:
            body = _stub_sound_calls(body)
        h0 = html[: m.start(2)].count("\n") + 1
        bodies.append(body)
        spans.append((h0, body.count("\n") + 1))
    if not any(b.strip() for b in bodies):
        raise CompileError("NO SCRIPT IN HTML", 1)
    # ';' between <script> blocks — browsers end statements at script
    # boundaries; a bare "\n" join glued DONKEY's `rAF(update)` to the next
    # script's `(function(){...})()` as a call chain (ASI hazard).
    src = ";\n".join(bodies)
    # The native preview has a browser global. The board needs an actual
    # record when a client publishes live state on window, before its first use.
    if re.search(r"\bwindow\s*\.\s*state\s*=(?!=)", src):
        from functional_model.compiler import _tokenize
        words = [t[1] for t in _tokenize(src)]
        if (any(words[i:i+4] == ["window", ".", "state", "="] for i in range(len(words)-3))
                and not any(words[i:i+2] in (["var", "window"], ["let", "window"],
                                              ["const", "window"], ["window", "="])
                            for i in range(len(words)-1))):
            src = "var window={};" + src
    has_uri = "data:image/" in src
    has_handle = "jmr:spr:" in src
    if has_handle and not has_uri:
        # Migrated title: pixels already live in NAME.ARTX (no PNG decode).
        blob = _resolve_artx_bytes(html, source_path=source_path, artx=artx)
        if blob is None:
            raise CompileError(
                "NO ARTX FOR jmr:spr HANDLES — run tools/make_artx.py", 1
            )
        palette, sprites, _payload = read_artx(blob)
    else:
        src, images = _extract_data_uri_sprites(src)
        color_source=src
        if "jmr-toolbox: resident-v2" in html:
            from tools.toolbox_linker import library_source
            color_source=library_source()+"\n"+src
        harvested = _harvest_source_colors(color_source)
        # Reserve intermediate colors for new gradient/alpha titles before image
        # quantization. A supplied ARTX keeps the artist's complete palette.
        if "data-ku5p-canvas" in html or "createLinearGradient" in src or "createRadialGradient" in src or "globalCompositeOperation" in src:
            stops = _harvest_source_colors(src)
            seen=set(harvested)
            for left,right in zip(stops,stops[1:]):
                for i in range(1,16):
                    color=tuple(round((a*(16-i)+b*i)/16) for a,b in zip(left,right))
                    if color not in seen and len(harvested)<180:
                        harvested.append(color);seen.add(color)
            for r in (0,85,170,255):
                for g in (0,85,170,255):
                    for b in (0,85,170,255):
                        if (r,g,b) not in seen and len(harvested)<224:harvested.append((r,g,b))
        palette = _build_title_palette(images, harvested)
        sprites = _quantize_sprites(images, palette)
    from functional_model.canvas_source import extended_canvas
    src=extended_canvas(src, explicit=bool(re.search(r"<script\b[^>]*\bdata-ku5p-canvas\b",html,re.I)),
                        linked="jmr-toolbox: resident-v2" in html, sprites=sprites)
    try:
        if "jmr-toolbox: resident-v2" in html:
            from tools.toolbox_linker import compile_linked
            if "jmr-clean-ui: session-v2" in html:
                from tools.software_ui import lower
                src=lower(src)
                if source_path is not None:
                    from tools.make_sd_image import card_name_83
                    name=card_name_83(Path(source_path).name)
                    src+='\ntbSessionProgram('+repr(name)+');'
                    stem=Path(source_path).stem.upper()
                    invalidators={'MACPAINT':'need=1;','FINDER':'stgWrite(16385,1);',
                                  'EDITOR':'needDraw=1;','READ':'needDraw=1;','UTILITY':'needDraw=1;'}
                    if stem in invalidators:src+='\ntbSessionInvalidate(function(){'+invalidators[stem]+'});'
                    if stem=='MACPAINT':src+='\ntbSessionSuffix("PNT");'
            chunk = compile_linked(src)
        else:
            chunk = compile_source(src, canvas_prepared=True)
    except CompileError as e:
        e.line = _original_error_line(input_html, e) or _js_line_to_html(spans, e.line or 0)
        raise
    chunk.sprites = sprites or None
    chunk.palette = palette
    return chunk


def encode_html_chunk(chunk, *, debug_map: bool = False) -> bytes:
    """ProgramImage bytes (JSB v2 + SPRD descriptors + ASET section).

    HTML titles always take the ASET path: full-res sprite banks + the
    per-title palette stream to the external SRAM asset bank; code BRAM
    only ever sees bytecode + descriptors. Not a disk sidecar.
    Release images omit optional SMAP; debug_map=True retains it for host tools.
    The original Chunk keeps its source lines for a separate debug artifact.
    """
    # Product HTML images always carry the frozen 64-bit Value ABI so PYTHON
    # and FPGA-SIM execute the same serialized words.
    return encode_chunk(
        chunk,
        v2=True,
        sprites=getattr(chunk, "sprites", None),
        aset=True,
        value64=True,
        debug_map=debug_map,
    )


def compile_html_one(src_path: Path, out_dir: Path | None = None) -> Path:
    """Compile HTML <script> and print size; do not write a sidecar file."""
    html = src_path.read_text(encoding="utf-8")
    chunk = compile_html_text(html, source_path=src_path)
    blob = encode_html_chunk(chunk)
    print(f"ok {src_path} ({len(blob)} bytes, {len(chunk.code)} ops)")
    return src_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--all", action="store_true", help="compile all storage/*.JS")
    ap.add_argument(
        "--html",
        action="store_true",
        help="compile HTML <script> in memory (no sidecar file)",
    )
    args = ap.parse_args(argv)
    paths = list(args.paths)
    if args.all:
        paths.extend(sorted(STORAGE.glob("*.JS")))
        paths.extend(sorted(STORAGE.glob("*.js")))
        if args.html:
            paths.extend(sorted(STORAGE.glob("*.HTML")))
    if not paths:
        ap.error("pass .JS/.HTML paths or --all")
    for p in paths:
        src = p.resolve() if p.is_absolute() else (ROOT / p if not p.exists() else p)
        if src.suffix.upper() in (".HTML", ".HTM") or (
            args.html and src.suffix.upper() in (".HTML", ".HTM")
        ):
            compile_html_one(src)
        else:
            compile_one(src)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

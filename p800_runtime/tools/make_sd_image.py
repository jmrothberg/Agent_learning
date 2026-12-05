"""Build / populate / dump FAT32 microSD card images for the JMR JS Computer.

Ported from JMR-BASIC-FPGA-COMPUTER/tools/make_sd_image.py (same FAT32 + burn
guards). Seeds from project `storage/` root files only (not subfolders).
No title list — whatever is in `storage/` (except docs / leftover sidecars)
lands on the card as 8.3 names.

Usage:
  python3 tools/make_sd_image.py create card.img
  python3 tools/make_sd_image.py create card.img -reicon
  python3 tools/make_sd_image.py create card.img -soundoff
  python3 tools/make_sd_image.py create card.img -nojsh
  python3 tools/make_sd_image.py list card.img
  python3 tools/make_sd_image.py check
  sudo python3 tools/make_sd_image.py burn /dev/sdX
  sudo python3 tools/make_sd_image.py burn /dev/sdX --keep-image

Default mint writes sound() (nid 42) into each .JSH. Pass -soundoff to
stub those calls so an old bitstream that lacks the native does not
fault 5. Chrome Web Audio (<script data-host=chrome>) is never minted.
Pass -nojsh to leave title .JSH off the card so FPGA COMPILE can be
tested (compiler-chain .JSH still minted). PNG and Chrome-only ARTJS stay on the host.

Board FAT is 8.3 only — `NAME.HTML` becomes `NAME.HTM` via card_name_83.
A title with no desktop icon is offered a picker (`tools/pick_icon.py`):
a sprite from its `.ARTX`, or a built-in icon when the title has no
picture. The choice is saved as `NAME.ICON` and lands on the card as
`NAME.ICN`. A markdown file with no icon yet is in that picker. If none is chosen,
it gets the text document icon. `-reicon` asks again for every program.
Keep leaves the current file unchanged.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functional_model.jsb_format import COMPILE_CHAIN  # noqa: E402
from functional_model.memory import Memory  # noqa: E402
from hardware_model.fat32 import Fat32Volume  # noqa: E402
from hardware_model.sd_spi import SECTOR_SIZE, SdSpiCard  # noqa: E402

# Project library that always goes on the card unless --no-storage.
STORAGE_DIR = ROOT / "storage"

# Hard limit on a BASIC source line, set by the console's line buffer:
# rtl/engines/console_engine.sv declares `logic [7:0] line [0:127]`, so a LOADed
# line of more than 128 characters does not fit. The board now reports ?LS for
# one, but PYTHON and FPGA-SIM load programs host-side and never touch that
# buffer, so a too-long line passes every host test and only fails on hardware.
# That is why this check lives in the card builder.
LINE_MAX = 128
# ST_LN_DIG accepts at most 5 digits of line number.
LINE_NO_MAX = 65535
# Console tok_buf is 128 bytes; source can fit LINE_MAX chars but tokenize
# longer (e.g. SET(x,y,color) × 6). Overflow used to wrap and corrupt the line.
TOK_MAX = 128

# Default geometry: 32 MiB (FAST title copies + MK atlas .JSH no longer fit in 16 MiB).
DEFAULT_SIZE = 64 * 1024 * 1024
SOURCE_ONLY_MARK = b"<!-- jmr-card: source-only -->"
PART_LBA = 2048
RESERVED = 32
FAT_COUNT = 2
SECTORS_PER_CLUSTER = 8  # 4 KiB clusters
ROOT_CLUSTER = 2
FSINFO_SECTOR = 1

# Card seeds: whatever sits in storage/ root. Stale sidecars on the HOST are
# still skipped — the card's .JSH is MINTED here from the HTML at build time
# (see compile_sidecars), never copied from storage/.
# PNG stays on the host. ARTX -> ART is runtime artwork. ARTJS (Chrome-only
# browser-preview art) stays on the host since build 96: every program runs
# from the Finder on the board, and nothing there reads .ARJ.
_SKIP_SUFFIX = {".JSH", ".JSB", ".MDC", ".JSON", ".PNG", ".ARTJS"}
_KEEP_SUFFIX = {".WAV", ".SYS", ".ROM", ".LNK", ".RSC", ".HTML", ".HTM", ".JS", ".DAT", ".BAS", ".BIN", ".ARTX", ".ARTTX", ".TXT", ".MD"}


def compile_sidecars(
    files: list[tuple[str, bytes]], *, sound: bool = True, strict: bool = False
) -> list[tuple[str, bytes]]:
    """Mint a .JSH ProgramImage next to every HTML title on the card.

    **V1.0 (2026-08-25):** compile when you **make the card** — mint `.JSH`
    here so the FPGA can `RUN` with no PC (the chip has no JS compiler).
    **V1.5 tries** compile-on-RUN on the machine; then this sidecar can go.
    Byte-identical to runtime/board_backend.py:274
    (`encode_html_chunk(compile_html_text(html))`) — same compiler, same
    encoder, different delivery. Never copy a stale `.JSH` from `storage/`.

    sound=True (default): sound() stays nid 42. sound=False (-soundoff):
    those calls become _stub so old bits without the native do not fault.

    strict=True rejects a failed mint before an import writes any file.
    The default batch-build mode reports and skips failures for legacy callers.
    """
    from tools.compile_js import compile_html_text, encode_html_chunk

    out: list[tuple[str, bytes]] = []
    have = {n.upper() for n, _ in files}
    by_upper = {n.upper(): d for n, d in files}
    for name, data in files:
        if not name.upper().endswith(".HTM"):
            continue
        stem = name.rsplit(".", 1)[0]
        side = f"{stem}.JSH"
        if side.upper() in have:
            continue
        try:
            html = data.decode("utf-8", "replace")
            # Card 8.3 truncates .ARTX → .ART; host storage keeps .ARTX.
            artx = by_upper.get((stem + ".ARTX").upper()) or by_upper.get(
                (stem + ".ART").upper()
            )
            blob = encode_html_chunk(
                compile_html_text(
                    html,
                    sound=sound,
                    artx=artx,
                    source_path=STORAGE_DIR / (stem + ".HTML"),
                )
            )
        except Exception as exc:  # compile error: report, keep going
            if strict:
                raise ValueError(f"{name}: compilation failed; no files imported: {exc}") from exc
            print(f"note: {name}: no .JSH sidecar ({type(exc).__name__}: {exc})")
            continue
        out.append((side, blob))
        print(f"note: {name} -> {side} ({len(blob)} bytes, standalone RUN)")
    return out


def _u16(n: int) -> bytes:
    return struct.pack("<H", n & 0xFFFF)


def _u32(n: int) -> bytes:
    return struct.pack("<I", n & 0xFFFFFFFF)


def collect_storage_files(
    storage_dir: Path = STORAGE_DIR,
) -> list[tuple[str, bytes]]:
    """Gather host files that belong on the card (8.3 names, root only).

    Only regular files directly in `storage/` — not `games_invaders/` etc.
    No title hardwire: 8.3 comes from card_name_83 (HTML → HTM).
    """
    pairs: dict[str, bytes] = {}
    hosts: dict[str, str] = {}
    if not storage_dir.is_dir():
        return []
    for path in sorted(storage_dir.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        suf = path.suffix.upper()
        if path.name.upper()=="README.MD":continue # folder guide; HELP.MD is the on-card manual
        if suf in _SKIP_SUFFIX or suf not in _KEEP_SUFFIX:
            continue
        host = path.name
        card = card_name_83(host)
        if card in pairs:
            raise SystemExit(
                f"card name collision: {host!r} and {hosts[card]!r} both map to "
                f"{card!r}. Rename one file in storage/ (stem ≤ 8, ext ≤ 3)."
            )
        if card != host.upper():
            print(f"note: {host} -> {card} on card (8.3)", file=sys.stderr)
        pairs[card] = path.read_bytes()
        hosts[card] = host
    # Optional artwork is prepared separately from program/sprite files.
    # Match host stems before 8.3 truncation, just like the programs above.
    from tools.desktop_icons import collect_program_icons

    programs = [host for host in hosts.values()
                if Path(host).suffix.upper() in (".HTML", ".HTM", ".JS", ".MD")]
    # A chosen markdown icon is kept. One that was never chosen gets the
    # text document, so HELP.MD is not left on the generic window.
    pairs.update(collect_program_icons(storage_dir, programs))
    # Icons that belong to no file, such as the document icons Finder's
    # DOCS table names (PNTDOC.ICON -> PNTDOC.ICN).
    from tools.desktop_icons import collect_standalone_icons
    for name, data in collect_standalone_icons(storage_dir):
        pairs.setdefault(name, data)
    from tools.pick_icon import markdown_icon_files
    for name, data in markdown_icon_files(programs):
        pairs.setdefault(name, data)
    return [(name, data) for name, data in sorted(pairs.items())]


def card_name_83(host_name: str) -> str:
    """The 8.3 name the board will actually see for a host file.

    Fat32Volume.write_file stores 8.3 only, so `Invaders_V.bas` lands as
    `INVADER.BAS`-style truncation. LOAD on the board takes the card name, not
    the host name, so print the mapping whenever it changes.
    """
    stem, _, ext = host_name.rpartition(".")
    if not stem:  # no extension
        stem, ext = host_name, ""
    if ext.upper()=="ARTJS":ext="ARJ"
    elif ext.upper()=="ARTTX":ext="ART"
    return (stem[:8] + ("." + ext[:3] if ext else "")).upper()


def strip_blank_bas_lines(name: str, data: bytes) -> tuple[bytes, int]:
    """Drop empty / whitespace-only lines from a .bas before it hits the card.

    NEW: RTL LOAD treats a non-empty non-digit line (including a lone space) as
    an immediate statement and stops filing the rest of the program. Host /
    FPGA-SIM LOAD never sees that path, so a program can "run and draw" in sim
    then die on the board once it GOSUBs past the truncated part. Stripping at
    image build time keeps storage/ readable with blank lines for humans while
    the card the FPGA reads is safe. Non-.bas files are left alone.
    """
    if not name.upper().endswith(".BAS"):
        return data, 0
    text = data.decode("latin-1")
    kept: list[str] = []
    removed = 0
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        if not line.strip():
            removed += 1
            continue
        kept.append(line)
    if removed == 0:
        return data, 0
    # Join with LF; FAT tools and the board's line reader both accept it.
    out = ("\n".join(kept) + ("\n" if kept else "")).encode("latin-1")
    return out, removed


def squash_long_html_lines(name: str, data: bytes) -> tuple[bytes, int]:
    """Replace giant single lines in card .HTM/.HTML with a placeholder.

    The card copy of an HTML title is display-only: PYTHON / FPGA-SIM / BOARD
    `RUN` the minted `.JSH` on card.img. LIST, however, streams the card copy
    through the RTL console line buffer —
    one 100KB+ base64 sprite line took megabytes of SPI reads and froze
    the monitor for minutes ("list stalls on embedded graphics"). Keep
    readable lines as-is; anything over 200 chars becomes
    `<LINE n: EMBEDDED DATA ... OMITTED>` so LIST stays honest and fast.
    Non-HTML files are left alone (a .JS/.JSB card copy IS the program).

    2026-08-31: the card copy is no longer display-only. Standalone COMPILE
    reads it as the SOURCE OF TRUTH, so squashing a line of real code now
    corrupts the program the machine is asked to compile — ASTEROID died on
    `var UX = [0,0.098,...]` (462 chars) and MRDOFAST on a 629-char map row,
    both reported as `?CE SYNTAX`. So squash by KIND, not by length alone:
    embedded data (base64 / data:) still goes at 200 chars, because that is
    the megabyte line that froze LIST; ordinary code survives to DATA_LIMIT,
    far above any real source line (worst in storage/ is 5,934) and far below
    the 584..804,106-char data lines.
    """
    up = name.upper()
    if not (up.endswith(".HTM") or up.endswith(".HTML")):
        return data, 0
    limit = 200
    code_limit = 16384
    out: list[bytes] = []
    squashed = 0
    for i, ln in enumerate(data.split(b"\n"), start=1):
        is_data = b"base64" in ln or b"data:" in ln
        if len(ln) > (limit if is_data else code_limit):
            tag = b"EMBEDDED DATA" if is_data else b"LONG LINE"
            out.append(b"<LINE %d: %s %d CHARS OMITTED>" % (i, tag, len(ln)))
            squashed += 1
        else:
            out.append(ln)
    if squashed == 0:
        return data, 0
    return b"\n".join(out), squashed


def sanitize_bas_files(
    files: list[tuple[str, bytes]],
    squash: bool = True,
) -> tuple[list[tuple[str, bytes]], list[str]]:
    """Apply strip_blank_bas_lines to every .bas; return (files, notes).

    squash=False keeps the full HTML. A card built for on-machine COMPILE is
    compiler input, and the machine can only compile source it can see.
    """
    out: list[tuple[str, bytes]] = []
    notes: list[str] = []
    for name, data in files:
        cleaned, n = strip_blank_bas_lines(name, data)
        m = 0
        if squash:
            cleaned, m = squash_long_html_lines(name, cleaned)
        out.append((name, cleaned))
        if n:
            notes.append(f"{name}: stripped {n} blank/whitespace-only line(s) for the board")
        if m:
            notes.append(f"{name}: squashed {m} over-long line(s) for LIST (card copy only)")
    return out, notes


def check_program(name: str, data: bytes) -> tuple[list[str], list[str]]:
    """Lint one card file. BASIC .BAS rules kept; JS/HTML get soft size checks."""
    errors: list[str] = []
    warns: list[str] = []
    upper = name.upper()
    if upper.endswith(".BAS"):
        text = data.decode("latin-1")
        for i, raw in enumerate(text.splitlines(), start=1):
            line = raw.rstrip("\r")
            if not line.strip():
                continue
            if len(line) > LINE_MAX:
                errors.append(
                    f"{name}:{i}: {len(line)} chars, over the {LINE_MAX}-char limit"
                )
        return errors, warns
    # JS / HTML Canvas seeds — board LOAD path still growing; warn only on huge files.
    # HTML source is now under SOURCE_MAX; .ART/.ARTX carry the ASET payload (MK ~2.8 MB).
    if upper.endswith((".HTM", ".HTML")):
        limit = 2 * 1024 * 1024
    elif upper.endswith((".ART", ".ARTX")):
        limit = 4 * 1024 * 1024
    else:
        limit = 512 * 1024
    if len(data) > limit:
        warns.append(f"{name}: {len(data)} bytes is large for early board storage")
    return errors, warns


def check_storage(
    files: list[tuple[str, bytes]], *, note_names: bool = False
) -> tuple[list[str], list[str]]:
    """Lint every file heading for the card.

    Names on `files` are already card 8.3 names from collect_storage_files.
    """
    errors: list[str] = []
    warns: list[str] = []
    for name, data in files:
        if note_names:
            warns.append(f"on card: {name} ({len(data)} bytes)")
        e, w = check_program(name, data)
        errors.extend(e)
        warns.extend(w)
    return errors, warns


def format_fat32(size_bytes: int = DEFAULT_SIZE, part_lba: int = PART_LBA) -> bytearray:
    """Return a fresh FAT32 image (MBR + partition)."""
    if size_bytes % SECTOR_SIZE:
        size_bytes += SECTOR_SIZE - (size_bytes % SECTOR_SIZE)
    image = bytearray(size_bytes)
    total_sectors = size_bytes // SECTOR_SIZE
    part_sectors = total_sectors - part_lba
    if part_sectors < 64:
        raise ValueError("image too small for FAT32 partition")

    # Estimate sectors per FAT so data area fits.
    # data_sectors ≈ part_sectors - reserved - fat_count * spf
    # clusters ≈ data_sectors / spc
    # spf ≈ (clusters + 2) * 4 / 512
    spc = SECTORS_PER_CLUSTER
    reserved = RESERVED
    # Iterate once for a stable spf.
    approx_data = part_sectors - reserved - 100
    clusters = max(approx_data // spc, 16)
    spf = max((clusters + 2) * 4 // SECTOR_SIZE + 1, 1)
    data_start_rel = reserved + FAT_COUNT * spf
    clusters = (part_sectors - data_start_rel) // spc
    spf = max((clusters + 2) * 4 // SECTOR_SIZE + 1, 1)

    # --- MBR ---
    mbr = bytearray(SECTOR_SIZE)
    # Partition entry 0 at offset 446.
    mbr[446] = 0x00  # status
    mbr[450] = 0x0C  # FAT32 LBA
    mbr[454:458] = _u32(part_lba)
    mbr[458:462] = _u32(part_sectors)
    mbr[510] = 0x55
    mbr[511] = 0xAA
    image[0:SECTOR_SIZE] = mbr

    # --- VBR / BPB ---
    bpb = bytearray(SECTOR_SIZE)
    bpb[0:3] = b"\xeb\x58\x90"  # jump
    bpb[3:11] = b"JMRFAT32"
    bpb[11:13] = _u16(SECTOR_SIZE)
    bpb[13] = spc
    bpb[14:16] = _u16(reserved)
    bpb[16] = FAT_COUNT
    bpb[17:19] = _u16(0)  # root entries (FAT32 = 0)
    bpb[19:21] = _u16(0)  # total sectors 16
    bpb[21] = 0xF8
    bpb[22:24] = _u16(0)  # fat size 16
    bpb[32:36] = _u32(part_sectors)
    bpb[36:40] = _u32(spf)
    bpb[44:48] = _u32(ROOT_CLUSTER)
    bpb[48:50] = _u16(FSINFO_SECTOR)
    bpb[50:52] = _u16(6)  # backup boot sector
    bpb[66] = 0x29  # ext boot sig
    bpb[67:71] = _u32(0x4A4D5231)  # volume serial "JMR1"
    bpb[71:82] = b"JMR JS     "  # exactly 11 bytes volume label
    bpb[82:90] = b"FAT32   "
    bpb[510] = 0x55
    bpb[511] = 0xAA
    image[part_lba * SECTOR_SIZE : (part_lba + 1) * SECTOR_SIZE] = bpb
    # Backup boot sector.
    image[(part_lba + 6) * SECTOR_SIZE : (part_lba + 7) * SECTOR_SIZE] = bpb

    # --- FSInfo ---
    fs = bytearray(SECTOR_SIZE)
    fs[0:4] = b"RRaA"
    fs[484:488] = b"rrAa"
    fs[488:492] = _u32(0xFFFFFFFF)  # free count unknown
    fs[492:496] = _u32(ROOT_CLUSTER + 1)  # next free hint
    fs[510] = 0x55
    fs[511] = 0xAA
    image[(part_lba + FSINFO_SECTOR) * SECTOR_SIZE : (part_lba + FSINFO_SECTOR + 1) * SECTOR_SIZE] = fs

    # --- FATs ---
    fat = bytearray(spf * SECTOR_SIZE)
    # Cluster 0: media + EOC, cluster 1: EOC, cluster 2 (root): EOC
    def put_fat(c: int, val: int) -> None:
        off = c * 4
        fat[off : off + 4] = _u32(val)

    put_fat(0, 0x0FFFFFF8)
    put_fat(1, 0x0FFFFFFF)
    put_fat(ROOT_CLUSTER, 0x0FFFFFFF)
    fat_start = part_lba + reserved
    for fi in range(FAT_COUNT):
        base = (fat_start + fi * spf) * SECTOR_SIZE
        image[base : base + len(fat)] = fat

    # Root directory cluster is already zeroed (empty).
    return image


def fat_datetime(mtime: float) -> tuple[int, int]:
    """(DOS date, DOS time) of a host modification time, local time."""
    t = time.localtime(mtime)
    year = min(max(t.tm_year, 1980), 2107)
    date = ((year - 1980) << 9) | (t.tm_mon << 5) | t.tm_mday
    return date, (t.tm_hour << 11) | (t.tm_min << 5) | (t.tm_sec // 2)


def stamp_entry(vol: Fat32Volume, name: str, mtime: float) -> None:
    """Set the created, accessed and written date/time of one entry."""
    found = vol.find(name)
    if found is None:
        return
    cluster, sect_in_clus, offset, _ent = found
    date, clock = fat_datetime(mtime)
    buf = vol._read_sector(vol._cluster_lba(cluster) + sect_in_clus)
    for at, value in ((14, clock), (16, date), (18, date), (22, clock), (24, date)):
        buf[offset + at:offset + at + 2] = _u16(value)
    vol._mark_dirty()
    vol._flush()


def card_mtimes(
    names: list[str], storage_dir: Path = STORAGE_DIR
) -> dict[str, float]:
    """Host modification time for each card name. A file made at build time
    (a minted .JSH, an .ICN) takes the time of its program's source."""
    host: dict[str, float] = {}
    if storage_dir.is_dir():
        for path in storage_dir.iterdir():
            if path.is_file() and not path.name.startswith("."):
                host.setdefault(card_name_83(path.name), path.stat().st_mtime)
    out: dict[str, float] = {}
    for name in names:
        stem = name.rsplit(".", 1)[0]
        for key in (name.upper(), stem + ".HTM", stem + ".MD"):
            if key in host:
                out[name] = host[key]
                break
    return out


def populate(
    image: bytearray,
    files: list[tuple[str, bytes]],
    mtimes: dict[str, float] | None = None,
) -> bytearray:
    """Write named files into the image via Fat32Volume, dated from mtimes."""
    mem = Memory()
    card = SdSpiCard(mem, image)
    card.init()
    vol = Fat32Volume(mem, card)
    vol.mount()
    for name, data in files:
        vol.write_file(name, data)
        if mtimes and name in mtimes:
            stamp_entry(vol, name, mtimes[name])
    return card.image


def patch_card_file(
    img_path: Path, name: str, data: bytes, mtime: float | None = None
) -> None:
    """Overwrite one 8.3 file in an existing card.img, dated mtime."""
    data, _ = squash_long_html_lines(name, data)
    raw = bytearray(img_path.read_bytes())
    mem = Memory()
    card = SdSpiCard(mem, raw)
    card.init()
    vol = Fat32Volume(mem, card)
    vol.mount()
    vol.write_file(name, data)
    if mtime is not None:
        stamp_entry(vol, name, mtime)
    img_path.write_bytes(bytes(card.image))


def audio_files_in_html(data):
    """Literal FAT-root WAV assets referenced by the game's Audio constructor."""
    import ast
    import re
    names=[]
    html=data.decode("utf-8","replace")
    for attrs, body in re.findall(r"<script([^>]*)>(.*?)</script>",html,re.I|re.S):
        if re.search(r'data-host\s*=\s*["\']chrome',attrs,re.I):
            continue
        # This pass also accepts versioned syntax that the ordinary lexer
        # does not consume, so match only literal card names at token boundaries.
        from functional_model.compiler import _TOKEN
        words=[m.group() for m in _TOKEN.finditer(body) if m.lastgroup not in {"WS","LINE_COMMENT","BLOCK_COMMENT"}]
        for i in range(len(words)-3):
            constructor = words[i:i+3] == ["new", "Audio", "("]
            assigned_source = words[i:i+3] == [".", "src", "="]
            if not (constructor or assigned_source) or words[i+3][:1] not in ("'", '"'):
                continue
            name = ast.literal_eval(words[i+3]).upper()
            if re.fullmatch(r"[A-Z0-9_~-]{1,8}\.WAV", name) and name not in names:
                names.append(name)
    return names


def prepare_host_files(paths, *, mint_jsh=True):
    """Compile the selected sources and collect their board sidecars before writing."""
    pairs: list[tuple[str, bytes]] = []
    mtimes: dict[str, float] = {}
    for p in paths:
        src = Path(p)
        if not src.is_file():
            raise FileNotFoundError(str(src))
        data = src.read_bytes()
        name = card_name_83(src.name)
        mtimes[name.rsplit(".", 1)[0]] = src.stat().st_mtime
        pairs.append((name, data))
        # ARTX sidecar next to an HTML title (8.3 → .ART on the card)
        if src.suffix.upper() in (".HTML", ".HTM"):
            wavs=audio_files_in_html(data)
            if wavs:
                siblings={f.name.upper():f for f in src.parent.iterdir() if f.is_file()}
                for filename in wavs:
                    if filename not in siblings:
                        raise FileNotFoundError(f"{src.name} needs {filename} alongside its source")
                    pairs.append((filename,siblings[filename].read_bytes()))
            for art_ext in (".ARTX", ".ART"):
                art = src.with_suffix(art_ext)
                if art.is_file():
                    pairs.append((card_name_83(art.name), art.read_bytes()))
                    break
            from tools.desktop_icons import collect_program_icons
            pairs.extend(collect_program_icons(src.parent,[src.name]))
    if mint_jsh:
        # Compile all selected program sources before the first disk write.
        # Supplied stale sidecars cannot bypass source compilation.
        generated = {name.rsplit('.', 1)[0].upper() + '.JSH'
                     for name, _ in pairs if name.upper().endswith('.HTM')}
        pairs = [(name, data) for name, data in pairs if name.upper() not in generated]
        pairs.extend((n, d) for n, d in compile_sidecars(pairs, strict=True)
                     if not any(h.upper() == n[:-4].upper() + ".HTM" and SOURCE_ONLY_MARK in hd
                                for h, hd in pairs))
    return pairs, mtimes


def put_host_files_on_card(
    paths: list[Path],
    img_path: Path | None = None,
    *,
    mint_jsh: bool = True,
) -> list[str]:
    """GUI put: copy host files onto card.img (and mint HTML→.JSH).

    PYTHON / FPGA-SIM play this image. BOARD F8 also SAVE-s each
    file that fits SOURCE (64K) onto the live µSD. Returns the 8.3 names written.
    """
    card = Path(img_path) if img_path is not None else Path(os.environ.get("JMR_CARD_IMG") or ROOT / "build/development.img")
    if not card.is_file():
        raise FileNotFoundError(f"no card.img at {card}")
    pairs, mtimes = prepare_host_files(paths, mint_jsh=mint_jsh)
    written: list[str] = []
    for name, data in pairs:
        patch_card_file(card, name, data, mtimes.get(name.rsplit(".", 1)[0]))
        written.append(name)
    return written


_PUT_EXTS = {".WAV", ".SYS", ".ROM", ".LNK", ".RSC", ".HTM", ".HTML", ".JS", ".JSH", ".JSB", ".ART", ".ARTX", ".MD", ".TXT", ".BAS", ".DAT", ".ICN", ".ARJ"}


def list_card_put_files(img_path: Path | None = None) -> list[tuple[str, int]]:
    """card.img files F8 can send (HTML, JSH, ART)."""
    card = Path(img_path) if img_path is not None else Path(os.environ.get("JMR_CARD_IMG") or ROOT / "build/development.img")
    if not card.is_file():
        return []
    out: list[tuple[str, int]] = []
    for name, size in open_volume(card).list_root_info():
        if Path(name).suffix.upper() in _PUT_EXTS:
            out.append((name, size))
    return sorted(out, key=lambda x: x[0].upper())


def card_html_sidecars(name: str, available: set[str]) -> list[str]:
    """If name is HTML, also STEM.ART and STEM.JSH when those exist on the card."""
    u = name.upper()
    if not (u.endswith(".HTM") or u.endswith(".HTML")):
        return []
    stem = Path(u).stem[:8]
    have = {a.upper(): a for a in available}
    extra: list[str] = []
    for side in (stem + ".ART", stem + ".JSH", stem + ".ICN", stem + ".ARJ"):
        if side in have:
            extra.append(have[side])
    return extra


def read_card_file(name: str, img_path: Path | None = None) -> bytes:
    card = Path(img_path) if img_path is not None else Path(os.environ.get("JMR_CARD_IMG") or ROOT / "build/development.img")
    return open_volume(card).read_file(name)


def create_image(
    path: Path,
    size_bytes: int = DEFAULT_SIZE,
    files: list[tuple[str, bytes]] | None = None,
    *,
    include_storage: bool = True,
    force: bool = False,
    sound: bool = True,
    jsh: bool = True,
    reicon: bool = False,
) -> Path:
    """Format a FAT32 image, optionally seed from storage/, then add `files`.

    sound=True (default) mints sound() as nid 42. sound=False (-soundoff)
    stubs those calls for old bits that lack the native.

    jsh=False also keeps the FULL html on the card (no squashing). Those two
    go together: a --nojsh card exists to be compiled ON the machine, and the
    machine can only compile source it can actually see. The default card
    still squashes, because there LIST is the consumer and streaming a
    690KB base64 line over SPI freezes the monitor for minutes.

    jsh=True (default) mints a .JSH sidecar per title, so RUN is instant.
    jsh=False (--nojsh) ships HTML only: the machine has to compile each
    title itself with COMPILE before RUN will find an image. That is the
    card you want to prove standalone compile on real hardware — with the
    sidecars present, a working RUN proves nothing about the compiler.
    The compiler's own programs are always minted; they are what does the
    compiling, so the machine cannot bootstrap them from source.
    """
    image = format_fat32(size_bytes)
    pairs: list[tuple[str, bytes]] = []
    if include_storage:
        # Ask only for titles that do not already have artwork, unless
        # -reicon. Headless runs leave a note; the machine draws the
        # generic window for those. -reicon without a display stops here.
        from tools.pick_icon import ensure_choice
        ensure_choice(STORAGE_DIR, redo=reicon)
        pairs.extend(collect_storage_files())
    if files:
        # Explicit --files override same-named storage entries.
        by_name = {n: d for n, d in pairs}
        for name, data in files:
            by_name[name.upper()] = data
        pairs = list(by_name.items())
    # Blank/whitespace-only .bas lines never reach the card (see
    # strip_blank_bas_lines). Do this BEFORE check_storage so the lint sees
    # what the board will actually load.
    # Standalone: mint .JSH from the RAW html, before squash_long_html_lines
    # replaces fat asset lines with placeholders (the card HTML is display-only,
    # but the sidecar must be compiled from the real source).
    sidecars = compile_sidecars(pairs, sound=sound)
    # A program marked source-only goes on the card as HTML alone, so the
    # machine has to compile it (storage/COMPTEST.HTML tests Compile).
    source_only = {Path(n).stem.upper() for n, d in pairs
                   if Path(n).suffix.upper() in (".HTML", ".HTM") and SOURCE_ONLY_MARK in d}
    sidecars = [(n, d) for n, d in sidecars if Path(n).stem.upper() not in source_only]
    if not jsh:
        keep = {n.upper() for n in COMPILE_CHAIN}
        dropped = [n for n, _ in sidecars if n.upper() not in keep]
        sidecars = [(n, d) for n, d in sidecars if n.upper() in keep]
        print(
            f"note: --nojsh — {len(dropped)} title sidecar(s) left off the card; "
            f"COMPILE builds them on the machine",
            file=sys.stderr,
        )
    pairs, strip_notes = sanitize_bas_files(pairs, squash=jsh)
    for n in strip_notes:
        print(f"note: {n}", file=sys.stderr)
    pairs.extend(sidecars)
    # System programs (the compiler chain and the editor) ship as .JSH only.
    # Their .HTML is authoring source, not a title, and listing it buries the
    # games in DIR — which is a paged screen, not a scrollback.
    _SYS = {"ARTSCAN", "ARTPNG", "COMPILER", "COMPIL2", "MINTASM", "EDITOR", "FINDER"}
    pairs = [
        (n, d) for n, d in pairs
        if not (Path(n).stem.upper() in _SYS
                and Path(n).suffix.upper() in (".HTM", ".HTML"))
    ]
    # Refuse by default to build a card the board cannot read (--force overrides).
    errors, warns = check_storage(pairs)
    for w in warns:
        print(f"warning: {w}", file=sys.stderr)
    if errors:
        for e in errors:
            print(f"error: {e}", file=sys.stderr)
        if not force:
            raise SystemExit(
                f"{len(errors)} problem(s) the board cannot load; "
                f"fix them or pass --force"
            )
    pairs.append(("CARD.SYS", card_info(image) + build_label()))
    image = populate(image, pairs, card_mtimes([n for n, _ in pairs]))
    path.write_bytes(image)
    return path


def build_label() -> bytes:
    """Development target identifier shown by Finder in simulator-built images."""
    return b"KU5P development RTL\0"


def card_info(image: bytes | bytearray, part_lba: int = PART_LBA) -> bytes:
    """CARD.SYS: data clusters and bytes per cluster of this image's FAT.

    The board keeps no free-cluster count; Finder works out free space from
    these and the file sizes. A burn copies the image as is, so a larger
    card still holds this FAT."""
    bpb = image[part_lba * SECTOR_SIZE:(part_lba + 1) * SECTOR_SIZE]
    spc = bpb[13]
    reserved = struct.unpack_from("<H", bpb, 14)[0]
    sectors, spf = struct.unpack_from("<II", bpb, 32)
    clusters = (sectors - reserved - bpb[16] * spf) // spc
    return _u32(clusters) + _u32(spc * SECTOR_SIZE)


def _lsblk(device: str = "") -> str:
    cmd = ["lsblk", "-o", "NAME,SIZE,TYPE,RM,MOUNTPOINT,MODEL"]
    if device:
        cmd.append(device)
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout
    except FileNotFoundError:
        return "(lsblk not available)\n"


def _base_disk(device: str) -> str:
    """/dev/sdb1 -> sdb, /dev/mmcblk0p1 -> mmcblk0."""
    name = Path(device).name
    for path in Path("/sys/block").iterdir():
        if name == path.name or name.startswith(path.name):
            return path.name
    return name


def _mounted_partitions(device: str) -> list[tuple[str, str]]:
    """Every mounted partition of this disk, as (device, mountpoint)."""
    out: list[tuple[str, str]] = []
    base = _base_disk(device)
    for line in Path("/proc/mounts").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("/dev/"):
            if Path(parts[0]).name.startswith(base):
                out.append((parts[0], parts[1]))
    return out


def guard_device(device: str, *, allow_fixed: bool = False) -> None:
    """Refuse anything that is not plainly a removable card. Raises SystemExit.

    This tool writes raw sectors, so pointing it at the wrong disk destroys it.
    Every check here is about making that mistake impossible, not about FAT32.
    """
    path = Path(device)
    if not path.exists():
        raise SystemExit(f"{device} does not exist\n\n{_lsblk()}")
    if not path.is_block_device():
        raise SystemExit(f"{device} is not a block device\n\n{_lsblk()}")
    base = _base_disk(device)
    if path.name != base:
        raise SystemExit(
            f"{device} looks like a partition; give the whole disk (/dev/{base}) "
            f"-- the image contains its own MBR and partition table"
        )
    removable = Path(f"/sys/block/{base}/removable")
    is_rm = removable.is_file() and removable.read_text().strip() == "1"
    # USB card readers often report removable=0, so also accept a USB transport.
    is_usb = "usb" in os.path.realpath(f"/sys/block/{base}").lower()
    if not (is_rm or is_usb or allow_fixed):
        raise SystemExit(
            f"/dev/{base} is not removable and is not on USB -- refusing.\n"
            f"If you are certain, re-run with --allow-fixed.\n\n{_lsblk()}"
        )
    for dev, mnt in _mounted_partitions(device):
        if mnt in ("/", "/boot", "/boot/efi", "/home", "/usr", "/var"):
            raise SystemExit(f"{dev} is mounted at {mnt} -- this is a system disk")


def _holders(mountpoint: str) -> str:
    """Processes keeping a mountpoint busy. fuser reports on stderr."""
    try:
        r = subprocess.run(
            ["fuser", "-vm", mountpoint], capture_output=True, text=True, check=False
        )
        return (r.stderr or r.stdout).strip() or "(none found)"
    except FileNotFoundError:
        return "(fuser not installed; try: lsof " + mountpoint + ")"


def unmount_device(device: str) -> None:
    """Unmount every partition of the card; a mounted card corrupts a raw write.

    A desktop file manager (Nautilus/GVFS) holds a directory handle on any card
    it has a window open for, which makes a bare `umount` fail with EBUSY. Ask
    udisks first -- it owns the mount and coordinates the release with the file
    manager -- and only fall back to umount. Never lazy-unmount: the kernel could
    write dirty pages of the old filesystem back over the image we just laid down.
    """
    for dev, mnt in _mounted_partitions(device):
        print(f"unmounting {dev} (at {mnt}) ...")
        for cmd in (["udisksctl", "unmount", "-b", dev], ["umount", dev]):
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, check=False)
            except FileNotFoundError:
                continue
            if all(d != dev for d, _ in _mounted_partitions(device)):
                break
            msg = (r.stderr or r.stdout).strip()
            if msg:
                print(f"  {cmd[0]}: {msg}")
        else:
            raise SystemExit(
                f"\n{dev} is still mounted at {mnt} -- refusing to write it.\n"
                f"Something is holding it open:\n{_holders(mnt)}\n\n"
                f"An open Files/Nautilus window on the card is the usual cause: "
                f"close it (or eject the card in Files) and re-run."
            )


def write_device(image_path: Path, device: str, *, verify: bool = True) -> None:
    """Raw-write the image to the card, then read it back and mount it.

    Verification re-mounts the bytes read back off the card through the same
    Fat32Volume the FPGA's storage_engine mirrors, so "the board can see it" is
    actually proven rather than assumed.
    """
    data = image_path.read_bytes()
    print(f"writing {len(data)} bytes to {device} ...")
    with open(device, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    subprocess.run(["sync"], check=False)
    if not verify:
        return
    # Drop the page cache for this device so the readback is really from flash.
    with open(device, "rb") as fh:
        try:
            os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass
        back = fh.read(len(data))
    if back != data:
        first = next((i for i in range(len(data)) if back[i : i + 1] != data[i : i + 1]), 0)
        # The desktop auto-remounts a card the moment it is written, and mounting
        # vfat dirties the boot sector's dirty bit -- that is a remount, not a bad
        # card, so say which one it is instead of just crying corruption.
        remounted = _mounted_partitions(device)
        hint = (
            f"\n{remounted[0][0]} was auto-remounted at {remounted[0][1]} during the "
            f"write, which rewrites FAT metadata. Eject the card in Files, then "
            f"re-run."
            if remounted
            else ""
        )
        raise SystemExit(f"verify FAILED: card differs from image at byte {first}{hint}")
    print("verify: card matches image byte for byte")
    mem = Memory()
    card = SdSpiCard(mem, bytearray(back))
    card.init()
    vol = Fat32Volume(mem, card)
    vol.mount()
    names = vol.catalog()
    print(f"card mounts as FAT32; {len(names)} file(s) visible to the board:")
    print("  " + ", ".join(names) if names else "  (empty)")


def open_volume(path: Path) -> Fat32Volume:
    mem = Memory()
    card = SdSpiCard(mem, path)
    card.init()
    vol = Fat32Volume(mem, card)
    vol.mount()
    return vol


def _parse_size(text: str) -> int:
    text = text.strip().upper()
    if text.endswith("M"):
        return int(float(text[:-1]) * 1024 * 1024)
    if text.endswith("K"):
        return int(float(text[:-1]) * 1024)
    return int(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_create = sub.add_parser("create", help="create a FAT32 card image")
    p_create.add_argument("image", type=Path)
    p_create.add_argument("--size", default="64M")
    p_create.add_argument(
        "--files",
        nargs="*",
        default=[],
        help="extra host files to copy onto the card (override storage/ on name clash)",
    )
    p_create.add_argument(
        "--no-storage",
        action="store_true",
        help="do not auto-copy project storage/ onto the card",
    )
    p_create.add_argument(
        "--force",
        action="store_true",
        help="build the card even if a program breaks a board limit",
    )
    p_create.add_argument(
        "-soundoff",
        "--soundoff",
        action="store_true",
        help="mint .JSH without sound() (nid 42); old bits that lack the native do not fault",
    )
    p_create.add_argument(
        "-nojsh",
        "--nojsh",
        "--no-jsh",
        action="store_true",
        help="ship HTML + .ARTX only, no precompiled title sidecars — the "
        "machine must COMPILE each title itself before RUN can find an "
        "image (the compiler's own programs are still minted). FPGA "
        "compile test card.",
    )
    p_create.add_argument(
        "-reicon",
        "--reicon",
        action="store_true",
        help="ask again for every program icon; Keep leaves the current file",
    )

    sub.add_parser("check", help="lint storage/ against the board's LOAD limits")

    p_burn = sub.add_parser(
        "burn",
        help="rebuild card.img from storage/ and raw-write it to a real card",
    )
    p_burn.add_argument("device", help="whole-disk device of the card, e.g. /dev/sdb")
    p_burn.add_argument("--image", type=Path, default=ROOT / "card.img")
    p_burn.add_argument("--size", default="64M")
    p_burn.add_argument(
        "--keep-image",
        action="store_true",
        help="write the existing --image as-is instead of rebuilding from storage/",
    )
    p_burn.add_argument(
        "--allow-fixed",
        action="store_true",
        help="permit a non-removable, non-USB disk (dangerous)",
    )
    p_burn.add_argument("--no-verify", action="store_true")
    p_burn.add_argument("--force", action="store_true", help="ignore program problems")
    p_burn.add_argument(
        "-soundoff",
        "--soundoff",
        action="store_true",
        help="mint .JSH without sound() (nid 42); old bits that lack the native do not fault",
    )
    p_burn.add_argument(
        "-nojsh",
        "--nojsh",
        "--no-jsh",
        action="store_true",
        help="rebuild without title .JSH (FPGA COMPILE test); ignored with --keep-image",
    )

    p_list = sub.add_parser("list", help="list root directory")
    p_list.add_argument("image", type=Path)

    p_extract = sub.add_parser("extract", help="extract one file")
    p_extract.add_argument("image", type=Path)
    p_extract.add_argument("name")
    p_extract.add_argument("dest", type=Path, nargs="?", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "create":
        pairs: list[tuple[str, bytes]] = []
        for f in args.files:
            p = Path(f)
            pairs.append((p.name.upper(), p.read_bytes()))
        create_image(
            args.image,
            _parse_size(args.size),
            pairs or None,
            include_storage=not args.no_storage,
            force=args.force,
            sound=not args.soundoff,
            jsh=not args.nojsh,
            reicon=args.reicon,
        )
        # Report what landed on the card.
        vol = open_volume(args.image)
        names = vol.catalog()
        print(f"wrote {args.image} ({args.image.stat().st_size} bytes)")
        print(f"{len(names)} file(s): {', '.join(names) if names else '(empty)'}")
        standard = not (args.files or args.no_storage or args.soundoff or args.nojsh)
        if standard and args.image.resolve() == ROOT / "build/development.img":
            for published in sorted(STORAGE_DIR.glob("*.JSH")):
                minted = vol.read_file(published.name)
                if published.read_bytes() != minted:
                    published.write_bytes(minted)
        return 0
    if args.cmd == "check":
        errors, warns = check_storage(collect_storage_files(), note_names=True)
        for w in warns:
            print(f"warning: {w}")
        for e in errors:
            print(f"error: {e}")
        if errors:
            print(f"\n{len(errors)} problem(s) the board cannot load")
            return 1
        print(f"storage/ is clean for the board (lines <= {LINE_MAX} chars)")
        return 0
    if args.cmd == "burn":
        # Guard before anything is built, so a bad device name costs nothing.
        guard_device(args.device, allow_fixed=args.allow_fixed)
        if os.geteuid() != 0:
            # Raw sector writes and umount both need root; say so rather than
            # failing with a bare EACCES halfway through.
            print(_lsblk(args.device))
            raise SystemExit(
                f"burning needs root to unmount the card and write raw sectors.\n"
                f"Re-run:  sudo python3 tools/make_sd_image.py burn {args.device}"
            )
        if args.keep_image:
            if not args.image.is_file():
                raise SystemExit(f"{args.image} does not exist")
            print(f"using existing {args.image}")
        else:
            create_image(
                args.image, _parse_size(args.size), None,
                include_storage=True, force=args.force,
                sound=not args.soundoff,
                jsh=not args.nojsh,
            )
            print(f"built {args.image} from storage/")
        print(_lsblk(args.device))
        unmount_device(args.device)
        write_device(args.image, args.device, verify=not args.no_verify)
        print("done -- the card is safe to remove")
        return 0
    if args.cmd == "list":
        vol = open_volume(args.image)
        for name in vol.catalog():
            print(name)
        return 0
    if args.cmd == "extract":
        vol = open_volume(args.image)
        data = vol.read_file(args.name)
        dest = args.dest or Path(args.name)
        dest.write_bytes(data)
        print(f"extracted {args.name} -> {dest} ({len(data)} bytes)")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

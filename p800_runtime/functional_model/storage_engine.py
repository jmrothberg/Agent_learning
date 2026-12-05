"""Storage — V1.0 disk is card.img (same FAT PYTHON / FPGA-SIM / BOARD play).

Pattern cite BASIC make_sd_image / storage/ — method only.
`storage/` is the seed (`make_sd_image.py create`). Default Machine() mounts
project card.img (or $JMR_CARD_IMG). Explicit `root=` stays a host folder
so unit tests can use a temp dir.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORAGE = ROOT / "storage"
DEFAULT_CARD = ROOT / "build" / "development.img"
_HIDE_SUFFIX = {".JSH", ".JSB", ".ART", ".ARTX", ".ARTJS", ".ARJ", ".ICON", ".ICN"}
# DIR is the catalog of TITLES. The self-hosted compiler's programs live on
# the card as ordinary .HTML/.JSH pairs — that is what lets the machine one
# day recompile its own compiler — but they are system software, not games,
# and listing them buries the titles. Hidden by stem, so both halves go.
# FINDER is the Finder program, hidden the way the compiler engines are.
# The built-in desktop in desktop.py is a different program and stays.
_SYSTEM_STEMS = {"ARTSCAN", "ARTPNG", "COMPILER", "COMPIL2", "MINTASM", "EDITOR", "READ", "FINDER"}
# FAST rewrites renamed the three product titles. Tests/battery must not
# hard-require INVADERS.HTML / PACMAN.HTML / DONKEY.HTML on disk.
_TITLE_STEM_ALIASES = {
    "INVADERS": ("INVADERS", "INVF", "INVFAST"),
    "PACMAN": ("PACMAN", "PACFAST", "CBPACFAST"),
    "DONKEY": ("DONKEY", "DNKF", "DNKFAST", "CBDNKF"),
    "MRDO": ("MRDO", "MRDOF", "CBMRDOF"),
}


def resolve_storage_html(stem: str) -> Optional[Path]:
    """First storage/*.HTML in this title family, or None."""
    want = _TITLE_STEM_ALIASES.get(stem.upper(), (stem.upper(),))
    for s in want:
        p = DEFAULT_STORAGE / f"{s}.HTML"
        if p.is_file():
            return p
    return None


def storage_html_min_lines(min_lines: int) -> Optional[Path]:
    """A playable storage HTML with more than min_lines (LIST MORE fixture)."""
    for p in sorted(DEFAULT_STORAGE.glob("*.HTML")):
        if p.stem.upper() in _SYSTEM_STEMS:
            continue
        n = 0
        with p.open(encoding="utf-8", errors="replace") as fh:
            for n, _ln in enumerate(fh, 1):
                if n > min_lines:
                    return p
    return None


class StorageEngine:
    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root is not None else DEFAULT_STORAGE
        env = os.environ.get("JMR_CARD_IMG", "").strip()
        if root is not None:
            # Explicit folder (tests). Not the product disk.
            self.card_img: Optional[Path] = None
            self.root.mkdir(parents=True, exist_ok=True)
        else:
            self.card_img = Path(env) if env else DEFAULT_CARD
            self.root.mkdir(parents=True, exist_ok=True)

    def catalog(self, *, all_files: bool = False) -> List[str]:
        """Title catalog. all_files=True is DIR * (sidecars too).

        Bare DIR hides .JSH/.JSB/.ART so LOAD n stays a title index.
        EDITOR/COMPILER/ARTSCAN stay hidden either way.
        """
        names: list[str] = []
        if self.card_img is not None:
            if not self.card_img.is_file():
                return []
            for n in self._mount().catalog():
                if Path(n).stem.upper() in _SYSTEM_STEMS:
                    continue
                if Path(n).suffix.upper() == ".FDR":
                    continue
                if not all_files and Path(n).suffix.upper() in _HIDE_SUFFIX:
                    continue
                names.append(n)
            return names
        for p in sorted(self.root.iterdir()):
            if not p.is_file() or p.name.startswith("."):
                continue
            if p.stem.upper() in _SYSTEM_STEMS:
                continue
            if p.suffix.upper() == ".FDR":
                continue
            suf = p.suffix.upper()
            if all_files:
                if suf in (".JS", ".HTML", ".HTM", ".PNG", ".DAT", ".JSH",
                           ".JSB", ".ART", ".ARTX", ".ARTJS", ".ARJ", ".MD", ".ICN", ".ICON"):
                    names.append(p.name)
            elif suf in (".JS", ".HTML", ".HTM", ".PNG", ".DAT", ".MD"):
                names.append(p.name)
        return names

    def list_finder_info(self) -> list[tuple[str, int, int, int]]:
        """Every root file as (name, size, DOS date, FAT attr).

        The Finder program reads this through fsList. Folders on the
        desktop are not FAT directories; they live in DESKTOP.FDR.
        """
        import time
        if self.card_img is not None:
            if not self.card_img.is_file():
                return []
            return self._mount().list_root_finder()
        out: list[tuple[str, int, int, int]] = []
        for p in sorted(self.root.iterdir()):
            if not p.is_file() or p.name.startswith("."):
                continue
            t = time.localtime(p.stat().st_mtime)
            date = 0
            if t.tm_year >= 1980:
                date = ((t.tm_year - 1980) << 9) | (t.tm_mon << 5) | t.tm_mday
            out.append((p.name, p.stat().st_size, date, 0))
        return out

    def list_all(self) -> list[tuple[str, int]]:
        """Every card file with size. Includes .JSH/.JSB/.ART DIR hides."""
        out: list[tuple[str, int]] = []
        if self.card_img is not None:
            if not self.card_img.is_file():
                return []
            return self._mount().list_root_info()
        for p in sorted(self.root.iterdir()):
            if not p.is_file() or p.name.startswith("."):
                continue
            out.append((p.name, p.stat().st_size))
        return out

    def load_text(self, name: str) -> str:
        data = self.load_bytes(name)
        return data.decode("utf-8")

    def program_icon(self, name: str):
        """Optional disk sidecar, with the desktop's generic fallback."""
        from functional_model.desktop_icons import read_program_icon

        return read_program_icon(self.load_bytes, name)

    def load_bytes(self, name: str) -> bytes:
        if self.card_img is not None:
            if not self.card_img.is_file():
                raise FileNotFoundError(name)
            vol = self._mount()
            resolved = self._resolve_card_name(vol, name)
            if resolved is None:
                raise FileNotFoundError(name)
            return vol.read_file(resolved)
        path = self._resolve(name)
        if not path.is_file():
            raise FileNotFoundError(name)
        return path.read_bytes()

    def resolve_name(self, name: str) -> str:
        """Return on-disk basename after case/extension resolve."""
        if self.card_img is not None:
            if not self.card_img.is_file():
                raise FileNotFoundError(name)
            resolved = self._resolve_card_name(self._mount(), name)
            if resolved is None:
                raise FileNotFoundError(name)
            return resolved
        path = self._resolve(name)
        if not path.is_file():
            raise FileNotFoundError(name)
        return path.name

    def save_text(self, name: str, text: str) -> None:
        data = text.encode("utf-8")
        if self.card_img is not None:
            if not self.card_img.is_file():
                raise FileNotFoundError(name)
            vol = self._mount()
            vol.write_file(name, data)
            # Board SAVE of HTML deletes the minted .JSH so a stale image
            # cannot RUN silently.
            dest = Path(name).name
            if Path(dest).suffix.upper() in (".HTML", ".HTM"):
                stem = Path(dest).stem.upper()[:8]
                try:
                    vol.delete_file(stem + ".JSH")
                except FileNotFoundError:
                    pass
            self._persist_card(vol)
            return
        path = self._resolve(name)
        path.write_text(text, encoding="utf-8")

    def save_bytes(self, name: str, data: bytes) -> None:
        """Write a binary file to the card — the on-machine mint path.

        Deliberately NOT save_text: that one deletes STEM.JSH whenever an
        HTML is saved, which would erase the image a COMPILE just minted.
        """
        if self.card_img is not None:
            if not self.card_img.is_file():
                raise FileNotFoundError(name)
            vol = self._mount()
            vol.write_file(name, bytes(data))
            self._persist_card(vol)
            return
        path = self._resolve(name)
        path.write_bytes(bytes(data))

    def append_bytes(self, name: str, data: bytes) -> None:
        """Append through the FAT chain or host file without loading its prefix."""
        if self.card_img is not None:
            if not self.card_img.is_file():
                raise FileNotFoundError(name)
            vol = self._mount()
            vol.append_file(name, bytes(data))
            self._persist_card(vol)
            return
        path = self._resolve(name)
        with path.open("ab") as stream:
            stream.write(bytes(data))

    def delete(self, name: str) -> None:
        if self.card_img is not None:
            if not self.card_img.is_file():
                return
            vol = self._mount()
            try:
                vol.delete_file(name)
            except FileNotFoundError:
                return
            self._persist_card(vol)
            return
        path = self._resolve(name)
        if path.is_file():
            path.unlink()

    def _persist_card(self, volume) -> None:
        self.card_img.write_bytes(bytes(volume.card.image))

    def _mount(self):
        from functional_model.memory import Memory
        from hardware_model.fat32 import Fat32Volume
        from hardware_model.sd_spi import SdSpiCard

        mem = Memory()
        card = SdSpiCard(mem, self.card_img)
        card.init()
        vol = Fat32Volume(mem, card)
        vol.mount()
        return vol

    @staticmethod
    def _resolve_card_name(vol, name: str) -> Optional[str]:
        """Match LOAD names the way FAT 8.3 does (HTML → HTM)."""
        base = Path(name).name
        if vol.find(base) is not None:
            return vol.decode_83(vol.encode_83(base))
        if "." not in base:
            for ext in (".JS", ".HTML", ".HTM"):
                cand = base + ext
                if vol.find(cand) is not None:
                    return vol.decode_83(vol.encode_83(cand))
        return None

    def _resolve(self, name: str) -> Path:
        # Keep names flat — no path traversal. Case-insensitive match on Linux.
        base = Path(name).name
        exact = self.root / base
        if exact.is_file():
            return exact
        want = base.casefold()
        for p in self.root.iterdir():
            if p.is_file() and p.name.casefold() == want:
                return p
        # Optional extension: INVADERS_FULL → INVADERS_FULL.HTML / .JS
        if "." not in base:
            # .JS first so LOAD "invaders" is the FPGA-SIM bytecode title.
            for ext in (".JS", ".HTML", ".HTM"):
                cand = self.root / (base + ext)
                if cand.is_file():
                    return cand
                for p in self.root.iterdir():
                    if p.is_file() and p.name.casefold() == (base + ext).casefold():
                        return p
        return exact

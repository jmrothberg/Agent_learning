"""KU5P runtime artwork uses byte addresses 16–32 MiB of HyperRAM."""
from __future__ import annotations

ART_BASE = 16 * 1024 * 1024
SRAM_BYTES = 16 * 1024 * 1024


class SramEngine:
    def __init__(self) -> None:
        self.mem = bytearray(64 * 1024 * 1024)
        self.loaded_bytes = 0  # last ASET payload size (MEM report / debug)

    def clear(self) -> None:
        self.mem[ART_BASE:ART_BASE+SRAM_BYTES] = bytes(SRAM_BYTES)
        self.loaded_bytes = 0

    def load(self, payload: bytes, base: int = 0) -> None:
        """Stream an ASET payload into the bank (RUN overwrites in place)."""
        if base < 0 or base + len(payload) > SRAM_BYTES:
            raise ValueError(
                f"ASET payload {len(payload)} bytes exceeds 16 MiB art bank"
            )
        self.mem[ART_BASE+base : ART_BASE+base+len(payload)] = payload
        self.loaded_bytes = len(payload)

    def view(self, off: int, length: int) -> memoryview:
        """Zero-copy window for the blitter (bounds-clamped)."""
        off = max(0, int(off))
        end = min(SRAM_BYTES, off + max(0, int(length)))
        return memoryview(self.mem)[ART_BASE+off:ART_BASE+end]

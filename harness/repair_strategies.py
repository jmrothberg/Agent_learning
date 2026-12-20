"""Retrieve general repair advice from local memory without consuming model calls."""
import json
import logging
import re
from functools import lru_cache
from pathlib import Path

_MEMORY = Path(__file__).resolve().parents[1] / "memory" / "repair_strategies.jsonl"


@lru_cache(maxsize=1)
def _read(path, modified):
    rules = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            signals, advice = row["signals"], row["advice"]
            if (not isinstance(signals, list) or not all(isinstance(s, str) for s in signals)
                    or not isinstance(advice, str) or not advice.strip()):
                raise ValueError
            rules.append((frozenset(signals), advice))
        except (KeyError, TypeError, ValueError):
            logging.getLogger(__name__).warning("Skipping invalid repair rule at %s:%s", path, number)
    return rules


def repair_guidance(evidence, *, repeated=False, regression=False, syntax=False):
    """Only use failure evidence for routing. Never echo it as an instruction."""
    try:
        rules = _read(_MEMORY, _MEMORY.stat().st_mtime_ns)
    except (OSError, UnicodeError):
        return ""
    signals = {"always"}
    if repeated:
        signals.add("repeat")
    if regression:
        signals.add("regression")
    if syntax or re.search(r"syntaxerror|unexpected token|unexpected end of input|parse error", evidence, re.I):
        signals.add("syntax")
    else:
        if re.search(r"(?:type|reference|range)error|is not a function|is not defined", evidence, re.I):
            signals.add("runtime")
        else:
            signals.add("behavior")
        if re.search(r"\b(empty|zero|negative|boundary|index|length|range|first|last|0)\b", evidence, re.I):
            signals.add("boundary")
        if re.search(r"\b(state|reset|restart|repeated|twice|stale|mutat\w*|again|initial\w*)\b", evidence, re.I):
            signals.add("state")
    selected = [advice for triggers, advice in rules if triggers & signals]
    return "Repair checklist:\n- " + "\n- ".join(selected) + "\n\n" if selected else ""

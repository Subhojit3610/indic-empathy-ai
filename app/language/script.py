"""Unicode-range script detector with ZWJ/ZWNJ and NFKC handling."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Literal

ScriptName = Literal[
    "Devanagari",
    "Bengali",
    "Tamil",
    "Telugu",
    "Latin",
    "Other",
]

_JOINERS = frozenset({"\u200c", "\u200d"})
_TOKEN_SEPARATORS = ("\u200b", "\ufeff")


@dataclass(frozen=True)
class TokenScript:
    """Detected script for a single normalized token."""

    token: str
    script: ScriptName


@dataclass(frozen=True)
class ScriptDetectionResult:
    """Output of script detection across tokens and full text."""

    tokens: tuple[TokenScript, ...]
    dominant_script: ScriptName
    is_mixed: bool
    scripts_present: frozenset[ScriptName]


def _classify_script_char(ch: str) -> ScriptName | None:
    """Return script for letters/combining marks; return None for digits, punctuation, etc."""
    if not ch or ch in _JOINERS:
        return None
    category = unicodedata.category(ch)
    if not category.startswith(("L", "M")):
        return None

    cp = ord(ch)
    if (0x0900 <= cp <= 0x097F) or (0xA8E0 <= cp <= 0xA8FF):
        return "Devanagari"
    if 0x0980 <= cp <= 0x09FF:
        return "Bengali"
    if 0x0B80 <= cp <= 0x0BFF:
        return "Tamil"
    if 0x0C00 <= cp <= 0x0C7F:
        return "Telugu"
    if (
        (0x0041 <= cp <= 0x005A)
        or (0x0061 <= cp <= 0x007A)
        or (0x00C0 <= cp <= 0x00FF and cp not in (0x00D7, 0x00F7))
        or (0x0100 <= cp <= 0x024F)
    ):
        return "Latin"
    return "Other"


def _strip_edge_non_script(chunk: str) -> str:
    """Trim leading/trailing digits, punctuation, and symbols while preserving Indic marks."""
    start = 0
    end = len(chunk)
    while start < end and _classify_script_char(chunk[start]) is None:
        start += 1
    while end > start and _classify_script_char(chunk[end - 1]) is None:
        end -= 1
    return chunk[start:end]


def _pick_dominant(counts: dict[ScriptName, int], order: list[ScriptName]) -> ScriptName:
    """Choose the script with highest character count, breaking ties by first occurrence."""
    if not counts:
        return "Other"
    order_rank = {script: idx for idx, script in enumerate(order)}
    return max(counts, key=lambda s: (counts[s], -order_rank[s]))


def detect_script(text: str) -> ScriptDetectionResult:
    """Detect per-token scripts, dominant script, and multi-script mixing."""
    normalized = unicodedata.normalize("NFKC", text or "")
    for sep in _TOKEN_SEPARATORS:
        normalized = normalized.replace(sep, " ")

    global_counts: dict[ScriptName, int] = {}
    global_order: list[ScriptName] = []
    token_results: list[TokenScript] = []

    for raw_chunk in normalized.split():
        cleaned_token = _strip_edge_non_script(raw_chunk)
        if not cleaned_token:
            continue

        tok_counts: dict[ScriptName, int] = {}
        tok_order: list[ScriptName] = []
        for ch in cleaned_token:
            script = _classify_script_char(ch)
            if script is None:
                continue
            if script not in tok_counts:
                tok_order.append(script)
            tok_counts[script] = tok_counts.get(script, 0) + 1
            if script not in global_counts:
                global_order.append(script)
            global_counts[script] = global_counts.get(script, 0) + 1

        if tok_counts:
            token_results.append(
                TokenScript(
                    token=cleaned_token,
                    script=_pick_dominant(tok_counts, tok_order),
                )
            )

    scripts_present = frozenset(global_counts)
    return ScriptDetectionResult(
        tokens=tuple(token_results),
        dominant_script=_pick_dominant(global_counts, global_order),
        is_mixed=len(scripts_present) >= 2,
        scripts_present=scripts_present,
    )

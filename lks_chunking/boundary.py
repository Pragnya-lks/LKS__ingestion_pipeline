"""Stage 2a: Case boundary detection (Section 6).

Reporter volumes frequently begin a new case mid-page, so a page is never a
safe boundary. We scan the normalised block stream for the party/versus/coram
signature and split into independent judgment segments.
"""
from __future__ import annotations

import re
from typing import List, Tuple

from .lexicon import DISPOSAL_CUE
from .models import Block

_VERSUS = re.compile(r"^\s*(v\.?|vs\.?|versus)\s*$", re.IGNORECASE)
_CORAM = re.compile(r"(\bC\.?\s?J\.?I?\b|\bJ\.?J\.?\b|\bJ\.\s*\])")
_CITATION = re.compile(r"(\[\d{4}\]\s+\d+\s+S\.?\s?C\.?\s?R\.?|\d{4}\s+INSC\s+\d+)")


def _is_centred_caps(b: Block) -> bool:
    t = b.text.strip()
    if not t or len(t) > 160:
        return False
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return False
    upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
    titleish = t == t.title() or upper_ratio > 0.6
    return (b.centered or b.btype == "heading_candidate") and titleish


def _find_candidates(blocks: List[Block]) -> List[int]:
    """Indices where a party block signature opens a candidate boundary."""
    cands: List[int] = []
    for i, b in enumerate(blocks):
        if not _VERSUS.match(b.text):
            continue
        # a centred caps block within the 5 blocks before, and one after
        before = any(_is_centred_caps(blocks[j]) for j in range(max(0, i - 5), i))
        after = any(_is_centred_caps(blocks[j])
                    for j in range(i + 1, min(len(blocks), i + 6)))
        if not (before and after):
            continue
        # confirm: coram or citation within next 15 blocks
        window = " ".join(blocks[j].text for j in range(i, min(len(blocks), i + 15)))
        if _CORAM.search(window) or _CITATION.search(window):
            # boundary opens at the first centred caps block at/above i
            start = i
            for j in range(i - 1, max(-1, i - 6), -1):
                if _is_centred_caps(blocks[j]):
                    start = j
                else:
                    break
            cands.append(start)
    return cands


def _tail_has_operative(blocks: List[Block]) -> bool:
    tail = blocks[-max(1, len(blocks) // 10):]
    return any(DISPOSAL_CUE.search(b.text) for b in tail)


def detect_boundaries(blocks: List[Block]) -> List[Tuple[int, int]]:
    """Return inclusive (start_block, end_block) spans, one per judgment.

    Implements the Section 6 false-boundary guard: if the judgment that would
    be *closed* by a boundary has no operative cue near its tail, the boundary
    is treated as false and merged back.
    """
    if not blocks:
        return []
    starts = sorted(set(_find_candidates(blocks)))
    if not starts or starts[0] != 0:
        starts = [0] + starts

    # Build provisional segments, then apply the operative merge-back guard.
    confirmed = [starts[0]]
    for s in starts[1:]:
        prev_start = confirmed[-1]
        prev_seg = blocks[prev_start:s]
        if len(prev_seg) < 8 or not _tail_has_operative(prev_seg):
            continue  # false boundary -> merge back (skip this start)
        confirmed.append(s)

    spans: List[Tuple[int, int]] = []
    for k, s in enumerate(confirmed):
        end = (confirmed[k + 1] - 1) if k + 1 < len(confirmed) else (len(blocks) - 1)
        spans.append((s, end))
    return spans

"""Stage 2e: Chunk composition (Section 8.3).

Small-to-big scheme compatible with the existing LKS retrieval stack:
  * big   -- greedy pack of consecutive units within one zone and one role
            family; target 1,400-1,900 chars, hard max 2,048; a unit larger
            than the max becomes its own oversize big chunk; never cross the
            Z7->Z12 gate (units are already gated, and we never merge across
            zones, so the gate is respected structurally).
  * small -- contiguous sentence windows inside a big chunk, hard max 256;
            every small carries parent_uuid of its big chunk. Concatenated
            small chunks reproduce the big chunk text exactly (invariant V4).

No character overlap is added (Section 8.3): continuity is structural.
"""
from __future__ import annotations

import re
import uuid
from typing import List, Optional, Tuple

from .models import Chunk, Unit

BIG_TARGET_MIN, BIG_TARGET_MAX, BIG_HARD_MAX = 1400, 1900, 2048
SMALL_HARD_MAX = 256
_JOIN = "\n\n"
_SMALL_BOUNDARY = re.compile(r"(?<=[.;:?!])\s+")


def _uuid() -> str:
    return str(uuid.uuid4())


def _role_family(u: Unit) -> Optional[str]:
    return u.role


def _para_range(units: List[Unit]) -> Optional[str]:
    nums = [u.para_no for u in units if u.para_no]
    if not nums:
        return None
    return nums[0] if len(nums) == 1 else f"{nums[0]} to {nums[-1]}"


def _pack_big(units: List[Unit]) -> List[List[Unit]]:
    """Greedy pack consecutive units sharing zone + role family."""
    groups: List[List[Unit]] = []
    cur: List[Unit] = []
    cur_len = 0
    for u in units:
        ulen = len(u.text)
        if ulen > BIG_HARD_MAX:                 # oversize unit -> its own big chunk
            if cur:
                groups.append(cur); cur, cur_len = [], 0
            groups.append([u])
            continue
        compatible = (cur and cur[-1].zone == u.zone
                      and _role_family(cur[-1]) == _role_family(u))
        if cur and (not compatible or cur_len + len(_JOIN) + ulen > BIG_HARD_MAX):
            groups.append(cur); cur, cur_len = [], 0
        cur.append(u)
        cur_len += (len(_JOIN) if cur_len else 0) + ulen
    if cur:
        groups.append(cur)
    return groups


def _small_windows(text: str, max_len: int) -> List[Tuple[int, int]]:
    """Contiguous [start,end) spans covering ``text``, cut at sentence ends,
    each <= max_len (hard-split only when a single sentence is longer)."""
    if not text:
        return [(0, 0)]
    # candidate cut points = ends of sentence-boundary whitespace runs
    cuts = [m.end() for m in _SMALL_BOUNDARY.finditer(text)]
    cuts.append(len(text))
    spans: List[Tuple[int, int]] = []
    start = 0
    last_cut = 0
    for c in cuts:
        if c - start <= max_len:
            last_cut = c
            continue
        # adding this sentence overflows; close at the last good cut
        if last_cut > start:
            spans.append((start, last_cut))
            start = last_cut
        # hard-split any single oversize sentence
        while c - start > max_len:
            spans.append((start, start + max_len))
            start += max_len
        last_cut = c
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _unit_spans(units: List[Unit]) -> List[Tuple[int, int, str]]:
    spans, pos = [], 0
    for i, u in enumerate(units):
        if i:
            pos += len(_JOIN)
        spans.append((pos, pos + len(u.text), u.unit_id))
        pos += len(u.text)
    return spans


def compose_chunks(units: List[Unit], log=print) -> List[Chunk]:
    chunks: List[Chunk] = []
    for group in _pack_big(units):
        text = _JOIN.join(u.text for u in group)
        oversize = len(text) > BIG_HARD_MAX
        big = Chunk(uuid=_uuid(), level="big", zone=group[0].zone,
                    unit_ids=[u.unit_id for u in group], text=text,
                    parent_uuid=None, para_range=_para_range(group), oversize=oversize)
        chunks.append(big)

        uspans = _unit_spans(group)
        for (s, e) in _small_windows(text, SMALL_HARD_MAX):
            piece = text[s:e]
            ids = [uid for (us, ue, uid) in uspans if us < e and ue > s] or big.unit_ids[:1]
            chunks.append(Chunk(uuid=_uuid(), level="small", zone=big.zone,
                                unit_ids=ids, text=piece, parent_uuid=big.uuid,
                                para_range=big.para_range))
    n_big = sum(1 for c in chunks if c.level == "big")
    log(f"[chunks] composed {n_big} big + {len(chunks) - n_big} small chunk(s)")
    return chunks

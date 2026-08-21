"""Stage 2f: Self-verification invariants and confidence (Section 10).

Hard invariants (V1,V2,V3,V4,V8,V9,V10) block emission and route to review.
Soft invariants (V5,V6,V7) are recorded and lower confidence. Confidence is a
weighted score; judgments below 0.85 set review_required.
"""
from __future__ import annotations

import re
from typing import Dict, List

from .lexicon import CITATION_PATTERNS
from .models import Block, Chunk, Unit

HARD = {"V1", "V2", "V3", "V4", "V8", "V9", "V10"}
_GROUNDED_FIELDS = ["appellant", "respondent", "other_parties", "court", "judge",
                    "case_number", "neutral_citation", "journal_citation",
                    "catchwords", "acts_referred", "keywords"]
_WS = re.compile(r"\s+")


def _n(s: str) -> str:
    return _WS.sub(" ", s or "").strip()


def verify(blocks: List[Block], units: List[Unit], chunks: List[Chunk],
           meta: dict) -> dict:
    failures: List[str] = []

    # --- coverage / non-header char base -----------------------------------
    non_header = [b for b in blocks
                  if b.btype not in ("running_header", "page_number", "marginal_note")]
    doc_chars = sum(len(_n(b.text)) for b in non_header) or 1
    unit_chars = sum(len(_n(u.text)) for u in units)
    coverage_pct = min(100.0, round(unit_chars / doc_chars * 100, 1))

    # V1 coverage + no duplicate body text
    body_texts = [_n(u.text) for u in units if u.zone == "Z12_BODY"]
    dup = len(body_texts) != len(set(body_texts))
    if coverage_pct < 99.5 or dup:
        failures.append("V1")

    # V2 order monotone + numbered paragraphs increasing
    if not _monotone(units) or not _paras_increasing(units):
        failures.append("V2")

    # V3 gate
    if not _gate_ok(units):
        failures.append("V3")

    # V4 chunk integrity
    if not _chunks_ok(chunks):
        failures.append("V4")

    # V5 footnotes (soft) -- markers vs footnote texts
    if not _footnotes_ok(blocks):
        failures.append("V5")

    # V6 pinpoints (soft)
    if not _pinpoints_ok(units):
        failures.append("V6")

    # V7 citations (soft)
    if not _citations_ok(blocks, meta):
        failures.append("V7")

    # V8 exactly one Z13 within final 10% of units
    if not _operative_ok(units):
        failures.append("V8")

    # V9 grounding
    if not _grounding_ok(blocks, meta):
        failures.append("V9")

    # V10 Z15 budget < 0.5%
    z15_chars = sum(len(_n(b.text)) for b in blocks if b.zone == "Z15_UNCLASSIFIED")
    if z15_chars / doc_chars * 100 >= 0.5:
        failures.append("V10")

    hard_fail = [f for f in failures if f in HARD]
    soft_fail = [f for f in failures if f not in HARD]
    confidence = round(max(0.0, 0.99 - 0.15 * len(hard_fail) - 0.04 * len(soft_fail)), 4)
    review = bool(hard_fail) or confidence < 0.85

    return {
        "coverage_pct": coverage_pct,
        "invariant_failures": failures,
        "confidence": confidence,
        "review_required": review,
    }


def _monotone(units: List[Unit]) -> bool:
    last = (-1, -1)
    for u in units:
        span = u.block_span or [0, 0]
        key = (u.page, span[0])
        if key < last:
            return False
        last = key
    return True


def _paras_increasing(units: List[Unit]) -> bool:
    nums = [int(u.para_no) for u in units if u.para_no and u.para_no.isdigit()]
    for a, b in zip(nums, nums[1:]):
        if b < a:                       # strictly non-decreasing; source may skip up
            return False
    return True


def _gate_ok(units: List[Unit]) -> bool:
    gate = next((i for i, u in enumerate(units)
                 if u.zone in ("Z12_BODY", "Z13_OPERATIVE")), None)
    if gate is None:
        return True
    if any(u.zone == "Z7_HEADNOTE" for u in units[gate:]):
        return False
    if any(u.zone in ("Z12_BODY", "Z13_OPERATIVE") for u in units[:gate]):
        return False
    return True


def _chunks_ok(chunks: List[Chunk]) -> bool:
    bigs = {c.uuid: c for c in chunks if c.level == "big"}
    # every small maps to exactly one big
    order: Dict[str, List[str]] = {u: [] for u in bigs}
    for c in chunks:
        if c.level == "small":
            if c.parent_uuid not in bigs:
                return False
            order[c.parent_uuid].append(c.text)
        if c.level == "small" and len(c.text) > 256:
            return False
        if c.level == "big" and len(c.text) > 2048 and not c.oversize:
            return False
    # concatenated smalls reproduce big text
    for uid, big in bigs.items():
        if order[uid] and "".join(order[uid]) != big.text:
            return False
    return True


def _footnotes_ok(blocks: List[Block]) -> bool:
    markers = sum(len(re.findall(r"[⁰-₟\*]", b.text))
                  for b in blocks if b.btype != "footnote")
    foot = sum(1 for b in blocks if b.btype == "footnote")
    return True if markers == 0 and foot == 0 else foot > 0 or markers == 0


def _pinpoints_ok(units: List[Unit]) -> bool:
    anchors = set()
    for u in units:
        anchors.update(u.anchors)
        if u.para_no:
            anchors.add(u.para_no)
    for u in units:
        for p in u.pinpoints:
            if "Para" in p:
                num = re.search(r"\d+", p)
                if num and num.group(0) not in anchors:
                    return False
    return True


def _citations_ok(blocks: List[Block], meta: dict) -> bool:
    distinct = set()
    for b in blocks:
        for pat in CITATION_PATTERNS:
            for m in pat.finditer(b.text):
                distinct.add(_n(m.group(0)))
    return len(meta.get("citations", [])) >= max(0, len(distinct) - 1)


def _operative_ok(units: List[Unit]) -> bool:
    idx = [i for i, u in enumerate(units) if u.zone == "Z13_OPERATIVE"]
    if not idx:
        return False
    # contiguous single zone, sitting in the final 10% of units
    if idx != list(range(idx[0], idx[-1] + 1)):
        return False
    return idx[0] >= int(len(units) * 0.9) - 1 if units else False


def _grounding_ok(blocks: List[Block], meta: dict) -> bool:
    doc = _n(" ".join(b.text for b in blocks)).lower()
    for f in _GROUNDED_FIELDS:
        v = meta.get(f)
        vals = v if isinstance(v, list) else ([v] if isinstance(v, str) else [])
        for s in vals:
            if isinstance(s, str) and _n(s) and _n(s).lower() not in doc:
                return False
    return True

"""Stage 2b: Zone segmentation (Section 7).

A forward state machine over the block stream with an ordering prior, a cue
lexicon (deterministic pass), a style-compatible continuation rule, a
constrained LLM fallback, the Z12 hard gate, and tail-scan Z13 detection.
"""
from __future__ import annotations

import re
from typing import List, Optional

from .lexicon import (CUES, DISPOSAL_CUE, STATUTE_IN_CATCHWORD)
from .models import Block
from .taxonomy import ZONE_ORDER

# Zones reachable by a *backward* transition (Section 7.2).
_BACKWARD_OK = {"Z14_BACK_MATTER", "Z4_DATE_LINE", "Z1_CITATION_BLOCK"}
_DASH = re.compile(r"[—–]|--|\s-\s")


def _dash_count(text: str) -> int:
    return len(_DASH.findall(text))


def _cue_zone(block: Block, allowed: List[str]) -> Optional[str]:
    """First zone in ``allowed`` (ascending order) whose cue matches the block."""
    for z in allowed:
        if z == "Z6_CATCHWORDS":
            if block.italic and _dash_count(block.text) >= 3 and \
                    STATUTE_IN_CATCHWORD.search(block.text):
                return z
            continue
        for pat in CUES.get(z, []):
            if pat.search(block.text):
                return z
    return None


def _style_compatible(a: Block, b: Block) -> bool:
    return (a.centered == b.centered and a.italic == b.italic
            and abs(a.indent - b.indent) <= 1 and a.btype == b.btype)


def _allowed_zones(state_order: int, gate_open: bool) -> List[str]:
    """Zones the machine may transition to from the current state."""
    zones = sorted(ZONE_ORDER, key=lambda z: ZONE_ORDER[z])
    out = []
    for z in zones:
        o = ZONE_ORDER[z]
        forward = o >= state_order
        back_ok = z in _BACKWARD_OK
        if not (forward or back_ok):
            continue
        # Hard gate: Z13 can never open before the gate; Z12 *is* the gate
        # opener (its cue -- JUDGMENT/ORDER/authorship/numbered "1." -- is what
        # opens the gate), so Z12 must remain testable by the cue pass.
        if not gate_open and z == "Z13_OPERATIVE":
            continue
        if gate_open and o <= ZONE_ORDER["Z11_APPEARANCES"] and z != "Z1_CITATION_BLOCK":
            continue                 # after gate: no headnote/front zones
        out.append(z)
    return out


def segment_zones(blocks: List[Block], llm=None, log=print) -> List[Block]:
    """Assign ``block.zone`` for every block in one judgment segment (in place)."""
    # 1. Isolate running headers / page numbers out of the main stream.
    main: List[Block] = []
    for b in blocks:
        if b.btype in ("running_header", "page_number"):
            b.zone = None
            continue
        if b.btype == "marginal_note":
            # Section 7.2: Z4 marginal dates are a permitted backward element.
            if any(p.search(b.text) for p in CUES["Z4_DATE_LINE"]):
                b.zone = "Z4_DATE_LINE"
            else:
                b.zone = None
            continue
        main.append(b)

    state_order = 1
    gate_open = False
    prev: Optional[Block] = None
    fallback_calls = 0

    for k, b in enumerate(main):
        if b.btype == "footnote":
            b.zone = "Z14_BACK_MATTER"       # backward transition allowed
            prev = b
            continue

        allowed = _allowed_zones(state_order, gate_open)
        z = _cue_zone(b, allowed)
        via_cue = z is not None

        if z is None and prev is not None and prev.zone and _style_compatible(b, prev):
            z = prev.zone                     # continuation rule
        if z is None and gate_open:
            # After the gate the body runs contiguously; an uncued block (a
            # quoted extract, a later numbered paragraph) stays BODY, never
            # HEADNOTE (Section 7.2 gate). Z13 is still recovered by cue / tail.
            z = "Z12_BODY"
        if z is None:
            # pre-gate ambiguous block -> constrained reasoning fallback (7.2)
            if llm is not None:
                nxt = main[k + 1].text if k + 1 < len(main) else ""
                pv = prev.text if prev is not None else ""
                cur_state = next((zz for zz, o in ZONE_ORDER.items()
                                  if o == state_order), "Z1_CITATION_BLOCK")
                z = llm.classify_zone(b.text, pv, nxt, cur_state)
                fallback_calls += 1
            z = z or "Z15_UNCLASSIFIED"

        # The Z12 gate only *opens* on a genuine deterministic Z12 cue.
        if z == "Z12_BODY" and via_cue:
            gate_open = True
        # Continuation / fallback may never invent BODY before the gate, nor
        # HEADNOTE after it (invariant V3).
        if not via_cue and not gate_open and z in ("Z12_BODY", "Z13_OPERATIVE"):
            z = "Z15_UNCLASSIFIED"
        if not via_cue and gate_open and z == "Z7_HEADNOTE":
            z = "Z15_UNCLASSIFIED"

        b.zone = z
        o = ZONE_ORDER[z]
        # Z15 (unclassified) holds the current state; it must never advance the
        # machine and lock out the zones that legitimately follow.
        if z != "Z15_UNCLASSIFIED":
            if o > state_order and z not in _BACKWARD_OK:
                state_order = o
            elif via_cue and o >= state_order:
                state_order = o
        prev = b

    _fix_party_names(main)
    _detect_operative(main)
    if fallback_calls:
        log(f"[segment] reasoning fallback used on {fallback_calls} block(s)")
    return blocks


def _fix_party_names(main: List[Block]) -> None:
    """A centred caps block sitting just before the versus marker (often left in
    Z1 by the citation-continuation rule) is really a party line -> Z2."""
    versus = re.compile(r"^\s*(v\.?|vs\.?|versus)\s*$", re.IGNORECASE)
    for i, b in enumerate(main):
        if b.zone == "Z2_PARTIES" and versus.match(b.text):
            for j in range(i - 1, max(-1, i - 3), -1):
                nb = main[j]
                if nb.zone in ("Z1_CITATION_BLOCK", "Z2_PARTIES") and \
                        (nb.centered or nb.btype == "heading_candidate") and \
                        not re.search(r"S\.?C\.?R\.?|INSC", nb.text):
                    nb.zone = "Z2_PARTIES"
                else:
                    break


def _detect_operative(main: List[Block]) -> None:
    """Section 7.2 tail scan: the disposal sentence and everything after it up
    to Z14 becomes Z13_OPERATIVE."""
    body_idx = [i for i, b in enumerate(main) if b.zone == "Z12_BODY"]
    if not body_idx:
        # bare disposal echo lines with no body still get an operative zone
        for b in main:
            if b.zone not in ("Z14_BACK_MATTER",) and DISPOSAL_CUE.search(b.text):
                b.zone = "Z13_OPERATIVE"
        return
    tail = body_idx[-min(10, len(body_idx)):]
    hit = None
    for i in tail:
        if DISPOSAL_CUE.search(main[i].text):
            hit = i
            break
    if hit is None:
        return
    for i in range(hit, len(main)):
        if main[i].zone == "Z14_BACK_MATTER":
            continue
        if main[i].zone in ("Z12_BODY", "Z13_OPERATIVE"):
            main[i].zone = "Z13_OPERATIVE"

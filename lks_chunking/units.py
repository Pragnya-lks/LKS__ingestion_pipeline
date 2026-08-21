"""Stage 2d: Semantic unit construction and role tagging (Section 8.2).

The semantic unit is the atomic quantum of text; chunks are built only from
whole units. Rules are applied in the spec's priority order:
  1. Numbered paragraph rule
  2. Unnumbered reconstruction rule (split >2,000 chars at sentence boundaries)
  3. Quotation glue rule (quotes never open a unit; split with [Quote continued])
  4. Headnote unit rule (one unit per Held clause / issue paragraph)
  5. Role tagging (closed set; deterministic cues then constrained reasoning)
"""
from __future__ import annotations

import re
from typing import List, Optional

from .lexicon import (DISPOSAL_CUE, PARA_NO_PATTERN, PINPOINT_PATTERN,
                      RHETORICAL_TURNS, SECTION_PATTERN, ACT_PATTERN,
                      CITATION_PATTERNS)
from .models import Block, Unit

UNIT_SOFT_MAX = 2000        # Section 8.2.2 split threshold
UNIT_HARD_MAX = 2048        # Section 8.3 big hard max

_SENT = re.compile(r"(?<=[.;:?!])\s+(?=[\"'(\[A-Z0-9])")
_HELD = re.compile(r"(Held(?:\s+further)?[,:\s]|HELD\s*:|\((?:i|ii|iii|iv|v|vi|vii|viii|ix|x)\))")


class _Counter:
    def __init__(self) -> None:
        self.n = 0

    def next(self) -> str:
        self.n += 1
        return f"u{self.n:03d}"


def _sentences(text: str) -> List[str]:
    parts = _SENT.split(text.strip())
    return [p for p in parts if p.strip()]


def _pack_sentences(text: str, max_len: int) -> List[str]:
    """Greedy sentence packing, preferring breaks near rhetorical-turn cues."""
    sents = _sentences(text)
    out, cur = [], ""
    for s in sents:
        starts_turn = any(s.lstrip().startswith(t) for t in RHETORICAL_TURNS)
        if cur and (len(cur) + 1 + len(s) > max_len or (starts_turn and len(cur) > max_len * 0.5)):
            out.append(cur.strip())
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur.strip():
        out.append(cur.strip())
    return out or [text]


def _pinpoints(text: str) -> List[str]:
    return PINPOINT_PATTERN.findall(text)


# --- role tagging ----------------------------------------------------------
def _deterministic_role(text: str, is_quote: bool) -> Optional[str]:
    t = text.lower()
    if "leave granted" in t or "leave is granted" in t:
        return "procedural_history"
    if "on behalf of the appellant" in t or "learned counsel for the appellant" in t:
        return "submissions_appellant"
    if "on behalf of the respondent" in t or "learned counsel for the respondent" in t:
        return "submissions_respondent"
    if is_quote and (SECTION_PATTERN.search(text) or ACT_PATTERN.search(text)):
        return "statute_extract"
    if DISPOSAL_CUE.search(text):
        return "direction" if ("direct" in t or "remand" in t) else "conclusion"
    if any(c.search(text) for c in CITATION_PATTERNS):
        return "precedent_discussion"
    if ("the question" in t and "arises" in t) or "issue for consideration" in t:
        return "issue_framing"
    if "it was argued" in t or "it was contended" in t or "it was urged" in t:
        return "submissions_appellant"
    return None


def _assign_role(unit: Unit, prev_role: Optional[str], llm) -> None:
    if unit.zone not in ("Z12_BODY", "Z13_OPERATIVE"):
        return
    role = _deterministic_role(unit.text, unit.is_quote)
    if role is None and llm is not None:
        role = llm.classify_role(unit.text, prev_role)
    unit.role = role or "reasoning"     # positional fallback keeps role coverage 100%


# --- unit builders ---------------------------------------------------------
def _mk(counter, zone, text, page, block_span, **kw) -> Unit:
    return Unit(unit_id=counter.next(), zone=zone, text=text.strip(), page=page,
                block_span=block_span, pinpoints=_pinpoints(text), **kw)


def _split_quote_unit(counter, zone, text, page, span, para_no) -> List[Unit]:
    """Quotation glue overflow: split inside the quote, repeat a continuation
    header, mark is_quote true (Section 8.2.3)."""
    if len(text) <= UNIT_HARD_MAX:
        return [_mk(counter, zone, text, page, span, para_no=para_no,
                    is_quote=("\n" in text or len(text) > 400))]
    parts = _pack_sentences(text, UNIT_HARD_MAX - 40)
    out = []
    tag = f" [Quote continued, para {para_no}]" if para_no else " [Quote continued]"
    for i, p in enumerate(parts):
        body = p if i == 0 else (tag.strip() + " " + p)
        out.append(_mk(counter, zone, body, page, span, para_no=para_no, is_quote=True))
    return out


def _body_units(blocks: List[Block], counter) -> List[Unit]:
    numbered = any(PARA_NO_PATTERN.match(b.text) for b in blocks)
    units: List[Unit] = []
    if numbered:
        cur_text, cur_no, cur_page, first_idx = None, None, None, None
        for b in blocks:
            m = PARA_NO_PATTERN.match(b.text)
            if m and b.btype != "quote_candidate":
                if cur_text is not None:
                    units += _emit_body(counter, cur_text, cur_no, cur_page,
                                        [first_idx, b.index - 1])
                cur_text, cur_no, cur_page, first_idx = b.text, m.group(1), b.page, b.index
            else:
                if cur_text is None:
                    cur_text, cur_page, first_idx = b.text, b.page, b.index
                else:
                    cur_text = f"{cur_text}\n{b.text}"
        if cur_text is not None:
            units += _emit_body(counter, cur_text, cur_no, cur_page,
                                [first_idx, blocks[-1].index])
    else:
        # Unnumbered reconstruction; quotes glue to the previous typographic para.
        cur_text, cur_page, first_idx = None, None, None
        for b in blocks:
            if b.btype == "quote_candidate" and cur_text is not None:
                cur_text = f"{cur_text}\n{b.text}"
                continue
            if cur_text is not None:
                units += _emit_body(counter, cur_text, None, cur_page, [first_idx, b.index - 1])
            cur_text, cur_page, first_idx = b.text, b.page, b.index
        if cur_text is not None:
            units += _emit_body(counter, cur_text, None, cur_page, [first_idx, blocks[-1].index])
    return units


def _emit_body(counter, text, para_no, page, span) -> List[Unit]:
    has_quote = "\n" in text and len(text) > 400
    if len(text) > UNIT_HARD_MAX:
        if has_quote:
            return _split_quote_unit(counter, "Z12_BODY", text, page, span, para_no)
        parts = _pack_sentences(text, UNIT_SOFT_MAX)
        return [_mk(counter, "Z12_BODY", p, page, span, para_no=(para_no if i == 0 else None))
                for i, p in enumerate(parts)]
    return [_mk(counter, "Z12_BODY", text, page, span, para_no=para_no, is_quote=has_quote)]


def _headnote_units(blocks: List[Block], counter) -> List[Unit]:
    """One unit per Held clause; issue narration one unit per paragraph."""
    units: List[Unit] = []
    for b in blocks:
        text = b.text
        if _HELD.search(text):
            # split so each Held / enumerated clause is its own unit
            pieces = re.split(r"(?=Held(?:\s+further)?[,:\s]|HELD\s*:|\((?:i|ii|iii|iv|v|vi|vii|viii|ix|x)\))", text)
            for p in pieces:
                if p.strip():
                    units.append(_mk(counter, "Z7_HEADNOTE", p, b.page, [b.index, b.index]))
        else:
            units.append(_mk(counter, "Z7_HEADNOTE", text, b.page, [b.index, b.index]))
    return units


def _generic_units(zone: str, blocks: List[Block], counter) -> List[Unit]:
    units: List[Unit] = []
    for b in blocks:
        if b.btype == "quote_candidate" and units and units[-1].zone == zone:
            units[-1].text = f"{units[-1].text}\n{b.text}".strip()
            continue
        units.append(_mk(counter, zone, b.text, b.page, [b.index, b.index]))
    return units


def build_units(blocks: List[Block], llm=None, log=print) -> List[Unit]:
    zoned = [b for b in blocks if b.zone]
    groups: List[tuple] = []
    for b in zoned:
        if groups and groups[-1][0] == b.zone:
            groups[-1][1].append(b)
        else:
            groups.append((b.zone, [b]))

    counter = _Counter()
    units: List[Unit] = []
    for zone, bl in groups:
        if zone == "Z12_BODY":
            units += _body_units(bl, counter)
        elif zone == "Z7_HEADNOTE":
            units += _headnote_units(bl, counter)
        else:
            units += _generic_units(zone, bl, counter)

    prev_role = None
    for u in units:
        _assign_role(u, prev_role, llm)
        if u.role:
            prev_role = u.role
    log(f"[units] built {len(units)} semantic unit(s)")
    return units

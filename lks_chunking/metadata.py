"""Stage 2c: Metadata extraction (Section 8.1).

Deterministic first, constrained reasoning second. Every emitted string value
is a verbatim substring of the source (invariant V9) except normalised dates
and the normalised result. LLM-supplied values are accepted only when they are
themselves grounded (verbatim substrings).
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from .lexicon import (ACT_PATTERN, AUTHORSHIP_FORMULA, CITATION_PATTERNS,
                      SECTION_PATTERN, TREATMENTS)
from .models import Block, Unit

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
_NEUTRAL = re.compile(r"\b(\d{4}\s+INSC\s+\d+)\b")
_JOURNAL = re.compile(r"(\[\d{4}\]\s+\d*\s*S\.?\s?C\.?\s?R\.?\s+\d+)")
_ELT = re.compile(r"(\d{4}\s*\(\d+\)\s*E\.?L\.?T\.?\s+\d+)")
_VERSUS = re.compile(r"\b(v\.?|vs\.?|versus)\b", re.IGNORECASE)


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _units_in(units: List[Unit], zone: str) -> List[Unit]:
    return [u for u in units if u.zone == zone]


def _first_text(units: List[Unit], zone: str) -> Optional[str]:
    us = _units_in(units, zone)
    return _norm_ws(us[0].text) if us else None


def _iso_date(text: str) -> Optional[str]:
    t = _norm_ws(text)
    m = re.search(r"(January|February|March|April|May|June|July|August|September|"
                  r"October|November|December)\.?\s+(\d{1,2})\D+(\d{4})", t, re.I)
    if m:
        return f"{int(m.group(3)):04d}-{_MONTHS[m.group(1).lower()]:02d}-{int(m.group(2)):02d}"
    m = re.search(r"(\d{1,2})\s+(January|February|March|April|May|June|July|August|"
                  r"September|October|November|December)\.?\s+(\d{4})", t, re.I)
    if m:
        return f"{int(m.group(3)):04d}-{_MONTHS[m.group(2).lower()]:02d}-{int(m.group(1)):02d}"
    m = re.search(r"(\d{4})\.?\s*(January|February|March|April|May|June|July|August|"
                  r"September|October|November|December)\.?,?\s*(\d{1,2})", t, re.I)
    if m:
        return f"{int(m.group(1)):04d}-{_MONTHS[m.group(2).lower()]:02d}-{int(m.group(3)):02d}"
    return None


_VERSUS_LINE = re.compile(r"^\s*(v\.?|vs\.?|versus)\s*$", re.IGNORECASE)


def _clean_party(s: str) -> str:
    s = _norm_ws(s)
    s = re.sub(r"^[.,;:\-\s]+", "", s)            # strip leading punctuation
    s = re.sub(r"\s*[.,;:\-]+$", "", s)
    return s


def _parties(units: List[Unit], blocks: List[Block]) -> Dict[str, List[str]]:
    """Locate the standalone versus marker in the front matter and take the
    centred party block(s) immediately around it (Section 8.1)."""
    appellant: List[str] = []
    respondent: List[str] = []
    other: List[str] = []

    vidx = None
    limit = min(len(blocks), 40)
    for i in range(limit):
        if _VERSUS_LINE.match(blocks[i].text):
            vidx = i
            break
    if vidx is not None:
        # appellant: nearest non-empty block(s) above, respondent: below
        for j in range(vidx - 1, max(-1, vidx - 4), -1):
            t = _clean_party(blocks[j].text)
            if not t:
                continue
            if re.search(r"S\.?C\.?R\.?|INSC|Appeal No|Petition|^\(", blocks[j].text):
                break
            appellant.insert(0, t)
            break
        for j in range(vidx + 1, min(len(blocks), vidx + 4)):
            raw = blocks[j].text
            if re.search(r"Appeal No|Petition|Case No|^\(", raw):
                break
            t = _clean_party(re.sub(r"\s*\(Intervener[s]?\)", "", raw))
            if not t:
                continue
            respondent.append(t)
            break
        for b in blocks[:limit]:
            for m in re.finditer(r"([A-Z][^\n(]+)\(Intervener[s]?\)", b.text):
                other.append(_norm_ws(m.group(0)))

    # fall back to Z2 units if the scan came up empty
    if not appellant and not respondent:
        z2 = "\n".join(u.text for u in _units_in(units, "Z2_PARTIES"))
        if _VERSUS.search(z2):
            parts = _VERSUS.split(z2, maxsplit=1)
            appellant = [_clean_party(parts[0])] if _clean_party(parts[0]) else []
            respondent = [_clean_party(parts[-1])] if _clean_party(parts[-1]) else []
    return {"appellant": appellant, "respondent": respondent, "other_parties": other}


def _judges(units: List[Unit], blocks: List[Block]) -> List[str]:
    coram = _units_in(units, "Z5_CORAM")
    text = " ".join(u.text for u in coram)
    if not text:
        return []
    text = re.sub(r"[\[\]()]", " ", text)
    names = re.split(r",|\band\b|&", text)
    out = []
    for n in names:
        n = _norm_ws(n).strip("* ")
        if n and len(n) > 1:
            out.append(n)
    return out


def _author_judge(blocks: List[Block], judges: List[str]) -> Optional[str]:
    for b in blocks:
        m = AUTHORSHIP_FORMULA.search(b.text)
        if m:
            return _norm_ws(m.group(1)).rstrip(".")
    # asterisk marker in coram (digital era)
    for b in blocks:
        if b.zone == "Z5_CORAM" and "*" in b.text:
            m = re.search(r"([A-Z][A-Za-z. ]+?)\*", b.text)
            if m:
                return _norm_ws(m.group(1))
    return judges[0] if judges else None


def _citations(units: List[Unit], blocks: List[Block]) -> List[dict]:
    seen: Dict[str, dict] = {}
    z8 = _units_in(units, "Z8_CASES_CITED")
    for u in z8:
        treat = next((t for t in TREATMENTS if t in u.text.lower()), None)
        for pat in CITATION_PATTERNS:
            for m in pat.finditer(u.text):
                c = _norm_ws(m.group(0))
                seen.setdefault(c, {"cited_case": None, "citation": c, "treatment": treat})
                if treat and not seen[c]["treatment"]:
                    seen[c]["treatment"] = treat
    # inline citations elsewhere
    for b in blocks:
        for pat in CITATION_PATTERNS:
            for m in pat.finditer(b.text):
                c = _norm_ws(m.group(0))
                seen.setdefault(c, {"cited_case": None, "citation": c, "treatment": None})
    return list(seen.values())


def _acts(units: List[Unit], blocks: List[Block]) -> List[str]:
    acts = []
    for b in blocks:
        if b.zone in ("Z6_CATCHWORDS", "Z9_ACTS_KEYWORDS", "Z12_BODY"):
            for m in ACT_PATTERN.finditer(b.text):
                a = _norm_ws(m.group(1))
                if a not in acts:
                    acts.append(a)
    return acts


def _catchwords(units: List[Unit]) -> List[str]:
    z6 = _units_in(units, "Z6_CATCHWORDS")
    out = []
    for u in z6:
        for part in re.split(r"[—–]|--", u.text):
            p = _norm_ws(part)
            if p:
                out.append(p)
    return out


def _keywords(units: List[Unit]) -> List[str]:
    z9 = _units_in(units, "Z9_ACTS_KEYWORDS")
    out = []
    for u in z9:
        if "keyword" in u.text.lower():
            body = re.split(r"List of Keywords\s*:?", u.text, flags=re.I)[-1]
            for part in re.split(r"[,;\n]", body):
                p = _norm_ws(part).rstrip(".")
                if p and "list of" not in p.lower():
                    out.append(p)
    return out


def _counsel(units: List[Unit]) -> Dict[str, List[str]]:
    z11 = _units_in(units, "Z11_APPEARANCES")
    res = {"appellant": [], "respondent": [], "others": []}
    for u in z11:
        text = re.sub(r"^\s*Appearances?\s+for\s+Parties\s*:?", "", u.text, flags=re.I)
        for seg in re.split(r";|\n", text):
            m = re.search(r"\bfor the\s+(appellant|petitioner|respondent|Union)", seg, re.I)
            names_part = re.split(r"\bfor the\b", seg, flags=re.I)[0]
            names = [_norm_ws(x) for x in re.split(r",", names_part) if _norm_ws(x)]
            if not names:
                continue
            if m and m.group(1).lower() in ("appellant", "petitioner"):
                res["appellant"] += names
            elif m and m.group(1).lower() == "respondent":
                res["respondent"] += names
            else:
                res["others"] += names
    return res


def _result(units: List[Unit]) -> Optional[str]:
    z13 = _units_in(units, "Z13_OPERATIVE")
    text = " ".join(u.text for u in z13).lower()
    for kw in ["partly allowed", "allowed", "dismissed", "disposed of",
               "remanded", "set aside", "quashed"]:
        if kw in text:
            return kw.title()
    return None


def _court(blocks: List[Block]) -> List[str]:
    """Return the court name as a verbatim substring of the source (invariant
    V9), preferring the fullest form actually present."""
    full = " ".join(b.text for b in blocks)
    for pat in (r"Supreme Court of India",
                r"Supreme Court",
                r"High Court of Judicature at [A-Za-z]+",
                r"High Court of [A-Za-z ]+?(?=[.,\n])"):
        m = re.search(pat, full, re.IGNORECASE)
        if m:
            return [_norm_ws(m.group(0))]
    return []


def _decision(units: List[Unit]) -> List[str]:
    return [_norm_ws(u.text) for u in _units_in(units, "Z13_OPERATIVE")]


def _head_note(units: List[Unit]) -> Optional[str]:
    parts = [u.text for u in units if u.zone in ("Z6_CATCHWORDS", "Z7_HEADNOTE")]
    return "\n".join(parts).strip() or None


def extract_metadata(units: List[Unit], blocks: List[Block], source_file: str,
                     llm=None, log=print) -> dict:
    parties = _parties(units, blocks)
    judges = _judges(units, blocks)
    z1 = " ".join(u.text for u in _units_in(units, "Z1_CITATION_BLOCK")) or \
        " ".join(b.text for b in blocks[:6])
    neutral = _NEUTRAL.search(z1)
    journal = _JOURNAL.search(z1)
    elt = _ELT.search(z1)

    # order date: the Z4 date nearest the authorship formula
    order_date = None
    for u in _units_in(units, "Z4_DATE_LINE"):
        order_date = _iso_date(u.text) or order_date
        if order_date:
            break
    if not order_date:
        for b in blocks:
            if b.zone == "Z4_DATE_LINE":
                order_date = _iso_date(b.text)
                if order_date:
                    break

    app = parties["appellant"]
    resp = parties["respondent"]
    def _tc(s: str) -> str:
        return s.title() if s.isupper() else s

    title = None
    if app and resp:
        title = f"{_tc(app[0])} vs {_tc(resp[0])}"

    meta = {
        "source_file": source_file,
        "title": title,
        "appellant": app,
        "respondent": resp,
        "other_parties": parties["other_parties"],
        "court": _court(blocks),
        "judge": judges,
        "author_judge": _author_judge(blocks, judges),
        "decision_of_court": _decision(units),
        "case_number": _first_text(units, "Z3_CASE_NUMBERS"),
        "neutral_citation": _norm_ws(neutral.group(1)) if neutral else None,
        "journal_citation": _norm_ws(journal.group(1)) if journal else None,
        "elt_journal_citation": _norm_ws(elt.group(1)) if elt else None,
        "order_date": order_date,
        "head_note": _head_note(units),
        "catchwords": _catchwords(units),
        "acts_referred": _acts(units, blocks),
        "keywords": _keywords(units),
        "citations": _citations(units, blocks),
        "counsel": _counsel(units),
        "result": _result(units),
    }

    # Optional LLM assist: fill only empty fields with GROUNDED values.
    if llm is not None:
        _llm_fill(meta, blocks, llm, log)
    return meta


def _llm_fill(meta: dict, blocks: List[Block], llm, log) -> None:
    empties = [k for k in ("appellant", "respondent", "author_judge", "case_number")
               if not meta.get(k)]
    if not empties:
        return
    front = "\n".join(b.text for b in blocks[:60])
    got = llm.extract_metadata(front)
    if not got:
        return
    norm_doc = _norm_ws(" ".join(b.text for b in blocks)).lower()

    def grounded(v: str) -> bool:
        return _norm_ws(v).lower() in norm_doc

    for k in empties:
        v = got.get(k)
        if isinstance(v, list):
            gv = [x for x in v if isinstance(x, str) and grounded(x)]
            if gv:
                meta[k] = gv
        elif isinstance(v, str) and grounded(v):
            meta[k] = v
    log("[metadata] LLM assist applied to: " + ", ".join(empties))

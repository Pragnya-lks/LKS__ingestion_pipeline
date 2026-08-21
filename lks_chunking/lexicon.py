"""Section 7.1: Cue lexicon (the deterministic pass).

High-precision regex / literal cues per zone, compiled once. Cue additions are
versioned (Section 12): the lexicon version is reported in every output.

Also exposes the citation and act/section reporter patterns used by Section 8.1
metadata extraction and invariant V7.
"""
from __future__ import annotations

import re
from typing import Dict, List, Pattern

from .config import LEXICON_VERSION

LEXICON_VERSION = LEXICON_VERSION  # re-exported for callers

_F = re.IGNORECASE

# --- Section 7.1 zone cues -------------------------------------------------
# Each zone maps to a list of compiled patterns. First hit wins (Section 7.2).
_RAW_CUES: Dict[str, List[str]] = {
    "Z1_CITATION_BLOCK": [
        r"\[\d{4}\]\s+\d+\s+S\.?\s?C\.?\s?R\.?",
        r"\b\d{4}\s+INSC\s+\d+\b",
        r"\b\d{4}\s*\(\d+\)\s*E\.?L\.?T\.?",          # ELT tax reporter
        r"\bS\.?T\.?R\.?\s+\d+\b", r"\bI\.?T\.?R\.?\s+\d+\b", r"\bG\.?S\.?T\.?L\.?\b",
    ],
    "Z2_PARTIES": [
        r"^\s*(v\.?|vs\.?|versus)\s*$",
        r"\b(Appellant|Respondent|Petitioner|Intervener)s?\b",
    ],
    "Z3_CASE_NUMBERS": [
        r"\b(Civil|Criminal)\s+Appeal\s+No", r"\bWrit\s+Petition\b", r"\bSLP\b",
        r"\bCase\s+No\.", r"of\s+\d{4}\)?\s*$", r"\bAppeal\s+No", r"\bPetition\s+No",
    ],
    "Z4_DATE_LINE": [
        r"^\s*(January|February|March|April|May|June|July|August|September|October|"
        r"November|December)\s+\d{1,2},?\s+\d{4}\s*$",
        r"^\s*\d{1,2}\s+(January|February|March|April|May|June|July|August|September|"
        r"October|November|December)\s+\d{4}\s*$",
        r"\b\d{4}\.?\s*(January|February|March|April|May|June|July|August|September|"
        r"October|November|December)\.?\s*,?\s*\d{1,2}\b",
    ],
    "Z5_CORAM": [
        r"J\.?J\.?\s*\]", r"J\.\s*\]", r"\bC\.?\s?J\.?I?\b", r"\bJ\.?J\.?\b",
        r"\bCoram\b", r"\*",  # digital-era author asterisk marker
    ],
    "Z6_CATCHWORDS": [
        r"(.*[—–\-]{1,2}.*){3,}",  # >=3 dash separators (checked with statute below)
    ],
    "Z7_HEADNOTE": [
        r"^\s*Held[,\s]", r"^\s*Held\s+further", r"^\s*HELD\s*:", r"\bHELD\b",
        r"\[Para\s+\d+\]", r"\[\d+-[A-H](-[A-H])?\]", r"^\s*Headnotes?\b",
        r"^\s*Issue\s+for\s+Consideration\b",
    ],
    "Z8_CASES_CITED": [
        r"\breferred\s+to\.?\s*$", r"\bdistinguished\.?\s*$", r"\brelied\s+on\b",
        r"\bfollowed\b", r"^\s*Case\s+Law\s+Cited\b", r"\bapproved\b", r"\boverruled\b",
    ],
    "Z9_ACTS_KEYWORDS": [r"^\s*List\s+of\s+Acts\b", r"^\s*List\s+of\s+Keywords\b"],
    "Z10_PROCEDURAL": [
        r"\bJURISDICTION\s*:", r"^\s*APPEAL\s+from", r"^\s*From\s+the\s+(final\s+)?[Jj]udgment",
        r"^\s*Case\s+Arising\s+From\b", r"\bAPPELLATE\s+JURISDICTION\b",
    ],
    "Z11_APPEARANCES": [
        r"\bfor\s+the\s+(appellant|respondent|petitioner|Union)", r"\bAdvs?\.\s+for\b",
        r"\bAttorney[.\-]General\b", r"\bfor\s+the\s+Appearing\b",
        r"\bAppearances?\s+for\s+Parties\b",
    ],
    "Z12_BODY": [
        r"^\s*The\s+Judgment\s+of\s+the\s+Court\s+was\s+delivered\s+by",
        r"^\s*JUDGMENT\s*$", r"^\s*ORDER\s*$",
        r"^\s*[A-Z][a-zA-Z.\s]+\bJ\.[,.]",          # judge surname followed by J.,
        r"^\s*1\.\s",                                # first numbered paragraph
    ],
    "Z13_OPERATIVE": [
        r"\bappeal\s+(is\s+|therefore\s+)?(allowed|dismissed|disposed)",
        r"^\s*Appeals?\s+(dismissed|allowed|disposed)\.?\s*$",
        r"^\s*Result\s+of\s+the\s+case\b", r"\bwith\s+costs\b", r"\bno\s+order\s+as\s+to\s+costs\b",
        r"\bpartly\s+allowed\b", r"\bremanded\b",
    ],
    "Z14_BACK_MATTER": [
        r"^\s*Agent\s+for\b", r"\bHeadnotes?\s+prepared\s+by\b", r"^\s*R\.\s?P\.\s*$",
    ],
}

CUES: Dict[str, List[Pattern]] = {
    z: [re.compile(p, _F) for p in pats] for z, pats in _RAW_CUES.items()
}

# Z6 needs an italic block *and* a statute pattern in addition to the dash chain.
STATUTE_IN_CATCHWORD = re.compile(r"(Act,?\s+\d{4}|ss?\.\s*\d)", _F)

# --- Reporter citation patterns (Section 8.1 citations / invariant V7) -----
CITATION_PATTERNS: List[Pattern] = [re.compile(p) for p in [
    r"\[\d{4}\]\s+\d*\s*S\.?\s?C\.?\s?R\.?\s+\d+",
    r"\[\d{4}\]\s+F\.?\s?C\.?\s?R\.?\s+\d+",
    r"\bAIR\s+\d{4}\s+SC\s+\d+",
    r"\b\d{4}\s+INSC\s+\d+",
    r"\(\d{4}\)\s+\d+\s+SCC\s+\d+",
    r"\b\d{4}\s*\(\d+\)\s*E\.?L\.?T\.?\s+\d+",
    r"\[\d{4}\]\s+\d+\s+ITR\s+\d+",
]]

TREATMENTS = [
    "referred to", "distinguished", "followed", "overruled",
    "relied on", "approved", "reversed", "affirmed", "explained",
]

# Statute / section mentions (Section 8.1 acts_referred).
ACT_PATTERN = re.compile(r"\b([A-Z][A-Za-z&'()\-\s]+?Act,?\s+\d{4})")
SECTION_PATTERN = re.compile(r"\b(ss?\.\s*\d+[A-Za-z0-9,\s\-]*|[Ss]ection\s+\d+[A-Za-z0-9,\s\-]*)")

# Pinpoint anchors (Section 8.2 headnote unit rule / invariant V6).
PINPOINT_PATTERN = re.compile(r"\[(?:Para\s+\d+|\d+[- ]?[A-H](?:-[A-H])?)\]")
ANCHOR_LETTER = re.compile(r"\b(\d+)\s*([A-H])\b")

# Numbered-paragraph opener (Section 8.2 numbered paragraph rule).
PARA_NO_PATTERN = re.compile(r"^\s*(\d+)\.\s+")

# Disposal cues used by the Section 7.2 tail scan for Z13.
DISPOSAL_CUE = re.compile(
    r"\b(allowed|dismissed|disposed of|partly allowed|remanded|set aside|"
    r"quashed|Result of the case)\b", _F)

# Authorship formula / gate openers (Section 7.2 hard gate into Z12).
AUTHORSHIP_FORMULA = re.compile(
    r"The\s+Judgment\s+of\s+the\s+Court\s+was\s+delivered\s+by\s+(.+)", _F)
JUDGMENT_HEADING = re.compile(r"^\s*(JUDGMENT|ORDER)\s*$")

# Rhetorical-turn cues for splitting oversize unnumbered paragraphs (Section 8.2.2).
RHETORICAL_TURNS = [
    "It was argued that", "In reply", "The Court observed", "Examining next",
    "We are unable to accept", "Held", "It was urged", "It was contended",
    "We are of the view", "In our opinion", "Turning now",
]

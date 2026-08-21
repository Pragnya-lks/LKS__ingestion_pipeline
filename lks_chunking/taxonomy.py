"""Section 5: Zone Taxonomy (the closed set).

Every block of every judgment is assigned to exactly one zone. The taxonomy is
closed; a block that fits nothing becomes ``Z15_UNCLASSIFIED`` and counts
against the review budget (Section 10, invariant V10).

Zone *keys* here match the labels emitted in the reference LKS chunk outputs
exactly (e.g. ``Z7_HEADNOTE``, ``Z2_PARTIES``); do not rename them.
"""
from __future__ import annotations

from typing import Dict, List

# Ordered list of (key, short_name, recognition_essence) exactly as in Section 5.
ZONES: List[tuple] = [
    ("Z1_CITATION_BLOCK", "CITATION_BLOCK",
     "Reporter citation and neutral citation lines, e.g. [2025] 1 S.C.R. 1 : 2025 INSC 8"),
    ("Z2_PARTIES", "PARTIES",
     "Centred party block: appellant, versus marker (v./vs/Versus), respondent, interveners"),
    ("Z3_CASE_NUMBERS", "CASE_NUMBERS",
     "Appeal or petition numbers, e.g. (Civil Appeal No. 9 of 2009)"),
    ("Z4_DATE_LINE", "DATE_LINE",
     "Hearing or decision date line, e.g. August 4, 1964 or marginal 1950 March 14"),
    ("Z5_CORAM", "CORAM",
     "Bench composition in brackets/parentheses; judges with C.J. and JJ. suffixes"),
    ("Z6_CATCHWORDS", "CATCHWORDS",
     "Italic subject chain separated by long dashes ending in a topic word"),
    ("Z7_HEADNOTE", "HEADNOTE",
     "Reporter summary: issue narration, Held / Held further, HELD:(i)(ii), pinpoints [Para 11] [6-F-H]"),
    ("Z8_CASES_CITED", "CASES_CITED",
     "Cited case list with treatments; 2025 format labels this Case Law Cited"),
    ("Z9_ACTS_KEYWORDS", "ACTS_KEYWORDS",
     "List of Acts and List of Keywords sections in the digital-era format"),
    ("Z10_PROCEDURAL", "PROCEDURAL",
     "Jurisdiction line, appeal provenance (From the Judgment and Order dated ...), Case Arising From"),
    ("Z11_APPEARANCES", "APPEARANCES",
     "Counsel lines: names followed by for the appellant / for the respondent(s)"),
    ("Z12_BODY", "BODY",
     "The judgment proper, opening with the authorship formula or a judge-name heading"),
    ("Z13_OPERATIVE", "OPERATIVE",
     "Disposal: appeal allowed/dismissed, costs, directions, Result of the case line"),
    ("Z14_BACK_MATTER", "BACK_MATTER",
     "Agents lines, reporter initials (R.P.), headnote author credit, footnote texts"),
    ("Z15_UNCLASSIFIED", "UNCLASSIFIED",
     "Anything not confidently assignable; triggers review budget"),
]

ZONE_KEYS: List[str] = [z[0] for z in ZONES]
ZONE_ORDER: Dict[str, int] = {k: i + 1 for i, (k, _, _) in enumerate(ZONES)}  # Z1->1 .. Z15->15
ZONE_NAME: Dict[str, str] = {k: n for (k, n, _) in ZONES}
ZONE_ESSENCE: Dict[str, str] = {k: e for (k, _, e) in ZONES}

# Zones that live in the pre-body "front matter" region (before the Z12 gate).
FRONT_ZONES = {
    "Z1_CITATION_BLOCK", "Z2_PARTIES", "Z3_CASE_NUMBERS", "Z4_DATE_LINE",
    "Z5_CORAM", "Z6_CATCHWORDS", "Z7_HEADNOTE", "Z8_CASES_CITED",
    "Z9_ACTS_KEYWORDS", "Z10_PROCEDURAL", "Z11_APPEARANCES",
}
BODY_ZONES = {"Z12_BODY", "Z13_OPERATIVE"}

# Closed set of semantic-unit roles (Section 8.2, "Role tagging").
ROLES: List[str] = [
    "facts", "procedural_history", "submissions_appellant", "submissions_respondent",
    "issue_framing", "statute_extract", "precedent_discussion", "reasoning",
    "conclusion", "direction",
]


def taxonomy_table() -> str:
    """Render the taxonomy as a compact table for LLM prompts (Section 7.2)."""
    return "\n".join(f"{k}\t{ZONE_ESSENCE[k]}" for k in ZONE_KEYS)

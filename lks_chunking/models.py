"""Shared dataclasses for the normalised block stream and Stage-2 artefacts.

The ``Block`` mirrors the Section 3 input contract the vision stage guarantees:
a single linear reading-order sequence of typed, style-bearing blocks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Block:
    """One normalised reading-order block (Section 3 input contract)."""
    page: int
    index: int                      # global block index across the document
    text: str
    btype: str = "text"             # text|heading_candidate|quote_candidate|table|
    #                                 footnote|running_header|marginal_note|page_number|separator
    italic: bool = False
    bold: bool = False
    small_caps: bool = False
    centered: bool = False
    indent: int = 0                 # indentation depth (0 = flush)
    anchors: List[str] = field(default_factory=list)      # e.g. ["4E", "4F"]
    ocr_confidence: float = 1.0
    zone: Optional[str] = None      # assigned in Stage 2b

    def style_key(self):
        """Style signature used by the Section 7.2 continuation rule."""
        return (self.centered, self.italic, self.indent, self.btype)


@dataclass
class Footnote:
    number: str
    text: str
    page: int


@dataclass
class Unit:
    """Semantic unit -- the atomic quantum of text (Section 8.2)."""
    unit_id: str
    zone: str
    text: str
    page: int
    para_no: Optional[str] = None
    anchors: List[str] = field(default_factory=list)
    pinpoints: List[str] = field(default_factory=list)
    role: Optional[str] = None
    is_quote: bool = False
    block_span: Optional[List[int]] = None   # provenance [first_block, last_block]

    def to_json(self) -> dict:
        return {
            "unit_id": self.unit_id,
            "zone": self.zone,
            "para_no": self.para_no,
            "anchors": self.anchors,
            "pinpoints": self.pinpoints,
            "role": self.role,
            "is_quote": self.is_quote,
            "page": self.page,
            "text": self.text,
        }


@dataclass
class Chunk:
    uuid: str
    level: str                      # "big" | "small"
    zone: str
    unit_ids: List[str]
    text: str
    parent_uuid: Optional[str] = None
    para_range: Optional[str] = None
    oversize: bool = False

    def to_json(self) -> dict:
        return {
            "uuid": self.uuid,
            "level": self.level,
            "parent_uuid": self.parent_uuid,
            "unit_ids": self.unit_ids,
            "zone": self.zone,
            "para_range": self.para_range,
            "text": self.text,
            "char_len": len(self.text),
        }


@dataclass
class ZoneSpan:
    zone: str
    page_span: List[int]
    block_span: List[int]

    def to_json(self) -> dict:
        return {"zone": self.zone, "page_span": self.page_span, "block_span": self.block_span}

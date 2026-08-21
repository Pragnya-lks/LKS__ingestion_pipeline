"""HTML -> normalised block stream (bridging Stage 1 output to the Section 3
input contract expected by Stage 2).

The OCR layout HTML is walked with the stdlib HTML parser (no external deps).
Block-level elements become :class:`Block` objects carrying the load-bearing
style signals the spec relies on (Section 3): centred alignment, italic, bold,
indentation depth, and block type. Running headers and marginal notes are
typed so Stage 2 can isolate them out of the main stream.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import List

from .models import Block

_BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "li", "pre",
               "div", "td", "th", "center"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_ITALIC_TAGS = {"em", "i"}
_BOLD_TAGS = {"strong", "b"}
_SKIP_TAGS = {"style", "script", "head"}

_WS = re.compile(r"\s+")


class _BlockCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.page = 0
        self.blocks: List[Block] = []
        self._buf: List[str] = []
        self._depth_block = 0          # inside a block-level element?
        self._italic = 0
        self._bold = 0
        self._centered = False
        self._indent = 0
        self._btype = "text"
        self._skip = 0
        self._table_depth = 0

    # -- helpers ----------------------------------------------------------
    def _start_block(self, tag: str, attrs_d: dict) -> None:
        self._flush()
        self._depth_block += 1
        style = (attrs_d.get("style") or "").lower()
        cls = (attrs_d.get("class") or "").lower()
        self._centered = "text-align:center" in style.replace(" ", "") or tag == "center"
        if tag in _HEADING_TAGS:
            self._centered = True
            self._btype = "heading_candidate"
        elif tag == "blockquote":
            self._btype = "quote_candidate"
            self._indent = 1
        elif tag in ("td", "th"):
            self._btype = "table"
        else:
            self._btype = "text"
        if "margin" in cls:
            self._btype = "marginal_note"
        elif "footnote" in cls:
            self._btype = "footnote"
        elif "header" in cls or "running" in cls:
            self._btype = "running_header"

    def _reset_block_style(self) -> None:
        self._centered = False
        self._indent = 0
        self._btype = "text"

    def _flush(self) -> None:
        text = _WS.sub(" ", "".join(self._buf)).strip()
        self._buf = []
        if not text:
            self._reset_block_style()
            return
        btype = self._btype
        if btype == "text" and text.isdigit():
            btype = "page_number"
        self.blocks.append(Block(
            page=self.page,
            index=len(self.blocks),
            text=text,
            btype=btype,
            italic=self._italic > 0,
            bold=self._bold > 0,
            centered=self._centered,
            indent=self._indent,
        ))
        self._reset_block_style()

    # -- HTMLParser hooks -------------------------------------------------
    def handle_starttag(self, tag, attrs):
        attrs_d = {k: (v or "") for k, v in attrs}
        if tag in _SKIP_TAGS:
            self._skip += 1
            return
        if tag == "section" and "ocr-page" in (attrs_d.get("class") or ""):
            self._flush()
            try:
                self.page = int(attrs_d.get("data-page", self.page))
            except ValueError:
                pass
            return
        if tag == "br":
            self._buf.append(" ")
            return
        if tag == "table":
            self._table_depth += 1
        if tag in _ITALIC_TAGS:
            self._italic += 1
        elif tag in _BOLD_TAGS:
            self._bold += 1
        elif tag in _BLOCK_TAGS:
            self._start_block(tag, attrs_d)

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
            return
        if tag in _ITALIC_TAGS:
            self._italic = max(0, self._italic - 1)
        elif tag in _BOLD_TAGS:
            self._bold = max(0, self._bold - 1)
        elif tag == "table":
            self._table_depth = max(0, self._table_depth - 1)
        elif tag in _BLOCK_TAGS:
            self._flush()
            self._depth_block = max(0, self._depth_block - 1)

    def handle_data(self, data):
        if self._skip:
            return
        self._buf.append(data)

    def close(self):  # type: ignore[override]
        super().close()
        self._flush()


def parse_html(html_str: str) -> List[Block]:
    """Parse assembled OCR HTML into a linear, reading-order block stream."""
    c = _BlockCollector()
    c.feed(html_str)
    c.close()
    # Re-index defensively so indices are contiguous 0..n-1.
    for i, b in enumerate(c.blocks):
        b.index = i
    return c.blocks

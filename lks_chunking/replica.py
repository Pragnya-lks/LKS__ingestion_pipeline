"""Optional hybrid visual-replica OCR path (two-layer, searchable-PDF style).

Each page is rendered as TWO stacked layers, exactly like a searchable PDF:

  1. Image layer  -- the rasterised PDF page (a true pixel replica of the input).
  2. Text  layer  -- the OCR-recognised text, absolutely positioned over the
                     image from its bounding boxes, and SELECTABLE / SEARCHABLE
                     (Ctrl-F). Invisible by default so the crisp image shows
                     through; a toolbar toggles the text visible / highlighted
                     or hides the image to show the structured text alone.

So you get both the replica of the input PDF *and* the structured, selectable
text. Enable with the CLI ``--replica`` flag.

NOTE: the exact JSON shape ``unlimited-ocr`` returns for layout must be
confirmed against the live endpoint (off-network here). Parsing is tolerant.
"""
from __future__ import annotations

import base64
import html as _html
import json
import re
import time
from dataclasses import dataclass, field
from typing import List, Tuple

import requests

from .config import SETTINGS
from .ocr import OcrError


def _layout_instruction(w: int, h: int) -> str:
    # The unlimited-ocr model expects this exact minimal prompt. Anything more
    # verbose makes it emit degenerate filler ("The output is an empty string").
    # It returns one line per block: ``<type> [x1, y1, x2, y2]<recognised text>``.
    return "OCR this image."


@dataclass
class LayoutBlock:
    type: str
    bbox: List[float]
    text: str
    bold: bool = False
    italic: bool = False
    align: str = "left"
    font_size: int = 0


@dataclass
class LayoutPage:
    index: int
    width: int              # coordinate space reported by the model
    height: int
    img_b64: str = ""       # base64 PNG of the rasterised page (image layer)
    img_w: int = 0          # actual image pixel dimensions
    img_h: int = 0
    blocks: List[LayoutBlock] = field(default_factory=list)


def _rasterise_pages(pdf_path: str, dpi: int) -> List[Tuple[bytes, int, int]]:
    """Render each page to (png_bytes, width_px, height_px)."""
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz
        except ImportError as e:  # pragma: no cover
            raise OcrError("PyMuPDF (pymupdf) is required: pip install pymupdf") from e
    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    out = []
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        out.append((pix.tobytes("png"), pix.width, pix.height))
    doc.close()
    return out


def _post_layout(png: bytes, w: int, h: int, page_no: int) -> LayoutPage:
    b64 = base64.b64encode(png).decode("ascii")
    url = SETTINGS.ocr_base_url + "/chat/completions"
    payload = {
        "model": SETTINGS.ocr_model,
        "temperature": 0,
        "max_tokens": 8192,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": _layout_instruction(w, h)},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
    }
    headers = {"Content-Type": "application/json"}
    if SETTINGS.ocr_api_key and SETTINGS.ocr_api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {SETTINGS.ocr_api_key}"

    last_err = None
    for attempt in range(SETTINGS.max_retries):
        try:
            r = requests.post(url, json=payload, headers=headers,
                              timeout=(SETTINGS.http_connect_timeout,
                                       SETTINGS.http_timeout))
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            pg = parse_layout(content, page_no)
            pg.img_b64, pg.img_w, pg.img_h = b64, w, h
            if not pg.width:
                pg.width, pg.height = w, h
            return pg
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise OcrError(f"layout OCR failed for page {page_no}: {last_err}")


# One block per line: "<type> [x1, y1, x2, y2]<recognised text>".
_LINE_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*(.*)$"
)


def parse_layout(content: str, page_no: int) -> LayoutPage:
    """Parse the unlimited-ocr line format into positioned blocks.

    Each recognised block is a line like::

        title [415, 130, 600, 151]BALJIT SINGH
        text  [58, 275, 844, 653]4. On 11th May, 1989, the appellant ...

    A line that does not match (a wrapped continuation) is appended to the
    previous block's text so nothing is lost.
    """
    blocks: List[LayoutBlock] = []
    max_x = max_y = 0
    for raw in (content or "").splitlines():
        m = _LINE_RE.match(raw)
        if not m:
            t = raw.strip()
            if t and blocks:
                blocks[-1].text = (blocks[-1].text + " " + t).strip()
            continue
        typ, x1, y1, x2, y2, text = m.groups()
        bbox = [float(x1), float(y1), float(x2), float(y2)]
        max_x = max(max_x, bbox[2])
        max_y = max(max_y, bbox[3])
        blocks.append(LayoutBlock(
            type=typ.lower(),
            bbox=bbox,
            text=text.strip(),
            align="center" if typ.lower() == "title" else "left",
        ))
    # page dimensions = the coordinate space the model actually used
    return LayoutPage(index=page_no,
                      width=int(max_x) or 0,
                      height=int(max_y) or 0,
                      blocks=[b for b in blocks if b.text])


def ocr_pdf_layout(pdf_path: str, log=print) -> List[LayoutPage]:
    images = _rasterise_pages(pdf_path, SETTINGS.ocr_dpi)
    log(f"[replica] {len(images)} page(s) rasterised; requesting layout blocks")
    pages = []
    for i, (png, w, h) in enumerate(images):
        pg = _post_layout(png, w, h, i)
        pages.append(pg)
        log(f"[replica]   page {i + 1}/{len(images)} -> {len(pg.blocks)} block(s)")
    return pages


_TOOLBAR = (
    '<div id="bar">'
    '<b>Layers:</b> '
    '<label><input type="checkbox" id="ckImg" checked> Page image</label> '
    '<label><input type="checkbox" id="ckTxt"> Show text</label> '
    '<label><input type="checkbox" id="ckHi"> Highlight text</label>'
    '</div>'
    '<script>'
    'var b=document.body;'
    'function u(){b.classList.toggle("no-img",!ckImg.checked);'
    'b.classList.toggle("show-text",ckTxt.checked);'
    'b.classList.toggle("hi",ckHi.checked);}'
    'ckImg.onchange=ckTxt.onchange=ckHi.onchange=u;u();'
    '</script>'
)

_STYLE = (
    "body{background:#525659;margin:0;padding:56px 24px 24px;"
    "font-family:'Times New Roman',Georgia,serif;color:#111;zoom:.62}\n"
    "#bar{position:fixed;top:8px;left:8px;z-index:99;background:#fff;color:#111;"
    "padding:6px 12px;border-radius:6px;font-family:system-ui,sans-serif;"
    "font-size:13px;box-shadow:0 1px 8px rgba(0,0,0,.5);zoom:1.6}\n"
    "#bar label{margin-right:10px;cursor:pointer}\n"
    ".page{position:relative;background:#fff;margin:0 auto 24px;"
    "box-shadow:0 2px 12px rgba(0,0,0,.5)}\n"
    ".imglayer{position:absolute;inset:0;width:100%;height:100%;"
    "-webkit-user-select:none;user-select:none;pointer-events:none}\n"
    "body.no-img .imglayer{display:none}\n"
    ".textlayer{position:absolute;inset:0}\n"
    # text is selectable/searchable but transparent by default (image shows)
    ".blk{position:absolute;overflow:hidden;color:transparent;line-height:1.2}\n"
    "body.show-text .blk,body.no-img .blk{color:#111}\n"
    "body.hi .blk{background:rgba(255,224,64,.38)}\n"
    ".t-marginal{color:#666}\n"
)


def render_replica_html(pages: List[LayoutPage], source_file: str) -> str:
    def esc(s: str) -> str:
        return _html.escape(s)

    page_html = []
    for p in pages:
        pw = p.width or p.img_w or 1240
        ph = p.height or p.img_h or 1754
        nominal = max(11.0, ph / 110.0)
        blocks_html = []
        for b in p.blocks:
            x1, y1, x2, y2 = b.bbox
            w = max(1.0, x2 - x1)
            h = max(1.0, y2 - y1)
            fs = float(b.font_size) if b.font_size else (
                h * 0.72 if h <= nominal * 1.8 else nominal)
            if b.type == "heading":
                fs = max(fs, 18.0)
            elif b.type == "subheading":
                fs = max(fs, 14.0)
            fs = min(max(fs, 8.0), 40.0)
            style = (
                f"left:{x1:.1f}px;top:{y1:.1f}px;width:{w:.1f}px;"
                f"min-height:{h:.1f}px;font-size:{fs:.1f}px;"
                f"font-weight:{'700' if b.bold or b.type == 'heading' else '400'};"
                f"font-style:{'italic' if b.italic else 'normal'};"
                f"text-align:{b.align};"
            )
            blocks_html.append(
                f'<div class="blk t-{esc(b.type)}" style="{style}">{esc(b.text)}</div>')

        img = (f'<img class="imglayer" alt="page {p.index}" '
               f'src="data:image/png;base64,{p.img_b64}">' if p.img_b64 else "")
        page_html.append(
            f'<div class="page" data-page="{p.index}" '
            f'style="width:{pw}px;height:{ph}px;">\n{img}\n'
            f'<div class="textlayer">\n' + "\n".join(blocks_html) +
            "\n</div>\n</div>")

    title = esc(source_file)
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        f"<title>{title} (replica)</title>\n"
        f'<meta name="source-file" content="{title}">\n'
        f'<meta name="ocr-model" content="{esc(SETTINGS.ocr_model)}">\n'
        f'<meta name="render" content="hybrid-replica">\n'
        f"<style>\n{_STYLE}</style>\n</head>\n<body>\n"
        + _TOOLBAR + "\n" + "\n".join(page_html) + "\n</body>\n</html>\n"
    )


def run_replica(pdf_path: str, source_file: str, log=print) -> str:
    pages = ocr_pdf_layout(pdf_path, log=log)
    return render_replica_html(pages, source_file)


# --------------------------------------------------------------------------- #
# OCR layout blocks -> normalised Stage-2 block stream                        #
# --------------------------------------------------------------------------- #

# map the model's layout "type" to the Section-3 block btype the chunker expects
_TYPE_TO_BTYPE = {
    "header": "running_header",      # running page header, e.g. "[2009] 1 S.C.R."
    "title": "heading_candidate",    # centred title / heading lines
    "heading": "heading_candidate",
    "subheading": "heading_candidate",
    "quote": "quote_candidate",
    "table": "table",
    "footnote": "footnote",
    "marginal": "marginal_note",
    "page_number": "page_number",
    "paragraph": "text",
    "text": "text",
}


def layout_pages_to_blocks(pages: List[LayoutPage]):
    """Turn the OCR bounding-box blocks into the reading-order Block stream that
    Stage 2 consumes -- one Block per OCR block (matches the experiment's
    per-box granularity). Import here to avoid a circular import at module load.
    """
    from .models import Block

    blocks = []
    idx = 0
    for p in pages:
        pw = p.width or p.img_w or 1240
        for b in p.blocks:
            text = (b.text or "").strip()
            if not text:
                continue
            x0, _, x1, _ = (list(b.bbox) + [0, 0, 0, 0])[:4]
            bcx = (x0 + x1) / 2.0
            centered = (b.align == "center") or abs(bcx - pw / 2.0) < pw * 0.07
            blocks.append(Block(
                page=p.index,
                index=idx,
                text=text,
                btype=_TYPE_TO_BTYPE.get(b.type, "text"),
                italic=bool(b.italic),
                bold=bool(b.bold),
                centered=centered,
                indent=0,
            ))
            idx += 1
    return blocks

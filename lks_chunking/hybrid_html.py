"""Stage 1 (unified): PDF -> one `.ocr.html` that is BOTH the chunker input
and a visual replica of the PDF.

Design goal (see engine): a single Stage-1 HTML that satisfies three needs at
once --

  1. *purpose*  -- semantic, reading-order blocks so `html_parse.parse_html`
     can feed Stage 2 (chunking) unchanged;
  2. *looks like the PDF* -- every block is absolutely positioned at its true
     page coordinates, with the rendered page image behind it as a toggleable
     reference;
  3. *accuracy* -- for born-digital pages the text comes straight from the PDF
     text layer (PyMuPDF), i.e. ~100% and zero OCR error.

The tier is chosen PER PAGE:

  * TEXT-LAYER : the page carries real text -> positioned semantic HTML from the
                 text layer (no OCR; highest accuracy).
  * OCR        : the page is a scan (no text layer) -> fall back to
                 ``unlimited-ocr`` (:mod:`ocr`) for that page's semantic HTML.

So a mixed PDF (some scanned pages) uses the text layer where it exists and OCR
only where it must. The output is still ``<section class="ocr-page">`` wrapped
with semantic tags, so it stays 100% compatible with :func:`parse_html`.
"""
from __future__ import annotations

import base64
import html as _html
import re
import statistics
from typing import List, Optional

from .config import SETTINGS

# reuse the exact page-image + font helpers the layout replica already uses
from .layout_html import _fitz, _font_family, _page_image

# per-page OCR fallback (the existing unlimited-ocr path)
from .ocr import OcrError, _post_page

_MARGINAL = re.compile(r"^[A-H]$")
_ONLY_NUM = re.compile(r"^\d{1,4}$")
_WS = re.compile(r"\s+")
# a page needs more than this many characters in its text layer to count as
# born-digital; below it we treat the page as a scan and OCR it.
_TEXT_LAYER_MIN_CHARS = 40


def _clean(t: str) -> str:
    return _WS.sub(" ", (t or "")).strip()


def _block_text(block: dict) -> str:
    parts = []
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            parts.append(span.get("text", ""))
        parts.append(" ")
    return _clean("".join(parts))


def _block_style(block: dict):
    """Return (max_size, bold_frac, ital_frac) over the block's spans."""
    sizes, bold, ital, n = [], 0, 0, 0
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            if not span.get("text", "").strip():
                continue
            n += 1
            sizes.append(span.get("size", 10.0))
            flags = int(span.get("flags", 0))
            fn = (span.get("font", "") or "").lower()
            if flags & 16 or "bold" in fn or "black" in fn:
                bold += 1
            if flags & 2 or "italic" in fn or "oblique" in fn:
                ital += 1
    if not n:
        return 0.0, 0.0, 0.0
    return max(sizes), bold / n, ital / n


def _classify(text: str, bbox, max_size: float, median: float,
              page_w: float, page_h: float, left_margin: float) -> tuple:
    """Map a text-layer block to (tag, css_class, extra_style).

    tag/class are chosen so parse_html assigns the right btype:
      h2/h3 -> heading_candidate ; blockquote -> quote_candidate ;
      class 'marginal'/'footnote'/'running-header' -> those btypes ;
      text-align:center -> centered signal.
    """
    x0, y0, x1, y1 = bbox
    bw = x1 - x0
    bcx = (x0 + x1) / 2.0
    centered = abs(bcx - page_w / 2.0) < page_w * 0.07 and bw < page_w * 0.75
    alpha = re.sub(r"[^A-Za-z]", "", text)
    allcaps = bool(alpha) and alpha == alpha.upper()

    # 1. marginal single letter (A-H side-notes) near either margin
    if _MARGINAL.match(text) and (x0 < page_w * 0.08 or x1 > page_w * 0.90):
        return "p", "marginal", ""
    # 2. running header band at the very top
    if y0 < page_h * 0.06 and len(text) < 80 and (allcaps or "[" in text):
        return "p", "running-header", ""
    # 3. footnote band at the very bottom, smaller type
    if (y0 > page_h * 0.88 and max_size <= median * 0.95
            and (text[:1].isdigit() or text[:1] in "*†‡")):
        return "p", "footnote", ""
    # 4. headings by relative font size
    if max_size >= median * 1.30 and len(text) < 140:
        return "h2", "", ("text-align:center" if centered else "")
    if max_size >= median * 1.12 and len(text) < 140 and (centered or allcaps):
        return "h3", "", ("text-align:center" if centered else "")
    # 5. centred short lines (party names, 'v.'/'vs', case no., dates)
    if centered and len(text) < 160:
        return "p", "", "text-align:center"
    # 6. indented block quotation
    if x0 > left_margin + page_w * 0.06:
        return "blockquote", "", ""
    # 7. ordinary body paragraph
    return "p", "body", ""


def _wrap_emphasis(text_html: str, bold_frac: float, ital_frac: float) -> str:
    if ital_frac >= 0.6:
        text_html = f"<em>{text_html}</em>"
    if bold_frac >= 0.6:
        text_html = f"<strong>{text_html}</strong>"
    return text_html


def _textlayer_page_html(page, z: float, log) -> str:
    """Positioned semantic HTML for one born-digital page."""
    d = page.get_text("dict")
    page_w = d.get("width", page.rect.width) * z
    page_h = d.get("height", page.rect.height) * z

    blocks = [b for b in d.get("blocks", []) if b.get("type", 0) == 0]
    # collect sizes for a robust page median (dominant body size)
    sizes = []
    for b in blocks:
        for line in b.get("lines", []):
            for s in line.get("spans", []):
                if s.get("text", "").strip():
                    sizes.append(s.get("size", 10.0))
    median = statistics.median(sizes) if sizes else 10.0
    # left margin = smallest left edge among reasonably wide blocks
    lefts = [b["bbox"][0] for b in blocks if (b["bbox"][2] - b["bbox"][0]) > 40]
    left_margin = (min(lefts) if lefts else 0.0) * z

    # reading order: top-to-bottom, then left-to-right
    blocks.sort(key=lambda b: (round(b["bbox"][1], 1), b["bbox"][0]))

    out: List[str] = []
    for b in blocks:
        text = _block_text(b)
        if not text:
            continue
        max_size, bold_frac, ital_frac = _block_style(b)
        x0, y0, x1, y1 = (c * z for c in b["bbox"])
        tag, cls, extra = _classify(text, (x0, y0, x1, y1), max_size * z,
                                    median * z, page_w, page_h, left_margin)
        fs = max(8.0, round(max_size * z, 1))
        style = (f"left:{x0:.1f}px;top:{y0:.1f}px;"
                 f"width:{max(24.0, x1 - x0):.1f}px;font-size:{fs:.1f}px")
        if extra:
            style += ";" + extra
        inner = _wrap_emphasis(_html.escape(text), bold_frac, ital_frac)
        cls_attr = f' class="{cls}"' if cls else ""
        out.append(f'<{tag}{cls_attr} style="{style}">{inner}</{tag}>')
    return "".join(out), page_w, page_h


def _ocr_page_html(page, page_index: int, z: float, log) -> str:
    """Fallback: OCR one scanned page with unlimited-ocr -> semantic HTML."""
    fitz = _fitz()
    pix = page.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)
    png = pix.tobytes("png")
    frag = _post_page(png, page_index)   # semantic HTML fragment from the model
    return frag, pix.width, pix.height


_CSS = """
*{box-sizing:border-box}
body{margin:0;padding:52px 12px 24px;background:#6b7280;
     font-family:'Times New Roman',Georgia,serif}
.bar{position:fixed;top:0;left:0;right:0;height:38px;display:flex;
     align-items:center;gap:10px;padding:0 16px;background:#1f2937;color:#e5e7eb;
     font:13px system-ui,sans-serif;z-index:50}
.imgbtn{cursor:pointer;user-select:none;padding:4px 10px;border:1px solid #4b5563;
        border-radius:5px;background:#374151;color:#e5e7eb}
.imgbtn::before{content:"View: PDF image  \\2192  click for extracted text"}
#showimg:checked~.bar .imgbtn::before{content:"View: extracted text  \\2192  click for PDF image"}
#showimg{position:absolute;left:-9999px}
.ocr-page{position:relative;margin:0 auto 22px;background:#fff;color:#111;
          box-shadow:0 2px 14px rgba(0,0,0,.45);overflow:hidden}
/* Default view = the real PDF page image (a faithful replica). */
.ocr-page>img.bg{position:absolute;inset:0;width:100%;height:100%;opacity:1;
                 transition:opacity .12s;z-index:0}
/* The extracted text sits on top as a TRANSPARENT, selectable/searchable layer
   so the page image shows through unchanged (searchable-PDF pattern). */
.ocr-page>h2,.ocr-page>h3,.ocr-page>p,.ocr-page>blockquote{
  position:absolute;margin:0;line-height:1.15;white-space:normal;z-index:1;
  color:transparent}
.ocr-page>h2{font-size:1em;font-weight:700}
.ocr-page>h3{font-size:1em;font-weight:600}
.ocr-page .marginal{font-size:.8em}
.ocr-page .footnote{font-size:.85em}
.ocr-page .running-header{font-size:.8em}
.ocr-page ::selection{background:rgba(36,87,197,.32)}
/* Toggle ON -> hide the image and reveal the extracted text layer instead. */
#showimg:checked~.pages .ocr-page>img.bg{opacity:0}
#showimg:checked~.pages .ocr-page>h2,
#showimg:checked~.pages .ocr-page>h3,
#showimg:checked~.pages .ocr-page>p,
#showimg:checked~.pages .ocr-page>blockquote{color:#111}
#showimg:checked~.pages .ocr-page .marginal{color:#666}
#showimg:checked~.pages .ocr-page .running-header{color:#888}
@media print{.bar,#showimg{display:none}body{background:#fff;padding:0}
  .ocr-page{box-shadow:none;margin:0 auto;page-break-after:always}}
"""


def build_stage1_html(pdf_path: str, source_file: str, log=print) -> str:
    """PDF -> unified `.ocr.html` (positioned semantic text, per-page tier)."""
    fitz = _fitz()
    z = SETTINGS.ocr_dpi / 72.0
    sections: List[str] = []
    n_text = n_ocr = 0
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            layer_chars = len(page.get_text("text").strip())
            data, mime, iw, ih = _page_image(page, z)
            bg = (f'<img class="bg" src="data:image/{mime};base64,'
                  f'{base64.b64encode(data).decode("ascii")}" alt="page {i + 1}">')
            if layer_chars >= _TEXT_LAYER_MIN_CHARS:
                body, pw, ph = _textlayer_page_html(page, z, log)
                cls = "ocr-page"
                n_text += 1
            else:
                # scanned page -> OCR fallback; show the page image as the view
                try:
                    body, iw2, ih2 = _ocr_page_html(page, i, z, log)
                    cls = "ocr-page scan"
                    n_ocr += 1
                except OcrError as e:
                    log(f"[stage1] page {i}: OCR fallback failed ({e}); image only")
                    body, cls, n_ocr = "", "ocr-page scan", n_ocr + 1
                pw, ph = iw, ih
            sections.append(
                f'<section class="{cls}" data-page="{i}" '
                f'style="width:{pw:.0f}px;height:{ph:.0f}px">'
                f"{bg}{body}</section>")
    log(f"[stage1] {n_text} text-layer page(s), {n_ocr} OCR page(s) -> unified .ocr.html")
    head = ('<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{_html.escape(source_file)}</title>\n"
            f'<meta name="source-file" content="{_html.escape(source_file)}">\n'
            f'<meta name="ocr-model" content="{_html.escape(SETTINGS.ocr_model)}">\n'
            f'<meta name="pages" content="{len(sections)}">\n'
            f"<style>{_CSS}</style>")
    # NOTE: keep only text-free chrome here -- any stray text node outside a
    # <section class="ocr-page"> would be parsed by parse_html into a spurious
    # block. The toggle caption comes from CSS (.imgbtn::before), not the DOM.
    body = ('<input type="checkbox" id="showimg">'
            '<div class="bar"><label class="imgbtn" for="showimg"></label></div>\n'
            '<div class="pages">\n' + "\n".join(sections) + "\n</div>")
    return (f'<!doctype html>\n<html lang="en">\n<head>\n{head}\n</head>\n'
            f"<body>\n{body}\n</body>\n</html>\n")

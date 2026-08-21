"""HTML layout replica of the input PDF  (`<name>.layout.html`).

This is a standalone HTML output that reproduces the PDF page-for-page as
structured, selectable HTML. It is independent of the OCR and chunking stages.

A PDF can be either born-digital (already carries selectable text) or a pure
scan (image only). The renderer picks the right source automatically:

  1. TEXT-LAYER (highest, ~95-100%): the PDF carries a real text layer -> every
     span is placed at its true PDF coordinates with its actual font size and
     bold/italic/serif style (via PyMuPDF). No OCR involved.
  2. OCR-RECON: no text layer (a scan) -> run `unlimited-ocr` to recognise the
     text + bounding boxes and place them as the selectable text layer.
  3. IMAGE-ONLY fallback: no text layer and OCR unavailable -> each page is shown
     as its rendered image (visual only; text not selectable).

All tiers place the real PDF page image behind the text as a toggleable
reference ("Show original page image"), with the structured text as the main,
selectable/searchable layer.

Public API:  render_layout_html(pdf_path, title=None, dpi=150) -> str
"""
from __future__ import annotations

import base64
import html as _html
from typing import List, Optional


def _fitz():
    try:
        import pymupdf as fitz
        return fitz
    except ImportError:  # pragma: no cover
        import fitz  # type: ignore
        return fitz


# --------------------------------------------------------------------------- #
# Tier 1: exact structured layer from the PDF text layer                      #
# --------------------------------------------------------------------------- #

def _font_family(fontname: str, flags: int) -> str:
    fn = (fontname or "").lower()
    if flags & 4 or any(k in fn for k in
                        ("times", "serif", "georgia", "roman", "minion", "garamond")):
        return "'Times New Roman', Georgia, serif"
    return "Arial, 'Helvetica Neue', Helvetica, sans-serif"


def _span_html(span, z) -> str:
    x0, y0, x1, y1 = span["bbox"]
    size = span.get("size", 10.0)
    flags = int(span.get("flags", 0))
    text = span.get("text", "")
    if not text.strip():
        return ""
    left = round(x0 * z, 1)
    top = round(y0 * z, 1)
    fs = round(size * z, 1)
    w = round((x1 - x0) * z, 1)          # true width of this span in the PDF
    col = int(span.get("color", 0))
    r, g, b = (col >> 16) & 255, (col >> 8) & 255, col & 255
    font = (span.get("font", "") or "").lower()
    style = (f"left:{left}px;top:{top}px;font-size:{fs}px;"
             f"font-family:{_font_family(span.get('font', ''), flags)}")
    if flags & 16 or "bold" in font:
        style += ";font-weight:700"
    if flags & 2 or "italic" in font or "oblique" in font:
        style += ";font-style:italic"
    if (r, g, b) != (0, 0, 0):
        style += f";color:rgb({r},{g},{b})"
    # data-w lets the width-fit script stretch the span to its true PDF width
    return f'<span class="s" data-w="{w}" style="{style}">{_html.escape(text)}</span>'


def _has_text_layer(pdf_path: str) -> bool:
    fitz = _fitz()
    chars = 0
    with fitz.open(pdf_path) as doc:
        for p in doc:
            chars += len(p.get_text("text"))
            if chars > 200:
                return True
    return chars > 200


def _page_image(page, z):
    fitz = _fitz()
    pix = page.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)
    try:
        return pix.tobytes("jpeg", jpg_quality=82), "jpeg", pix.width, pix.height
    except Exception:
        return pix.tobytes("png"), "png", pix.width, pix.height


def _render_textlayer(pdf_path: str, title: str, dpi: int) -> str:
    fitz = _fitz()
    z = dpi / 72.0
    page_htmls = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            data, mime, w, h = _page_image(page, z)
            b64 = base64.b64encode(data).decode("ascii")
            bg = (f'<img class="bg" src="data:image/{mime};base64,{b64}" '
                  f'width="{w}" height="{h}" alt="page {i + 1}">')
            spans = []
            d = page.get_text("dict")
            for blk in d.get("blocks", []):
                for line in blk.get("lines", []):
                    for s in line.get("spans", []):
                        html = _span_html(s, z)
                        if html:
                            spans.append(html)
            page_htmls.append(
                f'<div class="page" data-page="{i + 1}" '
                f'style="width:{w}px;height:{h}px">'
                + bg + '<div class="tl">' + "".join(spans) + "</div></div>")
    return _wrap(page_htmls, title, len(page_htmls),
                 "exact PDF text layer + page-image reference", has_image=True)


# --------------------------------------------------------------------------- #
# Tier 2: OCR reconstruction (scanned PDF, no text layer)                     #
# --------------------------------------------------------------------------- #

def _ocr_span_html(b, pw: int, ph: int) -> str:
    """Render one OCR bounding-box block as a positioned .s span."""
    x1, y1, x2, y2 = b.bbox
    if not (b.text or "").strip():
        return ""
    nominal = max(11.0, ph / 110.0)
    h = max(1.0, y2 - y1)
    fs = float(b.font_size) if b.font_size else (
        h * 0.72 if h <= nominal * 1.8 else nominal)
    if b.type in ("heading",):
        fs = max(fs, 18.0)
    elif b.type in ("subheading",):
        fs = max(fs, 14.0)
    fs = min(max(fs, 8.0), 40.0)
    style = (f"left:{x1:.1f}px;top:{y1:.1f}px;font-size:{fs:.1f}px;"
             f"font-family:'Times New Roman', Georgia, serif")
    if b.bold or b.type == "heading":
        style += ";font-weight:700"
    if b.italic:
        style += ";font-style:italic"
    w = round(x2 - x1, 1)
    return f'<span class="s" data-w="{w}" style="{style}">{_html.escape(b.text)}</span>'


def _render_ocr_recon(pdf_path: str, title: str, dpi: int, log) -> Optional[str]:
    """Use unlimited-ocr to build the selectable text layer for a scanned PDF."""
    try:
        from .replica import ocr_pdf_layout
        pages = ocr_pdf_layout(pdf_path, log=log)
    except Exception as e:  # noqa: BLE001 - OCR unreachable / failed
        log(f"[layout] OCR reconstruction unavailable ({e})")
        return None
    if not pages or not any(p.blocks for p in pages):
        return None
    page_htmls = []
    for p in pages:
        pw = p.width or p.img_w or 1240
        ph = p.height or p.img_h or 1754
        spans = [s for s in (_ocr_span_html(b, pw, ph) for b in p.blocks) if s]
        bg = (f'<img class="bg" src="data:image/png;base64,{p.img_b64}" '
              f'width="{pw}" height="{ph}" alt="page {p.index + 1}">'
              if p.img_b64 else "")
        page_htmls.append(
            f'<div class="page" data-page="{p.index + 1}" '
            f'style="width:{pw}px;height:{ph}px">'
            + bg + '<div class="tl">' + "".join(spans) + "</div></div>")
    return _wrap(page_htmls, title, len(page_htmls),
                 "reconstructed from OCR text boxes + page-image reference",
                 has_image=True)


# --------------------------------------------------------------------------- #
# Tier 3: image-only fallback (no text layer, OCR unavailable)                #
# --------------------------------------------------------------------------- #

def _render_image_only(pdf_path: str, title: str, dpi: int) -> str:
    fitz = _fitz()
    z = dpi / 72.0
    page_htmls = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            data, mime, w, h = _page_image(page, z)
            b64 = base64.b64encode(data).decode("ascii")
            page_htmls.append(
                f'<div class="page" data-page="{i + 1}" '
                f'style="width:{w}px;height:{h}px">'
                f'<img class="bg only" src="data:image/{mime};base64,{b64}" '
                f'width="{w}" height="{h}" alt="page {i + 1}"></div>')
    return _wrap(page_htmls, title, len(page_htmls),
                 "page images (no text layer; run OCR for selectable text)",
                 has_image=True, image_only=True)


# --------------------------------------------------------------------------- #
# shared HTML shell                                                           #
# --------------------------------------------------------------------------- #

_CSS = """
* { box-sizing: border-box; }
body { margin:0; padding:56px 12px 24px; background:#6b7280;
       font-family:Arial,'Helvetica Neue',Helvetica,sans-serif; }
.bar { position:fixed; top:0; left:0; right:0; height:40px; display:flex;
       align-items:center; gap:10px; padding:0 16px 0 40px; background:#1f2937;
       color:#e5e7eb; font:13px system-ui,sans-serif; z-index:50; }
.bar label { cursor:pointer; user-select:none; }
.doc-title { color:#fff; text-align:center; font-size:13px; margin:0 0 16px; opacity:.85; }
.page { position:relative; margin:0 auto 24px; background:#fff; color:#111;
        box-shadow:0 2px 14px rgba(0,0,0,.45); overflow:hidden; }
.page .bg { position:absolute; inset:0; width:100%; height:100%; opacity:0;
            transition:opacity .15s; z-index:0; }
.page .bg.only { opacity:1; }
#showimg:checked ~ .pages .bg { opacity:1; }
.tl { position:absolute; inset:0; z-index:1; }
.tl .s { position:absolute; white-space:pre; line-height:1; transform-origin:left top; }
#showimg { position:fixed; top:11px; left:14px; z-index:60; }
@media print { .bar{display:none;} body{background:#fff;padding:0;}
  .page{box-shadow:none;margin:0 auto;page-break-after:always;}
  .page .bg{opacity:0;} }
"""


def _wrap(page_htmls: List[str], title: str, n: int, kind: str,
          has_image: bool = True, image_only: bool = False) -> str:
    toggle = ""
    if has_image and not image_only:
        toggle = ('<input type="checkbox" id="showimg">'
                  '<div class="bar"><label for="showimg">'
                  'Show original page image (reference)</label>'
                  '<span style="opacity:.6">— structured HTML text is the main '
                  'layer</span></div>')
    head = ('<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{_html.escape(title)}</title>\n<style>{_CSS}</style>")
    body = (toggle
            + f'<p class="doc-title">{_html.escape(title)} — {n} page(s), {kind}</p>\n'
            + '<div class="pages">\n' + "\n".join(page_htmls) + "\n</div>")
    return (f'<!doctype html>\n<html lang="en">\n<head>\n{head}\n</head>\n'
            f'<body>\n{body}\n{_WIDTH_FIT_JS}\n</body>\n</html>\n')


# After layout, stretch each text span horizontally to its true PDF width so the
# reconstructed text lines up with the page (fixes font-width drift). Vertical
# size/position is untouched; transform-origin is left-top (see _CSS).
_WIDTH_FIT_JS = """<script>
(function(){
  function fit(){
    var xs=document.querySelectorAll('.tl .s[data-w]');
    for(var i=0;i<xs.length;i++){
      var el=xs[i], target=parseFloat(el.getAttribute('data-w'));
      if(!target) continue;
      el.style.transform='';
      var nat=el.getBoundingClientRect().width;
      if(nat>1){
        var k=target/nat;
        if(k<0.25)k=0.25; if(k>4)k=4;
        el.style.transform='scaleX('+k.toFixed(3)+')';
      }
    }
  }
  if(document.fonts&&document.fonts.ready){document.fonts.ready.then(fit);}
  window.addEventListener('load',fit);
})();
</script>"""


def render_layout_html(pdf_path: str, title: Optional[str] = None,
                       dpi: int = 150, use_ocr: bool = True, log=print) -> str:
    """Render an HTML replica of the PDF, auto-selecting the fidelity tier:
    exact PDF text layer when present (no OCR); else OCR reconstruction for
    scans; else image-only."""
    title = title or pdf_path.replace("\\", "/").split("/")[-1]
    try:
        if _has_text_layer(pdf_path):
            log("[layout] PDF has a text layer -> exact text-layer replica")
            return _render_textlayer(pdf_path, title, dpi)
    except Exception as e:  # noqa: BLE001
        log(f"[layout] text-layer check failed ({e})")
    if use_ocr:
        log("[layout] no text layer -> OCR reconstruction")
        recon = _render_ocr_recon(pdf_path, title, dpi, log)
        if recon is not None:
            return recon
    log("[layout] falling back to image-only replica")
    return _render_image_only(pdf_path, title, dpi)

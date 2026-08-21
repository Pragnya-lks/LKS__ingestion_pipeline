"""Stage 1 (vision): PDF -> layout HTML using the "unlimited-ocr" model.

"Unlimited OCR only, for all pages" -- every page of every PDF is rasterised
and sent to the OpenAI-compatible vision endpoint
``http://20.20.20.205:18080/v1/chat/completions`` (model ``unlimited-ocr``).
The per-page HTML fragments are stitched into a single layout-replica HTML
document, which is (a) written to storage as the first of the two outputs and
(b) parsed by :mod:`html_parse` into the normalised block stream for Stage 2.
"""
from __future__ import annotations

import base64
import html as _html
import io
import time
from dataclasses import dataclass
from typing import List

import requests

from .config import SETTINGS

_OCR_INSTRUCTION = (
    "You are a precise OCR + layout engine for Indian law-report pages. "
    "Transcribe EVERY character of this page into clean semantic HTML, in natural "
    "reading order. Rules:\n"
    "- Output ONLY the HTML for this page's body. No markdown, no ```html fences, "
    "no commentary.\n"
    "- Use <h2>/<h3> for centred headings and section labels (JUDGMENT, ORDER, "
    "Headnotes, List of Acts, Result of the case, etc.).\n"
    "- Use <p> for ordinary paragraphs; keep leading paragraph numbers like '1.' "
    "inside the <p>.\n"
    "- Wrap centred lines (party names, the 'v.'/'vs' line, case numbers, dates) in "
    "<p style=\"text-align:center\">.\n"
    "- Wrap italic text in <em>, bold in <strong>. Catchword chains and coram lines "
    "are usually italic/small-caps -- preserve that.\n"
    "- Wrap indented block quotations / quoted statute or FIR extracts in "
    "<blockquote>.\n"
    "- Put repeating running headers (e.g. 'SUPREME COURT REPORTS [year]') and "
    "marginal side-notes in <p class=\"marginal\"> so they can be isolated.\n"
    "- Reproduce footnotes at the bottom in <p class=\"footnote\"> keeping their "
    "numbers.\n"
    "- Preserve tables as <table>. Do not summarise, translate, or omit anything."
)


@dataclass
class OcrPage:
    index: int
    html: str


class OcrError(RuntimeError):
    pass


def _rasterise(pdf_path: str, dpi: int) -> List[bytes]:
    """Render each PDF page to PNG bytes with PyMuPDF."""
    try:
        import pymupdf as fitz  # PyMuPDF >=1.24 exposes the `pymupdf` name
    except ImportError:
        try:
            import fitz  # older PyMuPDF fallback
        except ImportError as e:  # pragma: no cover
            raise OcrError(
                "PyMuPDF (pymupdf) is required for rasterisation: pip install pymupdf"
            ) from e
    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pages: List[bytes] = []
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        pages.append(pix.tobytes("png"))
    doc.close()
    return pages


def _post_page(png: bytes, page_no: int) -> str:
    """Send one page image to the unlimited-ocr chat/completions endpoint."""
    b64 = base64.b64encode(png).decode("ascii")
    url = SETTINGS.ocr_base_url + "/chat/completions"
    payload = {
        "model": SETTINGS.ocr_model,
        "temperature": 0,
        "max_tokens": 8192,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": _OCR_INSTRUCTION},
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
            data = r.json()
            content = data["choices"][0]["message"]["content"]
            return _clean_fragment(content)
        except Exception as e:  # noqa: BLE001 - retry any transport/parse error
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise OcrError(f"OCR failed for page {page_no}: {last_err}")


def _clean_fragment(content: str) -> str:
    """Strip ```html fences the model may add; keep raw HTML."""
    s = (content or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1] if "\n" in s else s
        if s.endswith("```"):
            s = s[: s.rfind("```")]
        s = s.strip()
        if s.lower().startswith("html"):
            s = s[4:].lstrip()
    return s


def ocr_pdf_to_pages(pdf_path: str, log=print) -> List[OcrPage]:
    """Rasterise + OCR every page. Returns per-page HTML fragments."""
    images = _rasterise(pdf_path, SETTINGS.ocr_dpi)
    log(f"[ocr] {len(images)} page(s) rasterised @ {SETTINGS.ocr_dpi} DPI; "
        f"model={SETTINGS.ocr_model} @ {SETTINGS.ocr_base_url}")
    pages: List[OcrPage] = []
    for i, png in enumerate(images):
        frag = _post_page(png, i)
        pages.append(OcrPage(index=i, html=frag))
        log(f"[ocr]   page {i + 1}/{len(images)} -> {len(frag)} chars")
    return pages


def assemble_html(pages: List[OcrPage], source_file: str) -> str:
    """Stitch per-page fragments into a single layout-replica HTML document."""
    body = "\n".join(
        f'<section class="ocr-page" data-page="{p.index}">\n{p.html}\n</section>'
        for p in pages
    )
    title = _html.escape(source_file)
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        f"<title>{title}</title>\n"
        f'<meta name="source-file" content="{title}">\n'
        f'<meta name="ocr-model" content="{_html.escape(SETTINGS.ocr_model)}">\n'
        f'<meta name="pages" content="{len(pages)}">\n'
        "<style>.marginal{color:#888;font-size:.8em}"
        ".footnote{font-size:.85em}blockquote{margin-left:2em}</style>\n"
        "</head>\n<body>\n" + body + "\n</body>\n</html>\n"
    )


def run_ocr(pdf_path: str, source_file: str, log=print) -> str:
    """Convenience: PDF path -> assembled layout HTML string."""
    pages = ocr_pdf_to_pages(pdf_path, log=log)
    return assemble_html(pages, source_file)

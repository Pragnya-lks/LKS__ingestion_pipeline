"""Engine orchestrator: PDF in -> two outputs (layout HTML + chunk JSON).

Pipeline (this is the flow ``run()`` implements below):

    PDF -> OCR (unlimited-ocr /v1) -> HTML layout replica  (stage 1, replicates the PDF)
                                   +> normalise to block stream (S3)  [html_parse]
        -> 2a boundary detection (S6)      one doc per case, mid-page safe   [boundary]
        -> 2b zone segmentation  (S7)      state machine + cue lexicon + gate + reasoning fallback [segment]
        -> 2c metadata extraction (S8.1)   parties, judges, dates, citations, acts ... (grounded)  [metadata]
        -> 2d semantic units      (S8.2)   numbered/unnumbered/quote-glue/headnote + role tagging  [units]
        -> 2e chunk composition   (S8.3)   big (<=2048) + small (<=256) sentence windows, loss-free [chunks]
        -> 2f verify + confidence (S10)    V1-V10 invariants, review flag    [verify]
        -> LKS Canonical Judgment JSON (S4)                                  [schema]

Two outputs are written to the storage directory beside the input PDF:
``<name>.ocr.html`` (stage 1) and ``<name>.chunks.json`` (stage 2). The
original PDF is never copied.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Optional

from .boundary import detect_boundaries
from .chunks import compose_chunks
from .config import SETTINGS
from .html_parse import parse_html
from .llm import GlmClient
from .metadata import extract_metadata
from .replica import (layout_pages_to_blocks, ocr_pdf_layout,
                      render_replica_html)
from .schema import build_document, build_judgment
from .segment import segment_zones
from .units import build_units
from .verify import verify


@dataclass
class Result:
    pdf_path: str
    html_path: Optional[str]
    json_path: Optional[str]
    storage_dir: str
    document: Optional[dict]
    layout_path: Optional[str] = None


def _write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def run(pdf_path: str, storage_dir: Optional[str] = None, use_llm: bool = True,
        html_only: bool = False, no_html: bool = False,
        from_html: Optional[str] = None, replica: bool = False,
        layout: bool = False, layout_only: bool = False, log=print) -> Result:
    pdf_path = os.path.abspath(pdf_path)
    source_file = os.path.basename(pdf_path)
    base = os.path.splitext(source_file)[0]
    # Outputs go to the `storage/` folder by default (keep your input PDFs there
    # too and inputs + outputs live together, like the reference set); pass
    # -o/storage_dir to redirect them. The original PDF is NEVER copied -- only
    # the .ocr.html and .chunks.json are produced.
    doc_dir = os.path.abspath(storage_dir or SETTINGS.storage_dir)
    os.makedirs(doc_dir, exist_ok=True)

    # ---- Stage 1 (vision): PDF --unlimited-ocr--> layout blocks ----------
    # The OCR model returns a block stream (text + bounding boxes). From it we
    # build (a) <name>.layout.html -- a structured HTML replica with the
    # toggleable PDF page image -- and (b) the normalised Block stream Stage 2
    # consumes. One Block per OCR box (the experiment's granularity).
    layout_path = None
    if from_html:
        with open(from_html, "r", encoding="utf-8") as f:
            html_str = f.read()
        log(f"[stage1] reusing HTML {from_html}")
        blocks = parse_html(html_str)
        if not no_html:
            layout_path = os.path.join(doc_dir, base + ".layout.html")
            _write(layout_path, html_str)
    else:
        log("[stage1] PDF -> unlimited-ocr layout (text + bounding boxes)")
        pages = ocr_pdf_layout(pdf_path, log=log)
        blocks = layout_pages_to_blocks(pages)
        if not no_html:
            layout_html = render_replica_html(pages, source_file)
            layout_path = os.path.join(doc_dir, base + ".layout.html")
            _write(layout_path, layout_html)
            log(f"[stage1] wrote {layout_path} ({len(layout_html)} chars)")

    html_path = layout_path

    if html_only:
        return Result(pdf_path, html_path, None, doc_dir, None, layout_path)

    # ---- Stage 2 (reasoning): blocks -> chunk JSON -----------------------
    log(f"[stage2] {len(blocks)} normalised block(s)")
    if not blocks:
        raise RuntimeError("no blocks from Stage 1; cannot chunk")

    llm = GlmClient() if use_llm else None
    spans = detect_boundaries(blocks)
    log(f"[stage2] {len(spans)} case boundary segment(s) detected")

    judgments: List[dict] = []
    for bi, (s, e) in enumerate(spans):
        seg = blocks[s:e + 1]
        # local re-index copies keep provenance stable within the segment
        segment_zones(seg, llm=llm, log=log)
        units = build_units(seg, llm=llm, log=log)
        meta = extract_metadata(units, seg, source_file, llm=llm, log=log)
        chunks = compose_chunks(units, log=log)
        ver = verify(seg, units, chunks, meta)
        log(f"[stage2] segment {bi}: coverage={ver['coverage_pct']}% "
            f"conf={ver['confidence']} review={ver['review_required']} "
            f"failures={ver['invariant_failures']}")
        judgments.append(build_judgment(meta, units, chunks, seg, ver, bi))

    document = build_document(judgments)
    json_path = os.path.join(doc_dir, base + ".chunks.json")
    _write(json_path, json.dumps(document, indent=2, ensure_ascii=False))
    log(f"[stage2] wrote {json_path} "
        f"({document['judgment_count']} judgment(s), status={document['status']})")

    return Result(pdf_path, html_path, json_path, doc_dir, document, layout_path)

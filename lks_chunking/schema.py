"""Section 4: LKS Canonical Judgment JSON assembler.

Field names match the schema consumed by the LKS ingestion loaders and the
reference Taxsutra/ExCus/VIL chunked outcomes exactly. List-valued fields stay
lists even when singleton.
"""
from __future__ import annotations

import hashlib
import uuid
from typing import List

from .config import ENGINE_VERSION, LEXICON_VERSION, SETTINGS
from .models import Block, Chunk, Unit, ZoneSpan


def doc_id(source_file: str, boundary_index: int) -> str:
    h = hashlib.sha1(f"{source_file}:{boundary_index}".encode("utf-8")).hexdigest()
    return h[:16]


def zone_spans(blocks: List[Block]) -> List[ZoneSpan]:
    spans: List[ZoneSpan] = []
    for b in blocks:
        if not b.zone:
            continue
        if spans and spans[-1].zone == b.zone:
            spans[-1].block_span[1] = b.index
            spans[-1].page_span[1] = b.page
        else:
            spans.append(ZoneSpan(zone=b.zone, page_span=[b.page, b.page],
                                  block_span=[b.index, b.index]))
    return spans


def build_judgment(meta: dict, units: List[Unit], chunks: List[Chunk],
                   blocks: List[Block], verification: dict,
                   boundary_index: int) -> dict:
    return {
        "doc_id": doc_id(meta["source_file"], boundary_index),
        "source": SETTINGS.default_source,
        "source_file": meta["source_file"],
        "title": meta.get("title"),
        "appellant": meta.get("appellant", []),
        "respondent": meta.get("respondent", []),
        "other_parties": meta.get("other_parties", []),
        "court": meta.get("court", []),
        "judge": meta.get("judge", []),
        "author_judge": meta.get("author_judge"),
        "decision_of_court": meta.get("decision_of_court", []),
        "case_number": meta.get("case_number"),
        "neutral_citation": meta.get("neutral_citation"),
        "journal_citation": meta.get("journal_citation"),
        "elt_journal_citation": meta.get("elt_journal_citation"),
        "order_date": meta.get("order_date"),
        "head_note": meta.get("head_note"),
        "catchwords": meta.get("catchwords", []),
        "acts_referred": meta.get("acts_referred", []),
        "keywords": meta.get("keywords", []),
        "citations": meta.get("citations", []),
        "counsel": meta.get("counsel", {"appellant": [], "respondent": [], "others": []}),
        "result": meta.get("result"),
        "zones": [z.to_json() for z in zone_spans(blocks)],
        "semantic_units": [u.to_json() for u in units],
        "chunks": [c.to_json() for c in chunks],
        "verification": verification,
        "engine_version": ENGINE_VERSION,
        "lexicon_version": LEXICON_VERSION,
    }


def build_document(judgments: List[dict]) -> dict:
    all_ok = all(not j["verification"]["review_required"] for j in judgments)
    return {
        "engine_version": ENGINE_VERSION,
        "job_id": str(uuid.uuid4()),
        "judgment_count": len(judgments),
        "judgments": judgments,
        "lexicon_version": LEXICON_VERSION,
        "org_id": "lks",
        "status": "Succeeded" if all_ok else "SucceededWithReview",
    }

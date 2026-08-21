"""LKS Judgment Chunking Engine.

A two-stage judgment ingestion pipeline implementing the Unsiloed Agentic
Parsing System spec v1.0 (Sections 5-13):

    Stage 1 (vision):  PDF  --unlimited-ocr-->  layout HTML
    Stage 2 (reasoning): HTML --state machine + GLM--> LKS Canonical Judgment JSON

Two artefacts are produced per PDF and stored together:
    <name>.ocr.html   -- the OCR layout replica (Stage 1 output)
    <name>.chunks.json -- the LKS Canonical Judgment JSON (Stage 2 output)
"""
from __future__ import annotations

from .config import SETTINGS, ENGINE_VERSION, LEXICON_VERSION

__all__ = ["SETTINGS", "ENGINE_VERSION", "LEXICON_VERSION", "run"]


def run(*args, **kwargs):  # pragma: no cover - thin re-export
    from .engine import run as _run

    return _run(*args, **kwargs)

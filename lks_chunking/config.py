"""Central configuration for the LKS Judgment Chunking Engine.

Every endpoint / model / path can be overridden by an environment variable
(a local ``.env`` file is loaded automatically via python-dotenv) so the same
code runs unchanged on any machine on the LKS network.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

try:  # optional: load a local .env if present
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional
    pass


ENGINE_VERSION = "0.1.1-dev"
LEXICON_VERSION = "0.1.1-dev"


def _norm_v1(base: str) -> str:
    """Return ``base`` guaranteed to end in ``/v1`` and no trailing slash."""
    base = (base or "").rstrip("/")
    if not base.endswith("/v1"):
        base = base + "/v1"
    return base


@dataclass
class Settings:
    # ---- Stage 1: OCR (vision) -- "unlimited ocr only, for all pages" --------
    ocr_base_url: str = field(
        default_factory=lambda: _norm_v1(
            os.getenv("UNLIMITED_OCR_BASE_URL", "http://20.20.20.205:18080/v1")
        )
    )
    ocr_model: str = field(
        default_factory=lambda: os.getenv("UNLIMITED_OCR_MODEL", "unlimited-ocr")
    )
    ocr_api_key: str = field(
        default_factory=lambda: os.getenv("UNLIMITED_OCR_API_KEY", "EMPTY")
    )
    # rasterisation DPI for PDF pages before sending to the OCR model
    ocr_dpi: int = field(default_factory=lambda: int(os.getenv("OCR_DPI", "200")))

    # ---- Stage 2: reasoning LLM (GLM) ---------------------------------------
    llm_base_url: str = field(
        default_factory=lambda: _norm_v1(
            os.getenv("LOCAL_LLM_GLM_BASE_URL", "http://192.168.101.171:32530")
        )
    )
    # model id is auto-detected from /models if left blank
    llm_model: str = field(default_factory=lambda: os.getenv("LOCAL_LLM_GLM_MODEL", ""))
    llm_api_key: str = field(
        default_factory=lambda: os.getenv("LOCAL_LLM_GLM_API_KEY", "EMPTY")
    )

    # ---- Storage: original pdf + ocr html + chunk json, together ------------
    storage_dir: str = field(
        default_factory=lambda: os.getenv("LKS_STORAGE_DIR", "storage")
    )

    # ---- Networking ---------------------------------------------------------
    # read timeout allows slow OCR/LLM responses; connect timeout fails fast when
    # the endpoint is unreachable (so the UI shows a clear error, not a long hang)
    http_timeout: int = field(default_factory=lambda: int(os.getenv("HTTP_TIMEOUT", "180")))
    http_connect_timeout: int = field(
        default_factory=lambda: int(os.getenv("HTTP_CONNECT_TIMEOUT", "12")))
    max_retries: int = field(default_factory=lambda: int(os.getenv("HTTP_MAX_RETRIES", "2")))

    # default source key stamped on every judgment (see spec Section 4)
    default_source: str = field(default_factory=lambda: os.getenv("LKS_SOURCE", "sc_reports"))


SETTINGS = Settings()

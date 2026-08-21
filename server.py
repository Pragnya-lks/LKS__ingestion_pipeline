"""FastAPI server for the LKS Judgment Chunking Engine.

Exposes the same pipeline the CLI uses (``lks_chunking.engine.run``) over HTTP and
serves a small white single-page UI:

    GET  /                      -> the web UI (web/index.html)
    POST /api/process           -> upload a PDF, run the engine, return a summary
    GET  /api/library           -> list every processed document (from storage/)
    GET  /api/doc/{name}/html   -> the unified <name>.ocr.html (visual replica)
    GET  /api/doc/{name}/chunks -> the <name>.chunks.json (LKS Canonical JSON)
    GET  /api/doc/{name}/pdf    -> the original uploaded PDF

Run it:
    .venv\\Scripts\\python.exe -m uvicorn server:app --reload --port 8000
or simply:
    .venv\\Scripts\\python.exe server.py
"""
from __future__ import annotations

import json
import os
import re
import threading
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from lks_chunking.config import SETTINGS
from lks_chunking.engine import run

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web")
STORAGE_DIR = os.path.abspath(SETTINGS.storage_dir)
os.makedirs(STORAGE_DIR, exist_ok=True)

app = FastAPI(title="LKS Judgment Chunking Engine", version="1.0.0")

# Background job registry: base-name -> {status: processing|done|error, ...}.
# Processing runs in a worker thread so the HTTP upload returns immediately and
# the browser polls for status (a long synchronous request would otherwise be
# dropped by the browser as "Failed to fetch").
JOBS: Dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()

_SAFE = re.compile(r"[^A-Za-z0-9._ ()-]+")


def _safe_base(filename: str) -> str:
    """Strip any path and unsafe characters; keep a clean base name (no ext)."""
    name = os.path.basename(filename or "").strip()
    name = _SAFE.sub("_", name)
    base = os.path.splitext(name)[0]
    return base or "document"


def _doc_paths(name: str):
    base = _safe_base(name)
    html = os.path.join(STORAGE_DIR, base + ".layout.html")
    # fall back to the older .ocr.html name if a doc predates the layout rename
    if not os.path.exists(html):
        legacy = os.path.join(STORAGE_DIR, base + ".ocr.html")
        if os.path.exists(legacy):
            html = legacy
    return {
        "base": base,
        "pdf": os.path.join(STORAGE_DIR, base + ".pdf"),
        "html": html,
        "chunks": os.path.join(STORAGE_DIR, base + ".chunks.json"),
    }


def _summarise(document: dict, base: str) -> dict:
    """Compact card/summary for the library and the process response."""
    judgments = document.get("judgments", []) if document else []
    first = judgments[0] if judgments else {}
    ver = first.get("verification", {}) if first else {}
    n_chunks = sum(len(j.get("chunks", [])) for j in judgments)
    return {
        "name": base,
        "title": first.get("title") or base,
        "status": document.get("status") if document else "Unknown",
        "judgment_count": document.get("judgment_count", len(judgments)),
        "chunk_count": n_chunks,
        "coverage_pct": ver.get("coverage_pct"),
        "confidence": ver.get("confidence"),
        "review_required": ver.get("review_required"),
        "html_url": f"/api/doc/{base}/html",
        "chunks_url": f"/api/doc/{base}/chunks",
        "pdf_url": f"/api/doc/{base}/pdf",
    }


# --------------------------------------------------------------------------- #
# UI                                                                          #
# --------------------------------------------------------------------------- #
@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    path = os.path.join(WEB_DIR, "index.html")
    if not os.path.exists(path):
        return HTMLResponse("<h1>UI not found</h1><p>web/index.html is missing.</p>",
                            status_code=500)
    with open(path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


# --------------------------------------------------------------------------- #
# API                                                                         #
# --------------------------------------------------------------------------- #
def _run_job(base: str, pdf_path: str, use_llm: bool) -> None:
    """Worker thread: run the full pipeline, then build the .layout.html."""
    try:
        res = run(pdf_path, storage_dir=STORAGE_DIR, use_llm=use_llm,
                  log=lambda *a: None)
        # page-for-page .layout.html for the HTML button. use_ocr=False -> no
        # extra OCR pass: born-digital PDFs get the exact text-layer replica;
        # scans fall back to page images.
        try:
            from lks_chunking.layout_html import render_layout_html
            html = render_layout_html(pdf_path, title=os.path.basename(pdf_path),
                                      use_ocr=False, log=lambda *a: None)
            with open(os.path.join(STORAGE_DIR, base + ".layout.html"),
                      "w", encoding="utf-8") as f:
                f.write(html)
        except Exception:  # noqa: BLE001 - HTML button falls back to .ocr.html
            pass
        summary = _summarise(res.document, base)
        with _JOBS_LOCK:
            JOBS[base] = {"status": "done", "summary": summary}
    except Exception as e:  # noqa: BLE001
        with _JOBS_LOCK:
            JOBS[base] = {"status": "error", "error": str(e)}


@app.post("/api/process", status_code=202)
async def process(file: UploadFile = File(...),
                  use_llm: bool = Form(False)) -> JSONResponse:
    """Accept the PDF, start processing in the background, return immediately."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf file.")

    paths = _doc_paths(file.filename)
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    with open(paths["pdf"], "wb") as f:
        f.write(data)

    base = paths["base"]
    with _JOBS_LOCK:
        JOBS[base] = {"status": "processing"}
    threading.Thread(target=_run_job, args=(base, paths["pdf"], use_llm),
                     daemon=True).start()
    return JSONResponse({"name": base, "status": "processing"}, status_code=202)


@app.get("/api/job/{name}")
def job_status(name: str) -> JSONResponse:
    """Poll a job. Returns {status: processing|done|error, ...}."""
    base = _safe_base(name)
    with _JOBS_LOCK:
        job = JOBS.get(base)
    if job is not None:
        return JSONResponse(job)
    # Not in memory (e.g. server restarted) -> derive from stored files.
    chunks = _doc_paths(base)["chunks"]
    if os.path.exists(chunks):
        try:
            with open(chunks, "r", encoding="utf-8") as f:
                return JSONResponse({"status": "done",
                                     "summary": _summarise(json.load(f), base)})
        except Exception:  # noqa: BLE001
            pass
    raise HTTPException(status_code=404, detail="No such job.")


@app.get("/api/library")
def library() -> JSONResponse:
    items: List[dict] = []
    for fn in sorted(os.listdir(STORAGE_DIR)):
        if not fn.endswith(".chunks.json"):
            continue
        base = fn[: -len(".chunks.json")]
        try:
            with open(os.path.join(STORAGE_DIR, fn), "r", encoding="utf-8") as f:
                document = json.load(f)
            items.append(_summarise(document, base))
        except Exception:  # noqa: BLE001 - skip unreadable entries
            continue
    return JSONResponse({"items": items})


@app.get("/api/doc/{name}/html", response_class=HTMLResponse)
def doc_html(name: str) -> HTMLResponse:
    p = _doc_paths(name)["html"]
    if not os.path.exists(p):
        raise HTTPException(status_code=404, detail="HTML not found for this document.")
    with open(p, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/doc/{name}/chunks")
def doc_chunks(name: str) -> FileResponse:
    p = _doc_paths(name)["chunks"]
    if not os.path.exists(p):
        raise HTTPException(status_code=404, detail="Chunks JSON not found.")
    return FileResponse(p, media_type="application/json")


@app.get("/api/doc/{name}/pdf")
def doc_pdf(name: str) -> FileResponse:
    p = _doc_paths(name)["pdf"]
    if not os.path.exists(p):
        raise HTTPException(status_code=404, detail="Original PDF not found.")
    return FileResponse(p, media_type="application/pdf")


if os.path.isdir(WEB_DIR):
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)

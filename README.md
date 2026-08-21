# LKS Judgment Chunking Engine

A two-stage judgment ingestion pipeline implementing the **LKS Judgment
Chunking Engine — Unsiloed Agentic Parsing System spec v1.0** (Sections 5–13).

```
PDF ─▶ OCR (unlimited-ocr /v1) ─▶ HTML layout replica  (stage 1, replicates the PDF)
                               └▶ normalise to block stream (§3)
    ─▶ 2a boundary detection (§6)      one doc per case, mid-page safe
    ─▶ 2b zone segmentation  (§7)      state machine + cue lexicon + gate + reasoning fallback
    ─▶ 2c metadata extraction (§8.1)   parties, judges, dates, citations, acts … (grounded)
    ─▶ 2d semantic units      (§8.2)   numbered/unnumbered/quote-glue/headnote + role tagging
    ─▶ 2e chunk composition   (§8.3)   big (≤2048) + small (≤256) sentence windows, loss-free
    ─▶ 2f verify + confidence (§10)    V1–V10 invariants, review flag
    ─▶ LKS Canonical Judgment JSON (§4)
```

Every PDF produces **exactly two outputs** (the original PDF is **not** copied),
written next to the input PDF by default — or into `-o/--out DIR`:

| File | Stage | Content |
|------|-------|---------|
| `<name>.ocr.html`    | 1 | the OCR layout replica (Stage 1) |
| `<name>.chunks.json` | 2 | the LKS Canonical Judgment JSON (Stage 2) |

## Endpoints

Configured in [`lks_chunking/config.py`](lks_chunking/config.py),
overridable by environment variable / `.env`:

- **OCR (Stage 1)** — `http://20.20.20.205:18080/v1`, OpenAI-compatible vision
  model **`unlimited-ocr`**. Every page of every PDF is rasterised (PyMuPDF)
  and POSTed to `/v1/chat/completions` as an image. *Unlimited OCR only, for
  all pages* — there is no text-layer shortcut.
  Env: `UNLIMITED_OCR_BASE_URL`, `UNLIMITED_OCR_MODEL`, `OCR_DPI`.
- **Reasoning LLM (Stage 2)** — `http://192.168.101.171:32530/v1`
  (`LOCAL_LLM_GLM_BASE_URL`). The model id is auto-detected from `/models` if
  `LOCAL_LLM_GLM_MODEL` is blank. GLM is the *constrained reasoning* pass: it
  classifies blocks the deterministic state machine could not, assigns roles
  the deterministic cues did not cover, and helps populate metadata — always
  validated (quote-a-token, invariant V9 grounding) before acceptance.

If an endpoint is unreachable the pipeline degrades gracefully: the GLM client
disables itself and the deterministic path still emits output.

## Install & run

```bash
pip install -r requirements.txt

# full pipeline (OCR + reasoning) — run on the LKS network.
# Keep your PDFs in storage/; outputs land there too (input + html + json
# together, like the reference sample set):
python -m lks_chunking "storage/input.pdf"

# send outputs to a different folder instead
python -m lks_chunking "storage/input.pdf" -o out/

# HTML layout replica ONLY (page-for-page, no chunking) -> input.layout.html
# born-digital PDF -> uses its text layer (no OCR); scan -> OCR builds the text
python -m lks_chunking "storage/input.pdf" --layout-only

# also produce a visual replica of the pages (positioned from OCR bboxes)
python -m lks_chunking "storage/input.pdf" --replica

# batch
python -m lks_chunking storage/a.pdf storage/b.pdf storage/c.pdf
```

The original PDF is **never copied** — only `<name>.ocr.html` and
`<name>.chunks.json` (plus `<name>.replica.html` with `--replica`) are written.

Options:

| Flag | Meaning |
|------|---------|
| `-o, --out DIR` | output folder for the outputs (default: `storage/`) |
| `--layout`          | also emit `<name>.layout.html`, a page-for-page HTML replica (PDF text layer if present, else OCR-built text) |
| `--layout-only`     | emit ONLY `<name>.layout.html`; skip OCR + chunking |
| `--replica`         | also emit `<name>.replica.html`, a positioned visual replica built from OCR bounding boxes |
| `--no-llm`          | deterministic only (disable the GLM fallback) |
| `--html-only`       | stop after Stage 1 (emit only the OCR HTML) |
| `--no-html`         | don't persist the HTML file |
| `--from-html FILE`  | skip OCR, reuse an existing `.ocr.html` (offline re-runs / testing) |

## Architecture (spec section → module)

| Spec | Module | Responsibility |
|------|--------|----------------|
| §5   | [`taxonomy.py`](lks_chunking/taxonomy.py) | closed zone taxonomy Z1–Z15 + role set |
| §7.1 | [`lexicon.py`](lks_chunking/lexicon.py) | high-precision cue regexes; citation / act / pinpoint patterns |
| §3   | [`ocr.py`](lks_chunking/ocr.py) → [`html_parse.py`](lks_chunking/html_parse.py) | PDF → OCR HTML → normalised block stream |
| —    | [`layout_html.py`](lks_chunking/layout_html.py) | `--layout`/`--layout-only`: page-for-page `<name>.layout.html` — text layer if present, else OCR-built, else image-only |
| —    | [`replica.py`](lks_chunking/replica.py) | optional `--replica`: positioned visual replica HTML from OCR bounding boxes |
| §6   | [`boundary.py`](lks_chunking/boundary.py) | Stage 2a case boundary detection (multi-case pages) |
| §7   | [`segment.py`](lks_chunking/segment.py) | Stage 2b zone state machine + Z12 gate + Z13 tail scan + LLM fallback |
| §8.1 | [`metadata.py`](lks_chunking/metadata.py) | Stage 2c grounded metadata extraction |
| §8.2 | [`units.py`](lks_chunking/units.py) | Stage 2d semantic units (numbered/unnumbered/quote-glue/headnote) + roles |
| §8.3 | [`chunks.py`](lks_chunking/chunks.py) | Stage 2e small→big chunk composition |
| §10  | [`verify.py`](lks_chunking/verify.py) | Stage 2f invariants V1–V10 + confidence |
| §4   | [`schema.py`](lks_chunking/schema.py) | LKS Canonical Judgment JSON assembler |
| —    | [`engine.py`](lks_chunking/engine.py) / [`__main__.py`](lks_chunking/__main__.py) | orchestrator + CLI + storage |

## Format playbooks (§9)

The four Supreme Court eras are all handled by the same hybrid machine:

- **Era A** (hot-metal SCR ~1950–63): unnumbered typographic-paragraph units,
  marginal date mining, multi-case pages (boundary detection mandatory).
- **Era B** (A–H margin letters ~1964–2000): pinpoint anchors preserved on units.
- **Era C** (structured SCR ~2000–22): fully numbered body (`1. Leave granted.`),
  subject heading → catchwords.
- **Era D** (digital SCR / INSC 2023+): labelled sections, neutral citation,
  asterisk author marker, chained Case-Law-Cited treatments.

## Self-verification (§10)

Hard invariants **V1, V2, V3, V4, V8, V9, V10** block emission and route to
review; soft **V5, V6, V7** lower confidence. `verification.review_required` is
set when any hard invariant fails or confidence < 0.85. The engine still emits
its best structured attempt (LKS holds low-confidence judgments in a staging
queue rather than rejecting).
```json
"verification": {"coverage_pct": 100.0, "invariant_failures": ["V6"],
                 "confidence": 0.95, "review_required": false}
```

## Output contract (§4)

One document object `{engine_version, job_id, judgment_count, judgments[],
lexicon_version, org_id, status}`; each judgment carries `doc_id, source,
source_file, title, appellant, respondent, other_parties, court, judge,
author_judge, decision_of_court, case_number, neutral_citation,
journal_citation, elt_journal_citation, order_date, head_note, catchwords,
acts_referred, keywords, citations, counsel, result, zones, semantic_units,
chunks, verification`. Field names match the existing LKS chunked outcomes
exactly.

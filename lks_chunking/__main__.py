"""CLI: python -m lks_chunking <pdf> [options]

Produces exactly two outputs (the original PDF is NOT copied), written into the
`storage/` folder by default (or into -o/--out DIR):
    <name>.ocr.html    (Stage 1 OCR layout HTML)
    <name>.chunks.json (Stage 2 LKS Canonical Judgment JSON)

Keep your input PDFs in `storage/` too and everything lives together there,
just like the reference sample set.
"""
from __future__ import annotations

import argparse
import sys

from .config import SETTINGS
from .engine import run


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="lks_chunking",
        description="LKS Judgment Chunking Engine (PDF -> OCR HTML + chunk JSON)")
    p.add_argument("pdf", nargs="+", help="input PDF file(s)")
    p.add_argument("-o", "--out", "--storage", dest="out",
                   default=SETTINGS.storage_dir,
                   help=f"output directory for the .ocr.html and .chunks.json "
                        f"(default: {SETTINGS.storage_dir}/). The original PDF is "
                        f"never copied.")
    p.add_argument("--no-llm", action="store_true",
                   help="disable the GLM reasoning fallback (deterministic only)")
    p.add_argument("--html-only", action="store_true",
                   help="stop after Stage 1 (emit only the OCR HTML)")
    p.add_argument("--no-html", action="store_true",
                   help="do not write the OCR HTML file (still needed internally)")
    p.add_argument("--from-html", default=None,
                   help="skip OCR and reuse an existing OCR HTML file (single PDF)")
    p.add_argument("--replica", action="store_true",
                   help="also emit <name>.replica.html: a positioned visual "
                        "replica of the PDF built from OCR bounding boxes")
    p.add_argument("--layout", action="store_true",
                   help="also emit <name>.layout.html: a page-for-page HTML "
                        "replica from the PDF's own text layer (no OCR)")
    p.add_argument("--layout-only", action="store_true",
                   help="emit ONLY <name>.layout.html and skip OCR + chunking")
    args = p.parse_args(argv)

    rc = 0
    for pdf in args.pdf:
        print(f"\n=== {pdf} ===")
        try:
            res = run(pdf, storage_dir=args.out, use_llm=not args.no_llm,
                      html_only=args.html_only, no_html=args.no_html,
                      from_html=args.from_html, replica=args.replica,
                      layout=args.layout, layout_only=args.layout_only)
            print(f"[done] output dir: {res.storage_dir}")
            if res.layout_path:
                print(f"[done] layout : {res.layout_path}")
            if res.html_path:
                print(f"[done] html   : {res.html_path}")
            if res.json_path:
                print(f"[done] json   : {res.json_path}")
        except Exception as e:  # noqa: BLE001
            print(f"[error] {pdf}: {e}", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

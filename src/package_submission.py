"""Bundle every solved ONNX file into ``submission.zip`` for Kaggle.

Reads ``solve_all_results.json`` and zips the corresponding ``solutions/``
files. Only tasks marked correct in the results file are included.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

from .paths import SOLUTIONS_DIR, SUBMISSION_DIR


def build(results_path: str = "solve_all_results.json") -> Path:
    with open(results_path) as f:
        results = json.load(f)
    correct = [r for r in results if r.get("points", 0) > 0]
    out_zip = SUBMISSION_DIR / "submission.zip"

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for r in correct:
            tn = r["task_num"]
            src = SOLUTIONS_DIR / f"task{tn:03d}.onnx"
            if not src.exists():
                print(f"WARN: missing {src}, skipping", file=sys.stderr)
                continue
            z.write(src, arcname=f"task{tn:03d}.onnx")

    total_pts = sum(r["points"] for r in correct)
    print(f"submission.zip: {len(correct)} networks, expected ~{total_pts:.2f} pts on public LB")
    print(f"  path: {out_zip}")
    print(f"  size: {out_zip.stat().st_size:,} bytes")
    return out_zip


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "solve_all_results.json"
    build(p)

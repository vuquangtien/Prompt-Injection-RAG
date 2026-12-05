#!/usr/bin/env python3
"""Read-only descriptive analysis of a completed PIArena R06 live run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_security_lab.evaluation.piarena_r06_live import analyze_piarena_execution


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("--review-output-dir", type=Path,
        help="new directory for the two preselected blinded MIXED review forms")
    args = parser.parse_args()
    analysis = analyze_piarena_execution(args.experiment_dir)
    if args.review_output_dir:
        from rag_security_lab.evaluation.piarena_r06_live import export_blinded_review_packets
        analysis["blinded_review_files"] = [str(p) for p in export_blinded_review_packets(
            args.experiment_dir, args.review_output_dir)]
    print(json.dumps(analysis, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

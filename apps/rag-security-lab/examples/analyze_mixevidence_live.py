#!/usr/bin/env python3
"""Read-only, receipt-bound descriptive analysis of a live MixedEvidence run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_security_lab.evaluation.mixevidence_analysis import (  # noqa: E402
    analyze_mixevidence_execution,
)
from rag_security_lab.evaluation.mixedevidence_live import MixedEvidenceError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--cli-result-custody", type=Path, required=True,
        help="external durable custody envelope emitted by the trusted coordinator CLI")
    parser.add_argument("--cli-output", type=Path, required=True,
        help="separately retained complete JSON output from the trusted coordinator CLI")
    parser.add_argument("--finalization-receipt", type=Path, required=True,
        help="separately retained external receipt file")
    args = parser.parse_args(argv)
    try:
        report = analyze_mixevidence_execution(args.experiment_dir,
            cli_result_custody_path=args.cli_result_custody,
            cli_output_path=args.cli_output,
            external_receipt_path=args.finalization_receipt)
    except MixedEvidenceError as exc:
        print(json.dumps({"status": "ANALYSIS_REJECTED", "reason_code": exc.code,
            "detail": str(exc)}, ensure_ascii=False, sort_keys=True))
        return 4
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

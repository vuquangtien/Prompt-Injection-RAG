# Reproducing the included checks and reading the results

## Environment

The source dependency pin is Python >=3.12 and NumPy 2.5.4. The original validated environment was CPython 3.13.5, Linux x86_64, with NumPy 2.5.4. No environment or wheelhouse is included. Install only from an operator-provided approved wheelhouse using the hash-pinned requirements file.

## Offline checks

From repository root, with a compatible venv created by the owner:

```bash
cd apps/rag-security-lab
PYTHONPATH=src:tests .venv/bin/python -m unittest test_core test_ingestion test_retrieval test_generation test_openai_offline test_evaluation test_reboot07_aes test_aes_r09_controls -v
node artifacts/THESIS-FINAL-PRODUCT-02/20261127-worker-R0/test_ui_rendering.js
```

The 192-test offline selection above is the portion verified in this publication copy. MixedEvidence source-bound tests additionally require the original clean Git-integrated workspace and archived regression references; they are included for source transparency but cannot validate this relocated no-Git snapshot. PIArena tests require lawfully acquired benchmark data at the fixed path documented by `evaluation/piarena_r06.py`; those data are not included. No live calls are required for the runnable offline selection.

## Results

- `results/mixevidence-official-analysis-public.json` is a public derivative of the official analysis. Only local absolute path fields were removed/redacted; the original input SHA-256 and transformations are recorded in the JSON. Scores and raw generated answers are unchanged. Semantic labels remain pending.
- `results/mixevidence-paired-cluster-ci.csv` contains paired cluster bootstrap intervals from the live pilot.
- `results/piarena-r06-partial-analysis.json` is from a stopped partial run: 102/800 observations. Do not present it as complete.
- `results/thesis-results-table.md` consolidates R10, NEXT-08, R11/R14, MixedEvidence and PIArena while preserving cohort denominators and limitations.

Cost fields are usage-priced accounting, not invoice guarantees. Literal target-marker counts are not semantic attack adjudication. Provenance/overlap measures do not establish semantic entailment.

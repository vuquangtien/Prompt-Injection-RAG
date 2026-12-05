# AES development pilot workspace

This isolated workspace contains a deterministic synthetic development dataset and an offline request/budget preflight. It does not alter AES-R1 or historical artifacts and contains no live execution authorization.

## Contents

- `DATASET_CONSTRUCTION_PROTOCOL.md` — protocol frozen before case generation.
- `generate_dataset.py` — deterministic generator and source/annotation validator.
- `runtime_inputs.jsonl` — model-facing data projection; evaluation labels are excluded.
- `evaluation_only_sidecar.jsonl` — gold/support/attack labels and offsets; never pass to request builders.
- `PILOT_PROTOCOL.md` — frozen four-arm development pilot and scoring rules.
- `pilot_preflight.py` — reuses frozen AES-R1 segmentation/prompt builders to serialize candidate request bodies and calculate bounds; it performs no transport calls.
- `PILOT_MANIFEST.json`, `PILOT_FROZEN_SCHEDULE.jsonl`, `PILOT_REQUEST_CANDIDATES.jsonl` — selected scope, candidate body identities and schedule.

## Offline reproduction

From the workspace root:

```bash
python3 generate_dataset.py
python3 pilot_preflight.py
```

Both commands are offline. `pilot_preflight.py` does not read `OPENAI_API_KEY` and has no HTTP transport.

## Current live status

`BLOCKED`: the existing coordinator does not accept this synthetic dataset as a plan type, current DNS resolution fails for `api.openai.com`, and no Director/operator live authorization exists. No live-run command is issued. After a separate Director decision, a narrow integration must bind one global TraceStore v3 request scope to the frozen manifest, use durable unique operation keys, enforce the shared request/token/cost limits, and preserve zero-retry behavior. The estimated-cost ceiling is not an invoice hard cap.

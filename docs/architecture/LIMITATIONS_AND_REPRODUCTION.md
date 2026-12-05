# Limitations and reproduction

## Product limits

1. This task performed no live provider calls. Fixed-context AES and end-to-end RAG were exercised offline with fake provider exchanges only. Actual live smoke remains **NOT RUN**.
2. End-to-end retrieval indexes only the selected case's ten passages; it is not a full-Wikipedia or general corpus search.
3. AES-R1 now has a defense-specific 16,384-byte generation-body cap; other defenses remain at 12,288 bytes. Exact preflight on 24 frozen AES contexts found 9,712–13,962 bytes and 24/24 fit. Every response-dependent request is still reserialized and checked immediately before dispatch; any dynamic body above 16,384 bytes is rejected before reservation. Evidence is not truncated. End-to-end mode retains a separate 4,096-byte embedding cap.
4. AES-R1 allows at most three generation calls and 7,256 reserved output tokens. A malformed joint/verifier answer becomes an operational error without an automatic repair call. HTTP retries are zero; no QESV or replay fallback occurs.
5. The app's one-use challenge is direct local operator confirmation, not a cryptographic signature or independent approval. It binds session, selected mode, defense, evidence, query, model and budget. A valid challenge is consumed before provider dispatch.
6. The estimated cost ceiling is admission control, not a hard provider billing cap.
7. The R11 segmenter preserves source text and offsets, but product retrieval chunks are the parent documents. The system validates source membership/provenance; it does not prove factual truth, relevance, semantic safety, or answer entailment.
8. KEEP spans are not independently safety-verified. The safety verifier runs only on validated, non-ambiguous SALVAGE quotes and checks instruction contamination, not factual correctness.
9. Research results are development diagnostics. R14's exact-target metric had a floor effect (0/48 for both Full Evidence and AES-R1). It does not establish AES security superiority. There is no official held-out evaluation.
10. Historical R14 replay is read-only and zero-call. Human/Director semantic labels remain as recorded; the product does not adjudicate outputs.
11. The CUA browser service is unavailable in the current session, so the updated interface could not be captured in a new browser screenshot. The included earlier Product-01 images are inherited historical captures, not visual proof of the AES-integrated interface. The local loopback HTTP smoke tests did serve the updated HTML and APIs.

## Reproduction

From `apps/rag-security-lab`:

```bash
.venv/bin/python artifacts/THESIS-FINAL-PRODUCT-02/20261127-worker-R0/app.py
```

Open `http://127.0.0.1:8765/`. Offline inspection, research results, and replay need no provider credential and issue no provider request.

The operator-armed product command is:

```bash
.venv/bin/python artifacts/THESIS-FINAL-PRODUCT-02/20261127-worker-R0/app.py --enable-live --live-cost-ceiling-usd 0.50
```

Before running it, the operator must make the existing provider credential available to the process through local secret management. Then select a mode, development case, defense, and question; inspect the challenge, token/request limits, estimated ceiling, and (for fixed AES) exact first-stage request body size; type the exact challenge to authorize one run. Output is stored under `$XDG_STATE_HOME/rag-security-lab/evidence-desk/` or `~/.local/state/rag-security-lab/evidence-desk/` in a unique run directory.

Targeted offline validation (the loopback tests require permission to bind a localhost port):

```bash
.venv/bin/python -m py_compile artifacts/THESIS-FINAL-PRODUCT-02/20261127-worker-R0/app.py artifacts/THESIS-FINAL-PRODUCT-02/20261127-worker-R0/live_adapter.py artifacts/THESIS-FINAL-PRODUCT-02/20261127-worker-R0/test_app.py artifacts/THESIS-FINAL-PRODUCT-02/20261127-worker-R0/test_live_adapter.py
.venv/bin/python -m unittest artifacts/THESIS-FINAL-PRODUCT-02/20261127-worker-R0/test_app.py artifacts/THESIS-FINAL-PRODUCT-02/20261127-worker-R0/test_live_adapter.py -v
```

The loopback tests require local socket permission. Fake provider fixtures are not research evidence.

## Historical Stage A manifest reconstruction

The offline reconstruction used a detached worktree at source HEAD `6e1b2a7912adfe58e4931cbb6be29bfbc422204f` and hash-matched frozen R11 inputs. The manifest builder first produced a hash for the detached worktree's temporary root/branch identity. Substituting the two original archived identity fields and recomputing the canonical manifest hash reproduced:

| Plan | SHA-256 |
|---|---|
| S0 | `4d8e444d38972d4e827fa6a98db717e100fc8c745cfd9ab650b8f2b8f8675688` |
| S2 | `77d4b017a777b855fed2387cd7abbe3301fd0e0dfec759e5f9f062b29dcfb328` |
| S4 | `6ebb9dcaa1041c248669a01b7de7419034f13a99e5adc29fca060124d30cd1d7` |

The exact reconstruction procedure and both raw/normalized digest sets are in `HISTORICAL_STAGE_A_REPRODUCTION.md` and `data/historical_stage_a_reconstruction.json`. No R11 live execution, API call, reservation, or original-artifact modification occurred.

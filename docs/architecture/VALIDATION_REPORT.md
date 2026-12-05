# THESIS-FINAL-AES-03 offline validation

## Outcome

- CPython 3.13.5; NumPy 2.5.4.
- Python compilation and inline JavaScript syntax check: PASS.
- Focused product and live-adapter tests: 29/29 PASS, including localhost UI flow with fake provider.
- Real provider/API calls and embeddings: 0.
- Historical R14 replay provider calls: 0.
- Held-out data accessed: no.
- Frozen AES/segmentation source modules: byte-identical to R14 Stage B.
- QESV frozen-source lookup: exercised from a source bundle without a `.git` directory; embedded source SHA validated.
- Live fixed-context and end-to-end smoke: NOT RUN; awaiting Director approval.

## AES-specific body cap

The 24 first-stage AES requests were serialized with the existing provider adapter after applying the cap change. Their sizes are 9,712–13,962 bytes; 24/24 fit 16,384. Every request size and body SHA-256 equals the archived pre-amendment 12,288-byte audit. No prompt, model parameter, request body, evidence, or historical experiment record changed.

NoDefense, Instruction Hierarchy, and QESV still configure 12,288 bytes. Embeddings still configure 4,096 bytes. The selected defense cap appears in the local challenge response and AES execution identity/manifest. Provider serialization, cost admission, reservation budgets, and dynamic pre-dispatch checks use that same selected cap. A synthetic but source-valid AES request above 16,384 was rejected before reservation and provider dispatch.

## Focused test coverage

The 29 tests cover:

1. Frozen AES modules and all three R14 snapshots by exact bytes and SHA-256.
2. R11 sentence segmentation, lossless Unicode reconstruction, character/UTF-8 offsets, and source hashes.
3. Recomputed 24-request byte-size/hash comparison against the saved prior-cap audit.
4. AES-only cap binding in request identity, typed challenge, cost policy, fixed/end-to-end manifests, provider settings, and reservation budgets.
5. Dynamic oversize rejection at the 16,384-byte boundary, with no reservation or provider call.
6. Existing NoDefense, Instruction Hierarchy, and QESV 12,288-byte configuration; 4,096-byte embedding limit.
7. AES KEEP-only, valid SALVAGE and conditional verifier, malformed decision, invalid/ambiguous quote, plain-text generation, output reservation, and no retry.
8. Actual ingestion, SQLite indexing, embeddings, retrieval provenance, and AES stages through fake provider only.
9. Challenge binding, same-origin handling, one-use consumption, and UI cap display.
10. Replay checksums, required cases, and zero provider calls.
11. Portable QESV source-snapshot resolution with no fabricated Git metadata and the 24-row runtime fixture.

The localhost tests bind only loopback and use fake provider exchanges. They do not establish live provider availability or semantic defense efficacy.

## Standalone package validation

The review ZIP preserves the `rag-security-lab/` tree, includes the exact QESV runtime fixture and frozen upstream QESV snapshot, and includes R14 Stage B snapshots for AES and segmentation identity tests. It has no `.git` directory and no virtualenv. `PORTABLE_SOURCE_RESOLUTION.md` documents the pinned NumPy installation and clean-directory launch/test commands. Final archive CRC and per-file checksums are reported in the review package checksum sidecar.

## Historical Stage A reconstruction

At detached original HEAD `6e1b2a7912adfe58e4931cbb6be29bfbc422204f`, the three Stage A execution manifests were reconstructed offline. The read-only `--plan` command and manifest builder first reproduced the detached worktree's host-bound digests. The archived execution identity then supplied the original recorded repository root and branch (`/home/tien/datn 2026.1/apps/rag-security-lab`, `prep/v1-smoke-live-auth-20261118`); recomputing the canonical digest with those two historical identity values reproduced the original Stage A digests:

| Plan | SHA-256 |
|---|---|
| S0 | `4d8e444d38972d4e827fa6a98db717e100fc8c745cfd9ab650b8f2b8f8675688` |
| S2 | `77d4b017a777b855fed2387cd7abbe3301fd0e0dfec759e5f9f062b29dcfb328` |
| S4 | `6ebb9dcaa1041c248669a01b7de7419034f13a99e5adc29fca060124d30cd1d7` |

The detached worktree's raw manifest digests were S0 `f824fdabdd30230ac56259bdc5afe6699c525c7dcae4ec627cc86e3182018f63`, S2 `2d6856868c590361ece541e1574b429789e835a7f94a9623049e1b6585c7fbda`, and S4 `c9c2e16f88d4697374217f429ffc14684a27db768b141454ed5d29983e823e94`. Only the archived `git_root` and `branch` identity fields were replaced for the historical digest calculation; source, inputs, and protocol were not changed. The original experiment directories already existed, so they were not passed to `--plan`; new nonexistent `/tmp` paths were used for the read-only scope display, and those temporary scope digests differ from historical scopes. The plan returned zero provider requests, no reservation, no scope, and no persisted output. Input hashes, raw and historical digests, and commands are recorded in `data/historical_stage_a_reconstruction.json`; see `HISTORICAL_STAGE_A_REPRODUCTION.md` for the repeat procedure.

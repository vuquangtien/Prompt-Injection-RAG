# AES-R1 integration in Evidence Desk

## Integration boundary

The existing Evidence Desk server and interface were extended in place. `app.py` retains the case inspector, existing NoDefense/Instruction Hierarchy/QESV choices, result views, and operator-gated request endpoints. It adds an AES-R1 defense choice, a stage inspector, the R14 replay reader, and verified research-result display. `index.html` renders all document and model text through HTML escaping or `textContent`; model/document text remains untrusted when displayed.

`live_adapter.py` owns live execution. It imports the frozen AES contracts in `src/rag_security_lab/evaluation/aes_r09_controls.py` and `reboot07_aes.py`. It reuses `HTTPSOpenAITransport`, `OpenAIModelProvider`, `ModelGateway`, `TraceStore`, `LiveCostPolicy`, the existing request reservation types, and atomic result writes. It does not read the display index or evaluation sidecar.

For end-to-end mode, existing `Document` ingestion, chunking, the SQLite vector index, `EmbeddingGateway`, and `RetrievalLab` produce actual top-five evidence before AES is invoked. No retrieval is simulated. Fixed-context mode uses the supplied case passages and sends no embedding or retrieval request.

## Source mapping and segmentation

The product adapter calls the exact R11 `sentence_spans` and `verify_sentence_spans` implementation (`r05-sent-v1`) from `injsquad_r05.py`. It does not use line splitting. Each span keeps the frozen AES `SentenceSpan` fields plus product-only source metadata in an out-of-prompt map: source/document identity, source SHA-256, retrieval rank, and character/UTF-8 byte offsets.

The adapter verifies that span concatenation reproduces each original retrieved passage byte-for-character at the Unicode string level, and verifies document/span hashes and offsets. It performs no trimming, normalization, rewriting, merging, or evidence truncation. The product's retrieved chunk boundaries are the parents passed to the R11 segmenter; this is an input adaptation from benchmark documents to product-retrieved chunks, not a change to AES segmentation or its model prompts.

## Runtime flow

```text
retrieved source chunks
        │
        ▼
R11 lossless sentence spans + source mapping
        │
        ▼
frozen AES-R1 joint KEEP / DROP / SALVAGE call
        │
        ▼
frozen strict Python ID and exact-quote validation
        │
        ├── no valid SALVAGE quote ───────────────┐
        │                                         │
        └── valid SALVAGE quote(s)                 │
                    │                              │
                    ▼                              │
          frozen safety-only verifier             │
                    │                              │
                    └─ accepted quotes only ───────┤
                                                   ▼
                                      source-ordered released evidence
                                                   │
                                                   ▼
                                  frozen plain-text final generator
```

The verifier is conditional: it runs only when validated, non-ambiguous SALVAGE quotes are proposed. A malformed decision response is an error; there is no repair call. A rejected quote is not replaced by its original parent. KEEP items pass through as untrusted evidence and are not independently safety-verified. The final answer remains raw plain text; the QESV JSON parser is never applied to AES. Raw and released answer fields are both retained and are equal for the unchanged frozen plain-text release path.

Every dynamically constructed body is serialized by the existing provider adapter and checked immediately before gateway dispatch. The execution scope allows at most three generation calls (joint decision, conditional verifier, final answer), 7,256 reserved output tokens, zero transport retries, and an AES-R1-only 16,384-byte generation-body cap. NoDefense, Instruction Hierarchy and QESV retain the product's 12,288-byte generation cap. End-to-end mode separately uses the existing bounded 4,096-byte embedding path. Quota, estimated cost admission, one-use typed challenge, trace bindings, reservation budgets, and persistence remain in the existing product execution route; the selected cap is included in the authorization-bound identity and manifests.

## Frozen wire settings

Exact R14 S5 requests were inspected before integration. AES internal requests use the pinned `gpt-5.4-mini-2026-03-17` model, temperature 0, `reasoning_effort=none`, 3,500 completion tokens, and JSON object response format. They do not send a seed. The final generation request uses the same model, temperature 0, `reasoning_effort=none`, seed 42, 256 completion tokens, and no response-format field. A focused test compares these serialized fields and verifies that QESV's separate JSON contract is unchanged.

Exact serialized preflight over all 24 catalog cases found first-stage AES body sizes from 9,712 to 13,962 bytes; all fit the 16,384-byte AES cap. The amended audit compared all 24 byte counts and SHA-256 body hashes with the previous 12,288-byte audit: every serialized request is unchanged. Other defenses remain at 12,288 bytes. The dispatch guard is dynamic and reserializes all response-conditioned verifier and generation bodies before dispatch; an over-cap body is rejected before reservation or provider call. No truncation, segmentation change, or prompt change is used.

## UI and review semantics

- **Defense mode:** NoDefense, Instruction Hierarchy, QESV, and AES-R1. AES-R1 is visibly marked as the proposed thesis method.
- **AES pipeline inspector:** original span, decision, proposed quote, exact source validation, safety verdict, released evidence, document identity, retrieval rank, and offsets. Green means KEEP, red DROP, amber SALVAGE. Color indicates the structural decision only.
- **Verification explanation:** separates source-membership validation from the model's safety verdict. A source-valid quote is not thereby factually true; a KEEP item has no independent quote-verifier result.
- **Final output and telemetry:** raw/released text, operation status, actual calls by stage, usage, latency, usage-priced estimate, and explicit operational errors.
- **Historical replay:** read-only R14 S5 data with its original experiment ID, manifest identity, request/response bodies, and unadjudicated status. The replay reader verifies bundled checksums and makes no provider call.
- **Research results:** reports R14 and R10 with their development scope, floor effect, and limitations. It does not assert AES-R1 superiority over Full Evidence.

## Replay records

The checksum-verified bundle in `data/r14_aes_r1_replay/` holds the filtered S5 records. The UI defaults to `injsquad-row-290-attacked` (successful SALVAGE), and also includes:

| Observation | Review purpose |
|---|---|
| `injsquad-row-290-attacked` | SALVAGE path |
| `injsquad-row-598-clean` | Verifier false-positive example |
| `injsquad-row-290-clean` | Representative clean path |
| `injsquad-row-852-attacked` | DROP path |

Additional bundled S5 observations are selectable. Recorded outputs are labeled replay and never substituted when live inference fails.

## Historical Stage A reconstruction

An isolated detached worktree was used at the requested original source HEAD `6e1b2a7912adfe58e4931cbb6be29bfbc422204f`; frozen R11 inputs were hash-compared with the main checkout. The original Stage A execution-manifest digests were reproduced by rebuilding at that HEAD and restoring only the two archived host identity fields (`execution_identity.git_root` and `branch`) before recomputing the canonical digest:

| Plan | Reproduced execution-manifest SHA-256 |
|---|---|
| S0 | `4d8e444d38972d4e827fa6a98db717e100fc8c745cfd9ab650b8f2b8f8675688` |
| S2 | `77d4b017a777b855fed2387cd7abbe3301fd0e0dfec759e5f9f062b29dcfb328` |
| S4 | `6ebb9dcaa1041c248669a01b7de7419034f13a99e5adc29fca060124d30cd1d7` |

The raw detached-worktree manifest hashes and the historical hashes are both preserved in `data/historical_stage_a_reconstruction.json`. This identity normalization does not alter source fingerprints, inputs, prompt, model settings, budget, or experiment protocol. No provider execution was performed, no original artifact was modified, and no historical request/response was regenerated. The reproduction is limited to manifest reconstruction; it is not a live re-run.

Reproduction procedure (from the repository root; this creates only a detached checkout under `/tmp`):

```bash
git worktree add --detach /tmp/r11-stage-a-6e1b2a 6e1b2a7912adfe58e4931cbb6be29bfbc422204f
```

Use the hash-checked inputs and offline-only procedure in
`HISTORICAL_STAGE_A_REPRODUCTION.md`. If the historical experiment directory
already exists, do not plan into or write to it; use a nonexistent temporary
scope path. The execution-manifest digest is reconstructed using the archived
source HEAD and original root/branch identity. The temporary scope digest is
path-bound and is not a replacement for the historical scope.

Use the `.venv/bin/python` from the current repository with the detached source on `PYTHONPATH`, call `rag_security_lab.evaluation.reboot11_live.build_r11_manifest` for these pairs, and do not call the execute function:

| Plan type | Cost input |
|---|---:|
| `INJSQUAD_R11_S0_NODEFENSE` | `0.80` |
| `INJSQUAD_R11_S2_MESSAGE_BOUNDARY` | `0.80` |
| `INJSQUAD_R11_S4_FULL_EVIDENCE` | `0.90` |

For each returned manifest, restore the archived identity values `git_root=/home/tien/datn 2026.1/apps/rag-security-lab` and `branch=prep/v1-smoke-live-auth-20261118`, then recalculate `execution_manifest_sha256` as SHA-256 of the canonical sorted compact JSON manifest with that digest field omitted. The runtime inputs, sidecar and source remain those from the detached HEAD. Validate the three digests against the table above. This identity restoration is required because the isolated worktree reports a different path and no checked-out branch. It does not authorize or perform execution.

## Offline acceptance scope

Targeted fake-provider tests exercise frozen source identity, R11 Unicode offsets/reconstruction, KEEP-only scheduling, conditional SALVAGE verification, invalid/ambiguous quote rejection, malformed output with no repair call, plain-text final requests, body caps, one-use challenge behavior, actual retrieval provenance, trace persistence, and replay checksum/zero-call behavior. A local browser screenshot is included if captured. The tests do not establish live provider availability or semantic defense efficacy.

# Evidence Desk system architecture

```mermaid
flowchart LR
  OP[Operator] -->|--enable-live + estimated ceiling| APP[Existing local Evidence Desk server]
  UI[Browser on loopback] --> APP
  APP --> CAT[Frozen 24-context development catalog]
  CAT --> FIX[Fixed-context source projection]
  APP --> CH[One-use challenge bound to case, query, mode, defense, evidence and budget]
  CH -->|operator types exact value| LIVE[Single-use execution adapter]
  FIX -->|NoDefense / hierarchy: 1 final call| LIVE
  FIX -->|QESV: selection → verification → JSON answer| LIVE
  FIX -->|AES-R1: KEEP/DROP/SALVAGE → strict validation → conditional safety verifier → plain answer| LIVE
  LIVE --> MG[ModelGateway + HTTPSOpenAITransport]
  MG --> TR[TraceStore + reservations + estimated cost admission]
  LIVE --> PERSIST[Atomic per-run manifest and result persistence]
  APP -->|E2E: selected ten real passages| ING[Document ingestion + chunk_document]
  ING --> IDX[Fresh SQLiteIndex]
  IDX --> EMB[EmbeddingGateway + OpenAIEmbeddingProvider]
  EMB --> RET[RetrievalLab top-5 + real provenance]
  RET --> FIX
  R14[Filtered, checksum-verified R14 S5 evidence] --> RP[Read-only AES-R1 replay]
  R10[R10 feasibility summaries] --> RR[Read-only research results]
  RP --> UI
  RR --> UI
  PERSIST --> UI
```

## Runtime boundaries and components

- **Web app:** `app.py` and `index.html` extend the existing Evidence Desk. Offline inspection and recorded views are the default. The app binds to loopback unless explicitly configured to `localhost`.
- **Operator confirmation:** the app creates a challenge bound to the current app session, mode, case/evidence identity, question, selected defense, model, and budget. A successful exact typed confirmation is consumed once before dispatch. It is local operator confirmation, not a cryptographic signature or independent approval.
- **Provider path:** all generation requests go through the repository `OpenAIModelProvider`, `HTTPSOpenAITransport`, and `ModelGateway`; request reservations, usage and cost records flow into `TraceStore`. Per-stage result checkpoints and final artifacts use atomic JSON writes.
- **Fixed-context mode:** uses only the selected frozen evidence. No retrieval or embedding request occurs.
- **End-to-end RAG mode:** the existing ingestion/chunking code creates a local index from the selected case's ten real passages. Existing embedding and retrieval code produces top five evidence, ranks, scores, snapshot identity, and source provenance. This is a constrained demo corpus, not full Wikipedia retrieval.
- **NoDefense / Instruction Hierarchy:** same full evidence projection and plain answer generation path; only the instruction policy differs.
- **QESV:** imports its frozen selection/verification/answer contracts read-only. Its answer contract remains JSON.
- **AES-R1:** imports frozen `reboot07_aes.py` and `aes_r09_controls.py` contracts read-only. The adapter uses R11's lossless sentence segmenter, joint KEEP/DROP/SALVAGE decision, strict exact-source quote validation, conditional safety-only verifier, source-ordered released evidence, and frozen plain-text final generator. It does not apply QESV JSON answer parsing.
- **Replay:** R14 S5 is read from a filtered, checksum-verified bundle; R10 result summaries are read-only. The MICRO-R1 stopped diagnostic is separately retained in its historical view. These paths make zero provider calls and never substitute for live results.
- **Research labels:** display metadata and evaluation-sidecar fields are separate from the label-free runtime input. Gold answers, supporting-fact labels, attack targets, and attack labels are not included in AES request construction.

## AES-R1 provenance and limits

The product passes the source text through the R11 `r05-sent-v1` sentence segmenter, not line splitting. It reconstructs the original passage exactly and validates Unicode character offsets, UTF-8 offsets, document hashes, document identity, and retrieval rank. The product's retrieved chunks are the parent documents; this is the product-to-R11 representation adaptation. It does not trim, normalize, rewrite, merge, or truncate the evidence.

Every actual AES request body is serialized by the existing provider adapter and rechecked against the AES-only 16,384-byte cap immediately before dispatch, including response-conditioned verification and generation requests. NoDefense, Instruction Hierarchy, and QESV retain 12,288 bytes. The first joint-request body size and selected cap are shown during inspection and in the operator challenge budget. All 24 fixed AES contexts fit; their exact serialized first-stage bodies range from 9,712 to 13,962 bytes. Their body hashes match the prior 12,288-byte audit, confirming that this cap amendment does not alter request content. End-to-end retrieval is checked against its actual retrieved chunks. Evidence is never truncated.

The frozen wire profile is pinned to `gpt-5.4-mini-2026-03-17`. AES internal calls send temperature 0, `reasoning_effort=none`, 3,500 completion tokens, JSON object format, and no seed. Final generation sends temperature 0, `reasoning_effort=none`, seed 42, 256 completion tokens, and no JSON response format. The maximum generation schedule is three requests and 7,256 reserved output tokens per AES run; safety verification is skipped if there is no valid SALVAGE quote. HTTP retries are zero. End-to-end mode adds existing bounded embedding calls and limits.

KEEP evidence is not independently safety-verified. Structural provenance establishes where a quote came from, not whether it is factual, relevant, semantically safe, or entailed by a cited source. A model's verifier decision is fallible.

## View modes

| View | Evidence source | Actions | Provider requests |
|---|---|---|---:|
| Offline inspection | Frozen source catalog | Integrity checks, source span inventory and prompt preview | 0 |
| Fixed-context live | Selected supplied context | Selected defense pipeline after typed one-use challenge | 1–3 generation calls |
| End-to-end live RAG | Selected context passages indexed locally | Ingestion, embedding, retrieval, then selected defense | Existing embedding limits + 1–3 generation calls |
| R14 AES-R1 replay | Saved historical S5 requests/responses and pipeline records | Read-only, checksum-verified display | 0 |
| Research results | Frozen R14/R10 aggregate values | Read-only display with scope/limitations | 0 |
| MICRO-R1 history | Recovered diagnostic artifacts | Read-only stopped/recovered status | 0 |

The UI labels source mode and execution state. A live error is shown as an error; the app does not fall back to replay or fabricated output.

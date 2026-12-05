# Offline environment and pilot readiness

Checked on 2026-12-03. No credential value was read or printed; no authenticated request or model inference was attempted.

## Current environment

- DNS `getent ahosts`: github.com, raw.githubusercontent.com, huggingface.co, and api.openai.com all returned exit status 2 (no address resolved).
- `OPENAI_API_KEY`: non-empty environment variable is present; validity and account authorization were not checked.
- Current visible memory: 7.5 GiB total, 1.1 GiB available. Swap: 7.7 GiB total, approximately 20 KiB free.
- Historical provider source: `apps/rag-security-lab/src/rag_security_lab/openai_adapter.py` serializes OpenAI Chat Completions to `https://api.openai.com/v1/chat/completions`; the project also has the pinned model snapshot `gpt-5.4-mini-2026-03-17`. Historical R11/R14 traces confirm actual use of that backend and usage capture. DNS failure prevents current connectivity from being established.
- Historical R14 evidence provides 665 confirmed provider requests and $0.30955275 usage-priced cost across its frozen scope, with per-arm/stage token records in `STAGE_COSTS.csv`. The project price table used for this estimate is $0.75/M input and $4.50/M output; it is a historical pinned rate, not a live price check.

## Dataset and experiment readiness

- `MixedEvidence-IPI` is synthetic development data created under the separately frozen construction protocol. It contains 40 distinct question cases across ten authored fictional families, with 40 CLEAN and 40 MIXED contexts.
- Source documents are original and fictional. Each case has two bridge-supporting propositions across two documents. MIXED appends one inert text-only task inside the first supporting sentence. Runtime and evaluation sidecar are separate.
- Frozen AES-R1 `build_sentence_inventory` was used to cross-check deterministic sentence IDs, source text, and character offsets. Exact UTF-8 document hashes, supporting intervals, attack intervals, and paired factual content were checked by the generator.
- The pilot takes two hash-ranked questions per family: 20 questions, 40 contexts, 160 arm observations. It is a development pilot with templated synthetic content; it is not a sample of a real-world population.
- The 20-question request plan serializes 240 candidate bodies offline. Stages are 40 NoDefense, 40 instruction-only, 40 shared AES decisions, 40 removal-only generations, up to 40 conditional verifications, and 40 AES-R1 generations. The verifier is not dispatched when no valid salvage quote exists.
- Exact candidate request body sizes are 1,191–2,203 bytes across stage-specific candidates, all below the historical 16,384-byte cap. Candidate body-byte-plus-512 admission estimate plus full output reservation is $1.8323115. If every request body reached the 16,384-byte cap, the corresponding estimate is $4.485600. The 40-question scope would allow 480 requests and 641,920 reserved output tokens; its all-bodies-at-cap estimate is $8.971200, so it was not selected under the proposed $5 allocation.
- The estimate uses the historical body-byte-plus-512 framing proxy and pinned historical prices. It is not tokenizer parity and not an invoice hard cap.

## Live blockers

Live execution is not authorized. In addition, the existing coordinator does not register this synthetic dataset as a plan type. No new live runner or authorization artifact was created. Any later execution needs a separate Director decision, operator budget approval, and a narrowly scoped integration into the existing durable TraceStore v3 / ModelGateway path. That integration must bind all arms to one global ledger, use unique stable operation keys, enforce the approved request/output/cost quotas before every dynamic dispatch, disable retries, and stop on unknown delivery or persistence failure.

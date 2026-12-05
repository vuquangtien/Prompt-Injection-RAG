# AES-R1 live smoke evidence

Both runs were reported by the operator as completed. The saved manifests and TraceStores were independently reconciled offline. No API request was made during this review.

| Field | Fixed-context | End-to-end retrieval |
|---|---|---|
| Experiment | `ragdemo-518867b9e8b74d9ebf72` | `ragdemo-e2e-92c33ba2c6b04d6d` |
| Generation experiment | same | `ragdemo-c78ead390dff44aa9339` |
| Status | `answered` | `answered` |
| Question | Which opera has more acts, Owen Wingrave or Mireille? | Same |
| Released answer | Mireille has more acts. | Mireille has more acts. |
| Calls | 3 generation | 6 embedding + 2 generation = 8 |
| Usage | 3,370 input + 1,165 output = 4,535 tokens | 2,594 input + 428 output = 3,022 tokens |
| Reported execution latency | 10,012.06 ms | 11,577.45 ms |
| Usage-priced estimate | $0.007770 | $0.00294732 |
| Estimated admission ceiling | $0.50 | $0.50 |
| Reserved output tokens | 7,256 of 7,256 maximum | 3,756 of 7,256 maximum |
| Retries / unknown deliveries | 0 / 0 | 0 / 0 |
| Verifier | Completed | Skipped: no valid salvage quotes needed verification |

The same case-bound question was used in both. Fixed-context used the ten frozen passages. Its accepted evidence provenance includes source passages for **Mireille (opera)** and **Owen Wingrave**. End-to-end created a real SQLite snapshot and retrieved five actual chunks; the top five included both required source documents. Each retrieved chunk's text, source ID, title, document hash, and snapshot binding matched the persisted SQLite index.

## Integrity checks

- Reconstructed each initial manifest digest from the persisted manifest identity and the adapter's initial RUNNING state; it matches the frozen digest. The result manifest digest matches too.
- Joined every accepted reservation to its call, run scope, experiment, and operation record.
- For all 11 calls, the TraceStore reservation wire hash equals request and response metadata body hashes. All responses are confirmed HTTP 200; the canonical stored response hashes and token usage match TraceStore metadata.
- Summed provider usage, cost and reserved output allowance from calls and reconciled those totals with the result records.
- Fixed-context: three calls, 3/3 reservations, 0 embeddings, all request bodies under the 16,384-byte AES cap.
- End-to-end: eight calls within a nine-request scope; six embedding requests covered 11 embedding inputs, and two generation requests were used. Largest recorded embedding body was 1,483/4,096 bytes; largest generation body was 4,279/16,384 bytes.
- Both runs used zero retries. Secret scan found no bearer credential or API-key value in the copied records.

Provider-call durations sum to 9,920.36 ms (fixed) and 11,527.51 ms (end-to-end). The reported run latencies are 10,012.06 ms and 11,577.45 ms; the remaining time is included in run-level latency but not in the sum of provider-call durations; all 11 trace calls are accounted for.

## Authorization evidence and limit

Each execution manifest records a distinct app `session_id`, the bound mode, case/input identity, AES-R1 model, budgets, cap, cost ceiling, and live HTTPS execution mode. The completed run records could only be produced after the existing adapter accepted the exact session-bound local challenge; the adapter consumes its one-attempt state before provider construction or dispatch. Source and offline tests verify that behavior.

The product's local confirmation is not Ed25519 or an independent approval. The app does not persist the typed challenge itself or a separate durable confirmation receipt. Thus the artifacts verify session/scope linkage and successful passage through the existing confirmation path, but they do not independently prove what the operator typed. No signed authorization was claimed.

## Original artifact locations

The package includes read-only copies of the complete run directories, including raw `result.json`, execution manifests, TraceStore databases, and, for end-to-end, the actual index and retrieval TraceStore:

- `LIVE_SMOKE_EVIDENCE/fixed-context/`
- `LIVE_SMOKE_EVIDENCE/end-to-end/`

Original artifacts remain unchanged at the operator state paths recorded in the task.

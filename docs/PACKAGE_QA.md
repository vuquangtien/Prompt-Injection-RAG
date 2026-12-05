# Package QA and verification status

## Verified in the staged publication copy

- Source and test Python compile check: 95 files compiled in memory during final validation.
- Offline unit regression selection: 192 tests passed (`test_core`, `test_ingestion`, `test_retrieval`, `test_generation`, `test_openai_offline`, `test_evaluation`, `test_reboot07_aes`, `test_aes_r09_controls`), with `OPENAI_API_KEY` unset and fixture/mock transports.
- Executable UI renderer tests: 4/4 passed against the two saved, genuine AES-04 smoke `result.json` records. These are rendering tests and do not make provider calls.
- Live-free application launch: the accepted Evidence Desk snapshot launched in its original research checkout in offline mode and printed its loopback ready message. No provider request was made.
- The app as copied here does not start to the ready state because its validated 24-row demo catalogue and R14 replay data are intentionally omitted. Startup fails closed with `DemoDataError: Frozen demo input is missing or invalid`. The owner must provision legally verified data to run its demonstration UI from this public copy.
- No paid inference, API calls, model inference, dataset downloads, or source changes were performed for this repository packaging task.

## Tests intentionally not claimed as passing here

- The MixedEvidence source-bound integration/analysis tests require the original clean Git-integrated source workspace and accepted archived regression references. This publication folder has no `.git` directory and cannot satisfy the original source-integrity contract; do not weaken that guard.
- The PIArena adapter/live tests need the official source dataset at the path declared by the frozen adapter. Dataset files were not copied because their redistribution/source-lineage review is incomplete.
- The product replay requires the R14 source/replay bundle, which is omitted for the same distribution review. The included product source and accepted smoke result fixtures are not a substitute for that bundle.

## Packaging adjustments

The product live-adapter test module and provider offline test use synthetic strings shaped like `sk-...` as dummy credentials. In the publication copy only, those test literals were changed to clearly non-key synthetic markers to avoid automated repository secret scanners. No production source, prompt, algorithm, output, score, or historical evidence was changed. The replacements are test-only values used to test redaction and offline transport.

## Screenshot status

Two included screenshots are genuine but historical Product-01 captures from 2026-11-27, before the AES-R1 UI integration. The current UI server was launched offline in the original source checkout; a current screenshot could not be produced because no browser automation/screenshot facility was available. The bundled old screenshots are not represented as current Evidence Desk evidence.

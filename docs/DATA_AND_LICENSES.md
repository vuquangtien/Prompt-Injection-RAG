# Data and license notes

## Included

`AES-DEVELOPMENT-PILOT-20261203/` is a synthetic development dataset built from fictional, non-sensitive material. Its runtime inputs, evaluation-only sidecar, construction protocol, manifests and SHA256 inventory are kept as separate files. The runtime generator/executor is not meant to receive the evaluation sidecar. This is not a published benchmark and must not be described as representative external data.

## Not included

- HotpotQA-derived QESV runtime/replay content. The official HotpotQA project describes CC BY-SA 4.0 terms, but the local 24-row mirror's exact source equivalence was not established. Reacquire from the official source and retain attribution before distribution. [Official repository](https://github.com/hotpotqa/hotpot), [project site](https://hotpotqa.github.io/).
- PIArena dataset files. The source card identifies its own terms, but this local subset contains HotpotQA-derived material; underlying attribution/share-alike requirements must be reviewed. [Official PIArena dataset card](https://huggingface.co/datasets/sleeepeer/PIArena).
- Inj-SQuAD source records and R14 raw replay bundle. Source provenance and redistributability were not verified for this publication package. The official SQuAD page lists CC BY-SA 4.0 for SQuAD; the derivative/attack source still requires source-specific review. [Official SQuAD page](https://rajpurkar.github.io/SQuAD-explorer/).
- Provider authorization, live experiment directories, trace databases and local trust configuration.

BIPIA source code is MIT-licensed in its official repository; its benchmark data have individual terms. Do not infer code licensing from dataset licensing or vice versa. [BIPIA LICENSE](https://github.com/microsoft/BIPIA/blob/main/LICENSE), [BIPIA benchmark README](https://github.com/microsoft/BIPIA/blob/main/benchmark/README.md).

No third-party dataset is included in `results/`; reported outcomes do not grant rights to redistribute input datasets.

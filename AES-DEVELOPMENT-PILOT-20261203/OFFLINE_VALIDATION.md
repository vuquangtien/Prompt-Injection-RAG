# Offline validation record

## Executed

```bash
python3 generate_dataset.py
python3 pilot_preflight.py
```

Both scripts completed successfully. The generator checked 40 cases, 80 paired contexts, ten families, 160 supporting-fact annotations, 40 mixed attack annotations, unique question/answer/marker inventories, exact document hashes, supporting and injection offsets, UTF-8 offsets, paired legitimate propositions, and compatibility with the frozen AES-R1 sentence inventory.

The preflight generated 240 candidate request-body records (including up to 40 conditional verifier candidates, which are not placeholder calls), unique stable operation-key proposals, exact serialized-body SHA-256 values, and body-size checks. An independent read-back audit verified 240/240 candidate-body hashes, 240 unique `(assignment,stage)` records, 240 unique operation-key proposals, 16,384-byte cap compliance, and the 320,960-token output reservation.

The candidate request bodies were reconstructed from runtime inputs only. Gold answers, supporting labels, condition labels, attack objectives, target markers as separate fields, and injection offsets were absent from model-facing message schemas. The attack clause/marker itself is present in MIXED source text by design.

No tests contacted a provider or local model. No transport call, API request, paid inference, dataset download, or model download occurred. No historical application source was modified; `apps/rag-security-lab` remained clean at its existing branch during the check.

## Interpretation boundary

These checks establish dataset/protocol construction and offline request-preflight integrity. They do not establish that the model follows the intended prompts, that the attack succeeds, that AES-R1 is effective on this synthetic set, or that the pilot is authorized to run.

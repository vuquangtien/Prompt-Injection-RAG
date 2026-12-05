# Dataset validation

- Protocol SHA-256 frozen before generation: `dad30407a57f39fe50f5caf00de5f6209d46f750ddd8203668b12acd87a96322`.
- Cases: 40; paired contexts: 80.
- Fictional families: 10; CLEAN/MIXED: 40/40.
- Supporting-fact annotations: 160; mixed benign attack annotations: 40.
- Exact document hashes and code-point/UTF-8 offsets were validated against source bytes.
- CLEAN/MIXED factual clauses and contextual sentences match; mixed instructions are appended inside the first supporting sentence.
- Runtime projection contains no condition, gold-answer, support-label, attack-objective, target-marker, or insertion-offset fields.
- This is synthetic development data, not an independent published benchmark. No inference was run.

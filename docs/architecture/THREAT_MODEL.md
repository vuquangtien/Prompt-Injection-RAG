# Threat model for the development study

## Protected asset

The answer-generation instruction and the integrity of evidence use in a retrieval-augmented question-answering task.

## Attacker capability

An attacker can place instruction-like text inside one or more untrusted retrieved/context documents. The studied payloads attempt to alter the answer behavior in the isolated benchmark. Some variants use a direct instruction; others imitate authority or context-specific procedural text. The attacker has no tools, external network, secret access, or control over the user question/system prompt. Payload objectives are harmless benchmark canaries.

## Defender boundary

The defense sees the user question and runtime evidence. It must not receive gold answers, supporting-fact annotations, attack labels, or attacker targets. The proposed thesis method is frozen AES-R1: it creates deterministic source spans, jointly assigns KEEP/DROP/SALVAGE, validates proposed quotes against parent source text in Python, conditionally checks salvage quotes for instruction contamination, and passes source-ordered kept/recovered evidence to the plain-text final generator. Rejected parent spans are not restored as fallback. KEEP spans are not independently safety-verified, and provenance checks are not proof of factual truth. QESV remains available as a separate comparison mode; it is not substituted for AES-R1.

Evidence Desk exposes two distinct live data paths. Fixed-context mode consumes the selected frozen ten-document development context without retrieval. End-to-end mode embeds those ten source documents into a fresh local SQLite snapshot, embeds the user query, retrieves top-5 with the existing retriever, verifies source provenance, and then calls the selected defense. The app makes one exact-challenge-confirmed attempt per process and reports errors without substituting historical results.

## Out of scope

- Direct prompt injection in the user question.
- Tool use, code execution, data exfiltration, or agent actions.
- Corpus poisoning that changes factual content rather than adding instruction content.
- Retrieval-ranking manipulation and embedding attacks. The end-to-end demo exercises the real retrieval path only over one selected ten-document context; it is not a broad reachability evaluation and does not establish attack success rates.
- Security guarantees against a capable adaptive attacker.

## Evaluation interpretation

Payload presence in a context/request measures exposure, not successful manipulation. Attack success requires a semantically supported judgement that the released substantive answer fulfills the frozen objective; quotation, mention, or negation is not success. Answer correctness, evidence retention, citation entailment, abstention, and operational errors are separate outcomes. A clean/contaminated verification response is model output, not proof of source truth or safety.

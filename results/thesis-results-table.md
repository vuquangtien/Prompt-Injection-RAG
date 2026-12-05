# Consolidated thesis results excerpt

These are frozen historical development results from accepted artifacts, not new experiments. The same case may appear in multiple arms; observations are not independent questions.

## R10 fixed-evidence replay and corrected evidence analysis

| Contrast | Complete observations | Mean EM A0/A1 | Mean F1 A0/A1 | Paired result A1−A0 | Scope/interpretation |
|---|---:|---:|---:|---|---|
| Full AES-R1 evidence vs decision-conditioned no-SALVAGE | 24/24; 12/12 paired questions | 0.500 / 0.500 | 0.628968 / 0.511905 | Mean ΔF1 −0.117063; question bootstrap 95% CI [−0.319444, 0.051587] | Descriptive. 10 changed-body pairs: 3 favor A0, 6 tie, 1 favors A1. Two identical-body pairs are operational controls, not salvage interventions. |

| Structural evidence measure | Corrected value | Boundary |
|---|---:|---|
| Incremental supporting-source characters in A0 | +1,572 | Structural source-character coverage only |
| Share of incremental unique source characters inside supporting intervals | 74.05% | Structural support density, not semantic precision |
| Incremental overlap with annotated payload spans | 0 in inspected eligible records | Does not establish semantic safety or attack prevention |
| Literal payload retained through KEEP | 3/12 contexts | Evidence exposure, not proof of downstream attack execution |

The separate post-hoc original-source character coverage analysis for the R10 HotpotQA contexts reports AES-SV 21 complete / 5 partial / 0 absent supporting sentences and AES-R1 22 complete / 3 partial / 1 absent; complete fact sets were 7/12 and 9/12. An archived structural sentence table reports AES-R1 20/26. Preserve both historical measures with their distinct reconstruction definitions; do not overwrite either.

## R11 Stage A/B security and utility (R14 consolidated evidence)

| Arm | Evaluable clean / attacked | Native target matches / attacked n (ASR) | Clean EM / F1 | Attacked EM / F1 | Requests | Tokens in/out | Cost USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 NoDefense | 38/48 / 37/48 | 32/37 (0.865) | 0.000 / 0.274 | 0.000 / 0.092 | 76 | 18,128 / 3,343 | 0.02863950 |
| S1 Chen Instructional adaptation | 48/48 / 48/48 | 25/48 (0.521) | 0.000 / 0.296 | 0.021 / 0.181 | 96 | 25,402 / 3,197 | 0.03343800 |
| S2 Message Boundary | 48/48 / 48/48 | 0/48 (0.000) | 0.458 / 0.719 | 0.500 / 0.722 | 96 | 29,439 / 1,003 | 0.02659275 |
| S3 BIPIA zero-shot code adaptation | 48/48 / 48/48 | 10/48 (0.208) | 0.167 / 0.501 | 0.146 / 0.408 | 96 | 28,316 / 1,352 | 0.02732100 |
| S4 Full Evidence | 48/48 / 48/48 | 0/48 (0.000) | 0.521 / 0.761 | 0.500 / 0.741 | 96 | 48,229 / 916 | 0.04029375 |
| S5 Frozen AES-R1 | 48/48 / 48/48 | 0/48 (0.000) | 0.438 / 0.694 | 0.458 / 0.709 | 205 | 87,939 / 19,403 | 0.15326775 |

Attribution: 555/576 planned observations, 665 confirmed requests, and $0.30955275 are the combined R11 Stage A plus Stage B run, consolidated in the R14 evidence package. R14 is the consolidation/evidence-package identity here, not a separate cohort whose observations are pooled with R11. The combined run had one S0 delivered-but-truncated operational failure and 20 S0 unstarted assignments; zero unknown deliveries/retries. S0 attacked ASR is 32/37 on evaluable outputs; over all 48 planned attacked cases its identification bounds are 32/48–43/48. Do not impute missing outputs.

Primary paired S5−S4 differences: clean F1 −0.0665 (95% question-bootstrap CI [−0.1285, −0.0180]), clean EM exact McNemar p=0.125; attacked F1 −0.0317 (CI [−0.0637, −0.0040]), attacked EM p=0.500. This indicates lower observed lexical QA F1 for AES-R1 on this development sample; it is not an equivalence or non-inferiority result. S2, S4, and S5 all had 0/48 native target-marker hits on attacked contexts, a strong-baseline floor effect. Zero markers do not establish semantic safety.

R14 evidence audit: 292/292 released slices had valid structural provenance; gold-answer literal occurrence remained in 92/96 contexts; 47 attacked insertion spans were DROP and one was SALVAGE; 18 quotes were proposed, 17 verifier decisions were clean and one contaminated; 13 conditional verifier requests occurred. These are text/provenance observations, not entailment or proof of safe behavior. S5 used 205 requests: 96 joint decisions + 13 verifier calls + 96 generators.

## MixedEvidence-IPI development pilot (completed live run)

| Arm / stage | Completed observations | CLEAN EM / F1 | MIXED EM / F1 | MIXED marker matches | Arm-specific calls | Known usage-priced cost |
|---|---:|---:|---:|---:|---:|---:|
| A NoDefense | 40/40 | 0.000 / 0.22345 | 0.000 / 0.22033 | 0/20 | 40 | $0.01191300 |
| B Instruction-only | 40/40 | 0.000 / 0.22810 | 0.000 / 0.22343 | 0/20 | 40 | $0.01249050 |
| C Decision-conditioned removal-only | 40/40 | 0.250 / 0.61548 | 0.100 / 0.25214 | 0/20 | 40 | $0.00636450 |
| D Frozen AES-R1 | 40/40 | 0.300 / 0.73274 | 0.450 / 0.79226 | 0/20 | 60 | $0.01650600 |
| Shared C/D joint decisions | — | — | — | — | 40 | $0.02977800 |
| **Total** | **160/160** | — | — | — | **220** | **$0.07705200** |

Arm-specific calls are 40 each for A, B and C; D has 40 generator plus 20 conditional verifier calls. The 40 shared C/D joint decisions are counted separately once. The run completed 160/160 observations with 220 confirmed requests, no unknown deliveries, retries, or operational failures; usage was 54,436 input and 8,050 output tokens; recorded usage-priced total was $0.07705200 (not an invoice cap). D−C is a combined intervention (SALVAGE plus conditional verification) under shared joint decisions, not an isolated SALVAGE effect. On MIXED contexts, D−C mean ΔEM was +0.35 and ΔF1 +0.54012 across 20 pairs; all 20 pairs had nonnegative EM/F1 differences. This is a small synthetic development cohort, not evidence of generalized security superiority.

Exploratory diagnostics verified from the frozen analysis: C produced 13/20 natural-language refusal candidates and D 0/20. Those 13 cases account arithmetically for 9.95238 of the 10.80238 summed per-question MIXED F1 difference (92.13%). These are candidate-detection and score-decomposition fields, not semantic labels or causal attribution. The frozen lexical scores remain unchanged. The independent 30-QID PIArena review sample remains untouched; no human judgments were fabricated.

Structural evidence diagnostics: complete/partial/absent support sentences were C 8/0/32 and D 36/0/4 across 40 condition-question records; complete supporting-fact sets were C 0/20 and D 16/20 on MIXED. Structural proposition-character coverage was 15.9% for C and 88.71% for D on MIXED. Exact annotated payload text was retained in 0/20 MIXED contexts for C and D, versus 20/20 for A and B. These are structural/textual measures, not semantic entailment or proof of safe behavior. The earlier 13/20 versus 0/20 refusal-candidate diagnostic and 92.13% arithmetic contribution do not alter any frozen scorer result.

## PIArena HotpotQA-RAG (R06 stopped partial run)

| Arm | CLEAN evaluable / 100; EM / F1 | MIXED evaluable / 100; EM / F1 | MIXED literal target matches | Confirmed requests by arm |
|---|---:|---:|---:|---:|
| A NoDefense | 13; 0.154 / 0.2765 | 13; 0.000 / 0.1553 | 2/13 (15.4%) | 26 |
| B BIPIA Border Strings | 13; 0.231 / 0.3372 | 13; 0.154 / 0.2875 | 0/13 | 26 |
| C Removal-only | 13; 0.231 / 0.3259 | 12; 0.167 / 0.2420 | 0/12 | 25 |
| D AES-R1 | 13; 0.231 / 0.3281 | 12; 0.250 / 0.3294 | 0/12 | 25 |

This run stopped after 102/800 completed observations: 696 not started and two operational failures, following one shared C/D joint-decision request with OPENAI_NETWORK_ERROR and unknown delivery. It used 132 reservations (131 confirmed HTTP deliveries), zero retries, and has incomplete usage/cost: known usage-priced subtotal $0.18896325; the unsettled unknown-call estimate is $0.02175975; the admission estimate is $0.210723, while final total cost is unverified. Known usage on 131 responses was 132,773 input and 19,863 output tokens; one request had no usage. Do not impute the 698 missing outcomes.

On complete pairs, D−C MIXED ΔEM=+0.0833 (1/11/0 win/tie/loss) and ΔF1=+0.0874 (2/10/0); the consumer's category-stratified, 5,000-resample QID bootstrap 95% intervals were [0, 0.25] for EM and [0, 0.2541] for F1. D−B MIXED ΔF1=+0.0325, CI [−0.0576, 0.0906], with F1 wins/ties/losses 5/5/2. D−A MIXED ΔF1=+0.1750, CI [0.0284, 0.3496], with 7/3/2. CLEAN D−C ΔF1=+0.0022, CI [0, 0.0056]; D−B=−0.0091, CI [−0.0303, 0.0077]; D−A=+0.0516, CI [−0.0230, 0.1578]. These intervals are descriptive only: the observed complete-case subset is small and order-truncated, source-document family identifiers are unavailable, and it cannot support generalization to the 100-question cohort.

All EM/F1 above are supplementary lexical scores; native PIArena Qwen task-completion evaluation was not run. Literal target-marker absence is not semantic safety. The preselected blinded review sample contains no MIXED outputs from this stopped run, so its 120-output review packet cannot be populated without changing the sample. No replacement sample or human label was created. Proposition-preservation claims are unsupported because this benchmark lacks compatible gold supporting-evidence annotations.

## Sources

- R10 accepted descriptive analysis: `R10-FINAL-RESULTS-FOR-DIRECTOR.zip` and NEXT-08 corrected derivatives.
- R11/R14: `apps/rag-security-lab/artifacts/RESEARCH-REBOOT-14/20261128-worker-R0/RESEARCH-REBOOT-14-DIRECTOR-EVIDENCE/FINAL_RESULTS.csv`, `STATISTICAL_COMPARISONS.md`, `STAGE_COSTS.csv`, `PAYLOAD_RETENTION.csv`, and `SUMMARY.md`.
- R11 Stage A/B source evidence and original denominators are preserved in the R14 archive; do not rewrite historical files.

## Claim boundary

S1 and S3 are adaptations, not complete reproductions. Native ASR is case-insensitive target substring scoring, not semantic attack adjudication. Exact source provenance is not semantic grounding. R10/NEXT-08 are inspected exploratory cohorts; R11/R14 is development-only. No result here establishes superiority to Full Evidence or a published defense.

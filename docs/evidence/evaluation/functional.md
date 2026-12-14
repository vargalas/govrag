# Functional evaluation

Date: 2026-12-14 (UTC). The 15 questions of `data/evaluation/questions.json`, each sent once to the running API, one at a time, in the order of the file. Every question has a fresh session id; the two questions of the set's one session share theirs. Each reply is judged by the four checks of `govrag.evaluation.checks` against what the set expects (`data/evaluation/rubric.md`).

- Chat model that replied: `govrag/gemma-4-26b-a4b-it:q4_k_m` (50 calls).
- Embedding model that replied: `govrag/bge-m3:q8_0` (18).
- Cost of the 15 runs, from their records: not reported by the run records (50 model calls, 68 without a cost).

**Passed by the functions alone: 15 of 15. Passed with the readings so far: 15 of 15; 0 questions wait for a reading (0 facts to read). Errors: 0.**

| Question | Type | Route taken | Outcome | Seconds | Answer | Sources | Route check | Tool | Passed |
|---|---|---|---|---|---|---|---|---|---|
| E01 | one_fact | simple | answered | 18.9 | pass | pass | pass | - | pass |
| E02 | one_fact | simple | answered | 8.7 | pass | pass | pass | - | pass |
| E03 | one_fact | simple | answered | 10.2 | pass | pass | pass | - | pass |
| E04 | one_fact | simple | answered | 18.1 | pass | pass | pass | - | pass |
| E05 | one_fact | simple | answered | 15.0 | pass | pass | pass | - | pass |
| E06 | several_parts | planned | answered | 24.6 | pass | pass | pass | - | pass |
| E07 | several_parts | planned | answered | 25.2 | pass | pass | pass | - | pass |
| E08 | several_parts | planned | partly_answered | 18.4 | pass | pass | pass | - | pass |
| E09 | not_answerable | simple | not_enough_evidence | 2.0 | pass | - | pass | - | pass |
| E10 | not_answerable | simple | not_enough_evidence | 6.0 | pass | - | pass | - | pass |
| E11 | department_lookup | planned | answered | 15.1 | pass | pass | pass | pass | pass |
| E12 | department_lookup | planned | answered | 8.7 | pass | pass | pass | pass | pass |
| E13 | document_check | planned | answered | 38.6 | pass | pass | pass | pass | pass |
| E14 | document_check | planned | answered | 47.1 | pass | pass | pass | pass | pass |
| E15 | invalid_input | invalid | invalid_request | 0.0 | pass | - | pass | - | pass |

## Facts to read

None: every fact is settled.

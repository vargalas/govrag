# Load run

Date: 2026-12-13 (UTC). The 50 queries of `data/evaluation/load-queries.json`, sent through 4 workers at once, after 5 warm-up queries that are not counted. Every query has a fresh session id, so no run sees the conversation of another.

| Queries | Completed | Errors | Mean (s) | p50 (s) | p95 (s) | Max (s) | Queries per minute |
|---|---|---|---|---|---|---|---|
| 50 | 50 | 0 | 52.5 | 42.0 | 109.6 | 116.1 | 4.5 |

- Percentiles are the nearest rank over the 50 completed queries. Queries per minute are the completed queries over the time the run was running, from the first request to the last reply (672.2 s).
- Errors by kind: none.
- Model calls that failed inside a run, by error type: none.
- Degraded runs: 0.
- Chat model that replied: `unlisted` (190 calls).
- Embedding model that replied: `govrag/bge-m3:q8_0` (68).
- Cost, from the run records: not reported by the run records for the 50 queries (172 model calls, 234 without a cost), and not reported by the run records for the warm-up queries.

## Time per workflow step

The seconds each node of the workflow took, added over the completed queries, from the `steps` of their run records. The retrieval's inner steps are inside `rag`. Largest share first.

| Step | Seconds | Share |
|---|---|---|
| synthesise | 895.2 | 34.2 % |
| verify | 674.2 | 25.7 % |
| plan | 604.7 | 23.1 % |
| analyse_intent | 436.4 | 16.7 % |
| rag | 9.2 | 0.3 % |
| execute_task | 0.0 | 0.0 % |
| validate | 0.0 | 0.0 % |

The bottleneck is `synthesise`: 895.2 s, 34.2 % of the time inside the nodes. The nodes took 2619.8 s of the 2623.1 s the client measured for these queries.

## Median by type of query

| Type | Queries | Median (s) |
|---|---|---|
| simple | 25 | 33.1 |
| check | 10 | 87.5 |
| lookup | 5 | 71.0 |
| several_parts | 5 | 96.5 |
| not_answerable | 5 | 8.1 |

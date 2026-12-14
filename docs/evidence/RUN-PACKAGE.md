# Package run: how the results were made

`docs/evidence/evaluation/` and `docs/evidence/load/` hold the functional evaluation and the load run, measured on the package itself: its API, its index and its two models, which Docker Desktop's Model Runner serves on the test machine's GPU.

| Item | Value |
| --- | --- |
| Date | 2026-12-13 (UTC) for the load run, 2026-12-14 (UTC) for the functional run |
| Image | The load run: built from commit `bb99190`, tree clean, by `scripts/package.sh up`. The functional run: built from commit `dae7e68`, tree clean, by `./start.sh`. |
| Docker | Docker Desktop 4.102.0 (engine 29.10.1). Model Runner v1.2.10, with llama.cpp on Metal. |
| Chat model | `govrag/gemma-4-26b-a4b-it:q4_k_m`, packaged from the pinned file `gemma-4-26B-A4B-it-Q4_K_M.gguf` (Q4_K_M, 16,796,017,248 bytes). Context 32,768, which Model Runner's llama.cpp shares among 4 slots. |
| Embedding model | `govrag/bge-m3:q8_0`, packaged from `bge-m3-q8_0.gguf` (Q8_0, 634,553,760 bytes). Context 8,192, vectors of 1024 numbers. |
| Both files | The same names, sizes and SHA-256 values as in `deploy/models.json`. |
| Thinking | Off. Every chat request carries `reasoning_effort` `none`. |
| Sampling the app sends | Temperature 0 and seed 42, both set by the client (`src/govrag/llm/chat.py`; `compose.yaml` sets neither), and an output cap per call: 100 tokens for the intent, 300 for the plan, 100 for the grade, 500 for the answer. No top_p or top_k is sent. |
| Machine | Apple M1 Max (10 cores), 64 GB memory, macOS 27.2.1 |
| Corpus | 16 pages; `data/corpus/manifest.json` corpus hash `9f66b785b11ff56ebf9f9c35ef780261179a30ffe0c2a1212526542ed7b206cb` |

## The package and the index

- The package ran as `scripts/package.sh up` starts it on the Model Runner route: the API calls both models through the model gateway. `GOVRAG_CHAT_MAX_RETRIES` is 0, so each model call is sent once; the chat time limit is 300 s; the retrieval takes the 8 nearest chunks, at most 5 passages and the similarity floor 0.58 (set on the hosted index, not measured again); LangSmith tracing is off. No OpenRouter key is set.
- The index is the package's own: `ingest` found the 16 pages unchanged, and its 153 chunks and vectors had been made by Model Runner earlier that day.
- The chat model: the context was raised from 8,192 to 32,768 because llama.cpp shares it among 4 slots. At 8,192, four prompts of about 3,000 tokens at once failed with "Context size has been exceeded"; at 32,768, four of about 7,800 tokens were served together in 92 s.
- Model Runner names the chat model in its replies by a file path under the home folder. GovRAG does not store file paths, so the run records name it `unlisted`.
- `scripts/evaluate.py` accepts only 127.0.0.1, and the package publishes only its sign-in proxy. A forwarder container (the pinned Caddy image) published the API on 127.0.0.1:8010 for the two runs. It was removed afterwards; nothing else of the package changed.
- What was exercised: the `models` step's download from Hugging Face ran for real only for the embedding file (its digest matched). The chat file's download was not run for these runs; its Hugging Face size and SHA-256 match `deploy/models.json`.

## The two runs

- Functional, 2026-12-14: `scripts/package.sh evaluate functional`, once, which starts the forwarder and runs `scripts/evaluate.py functional --api http://127.0.0.1:8010`. 15 of 15 passed. The facts that functions cannot settle were read by an AI reader, which marked 19 facts of these answers, all met. Five more readings carry over from the run of 2026-12-13, because the answers they concern did not change (E09 C2, E10 C2, E13 K1, K2 and N1). `docs/evidence/evaluation/marks.json` holds those 24 entries. The run of 2026-12-13 passed 12 of 15, before the prompt changes of 2026-12-14.
- Load: `scripts/evaluate.py load --api http://127.0.0.1:8010 --concurrency 4`, once: 5 warm-up queries that are not counted, then the 50 queries.
- The test machine was shared with other work. Its load averages over 1, 5 and 15 minutes were 19.3, 19.8 and 22.9 at the start of the session; the 1-minute average was 15.9 when the functional run of 2026-12-13 began and 30.9 when the load run began. The figures include that contention. The functional run of 2026-12-14 recorded no load average; its questions E13 and E14 took about twice as long as on 2026-12-13.

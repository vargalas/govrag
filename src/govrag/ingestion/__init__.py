"""Ingestion: from the verified snapshot to the rows and vectors of an index (D4-06 to D4-12).

- ``chunking``: the D1 rule that cuts a page's lines into chunks (D4-06, D4-25).
- ``identity``: the identity of an index and the pipeline version (D4-11, D4-28).
- ``plan``: the plan of an ingest, computed without a database or a model: tagged chunks with
  content-addressed ids, one copy of each text, the embedding texts and a fingerprint per page
  (D4-06 to D4-08, D4-26, D4-27).
- ``payload``: everything a run writes, as plain data: the pages added, changed, unchanged and
  retired, and the embedding texts the index does not hold yet (D4-08, D4-10, D4-26).
- ``origins``: what the embedding replies of a run reported, read from the embeddings client's
  record (D4-21, D4-29).
- ``writer``: the guarded writer of a run: the guard reads the whole payload first, then the run
  row, one transaction per page and the retired sources; nothing is removed (D4-09, D4-10,
  D4-13, D4-26).
- ``job``: one ingest run, from the verified snapshot to the index of its identity, under the
  schema's ingest lock (plan 04-06).

``govrag ingest`` never fetches: it reads the snapshot that ``govrag corpus fetch`` wrote and
``govrag corpus verify`` checks. Only ``govrag.corpus.fetch`` fetches pages.
"""

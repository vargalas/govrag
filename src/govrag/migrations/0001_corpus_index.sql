-- GovRAG migration 0001: the corpus index (D4-09). Plain SQL, applied once by `govrag db migrate`.
-- Table names carry no schema: they are created in the schema the connection selects.
-- No approximate index: search is exact (D-04, D4-12).

CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

CREATE TABLE vector_indexes (
    id                        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    embed_model               text        NOT NULL,
    embed_backend             text        NOT NULL,
    served_by                 text        NOT NULL,
    embed_dim                 integer     NOT NULL CHECK (embed_dim = 1024),
    pipeline_version          integer     NOT NULL,
    chunk_max_words           integer     NOT NULL,
    chunk_heading_break_words integer     NOT NULL,
    chunk_min_words           integer     NOT NULL,
    created_at                timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT vector_indexes_identity UNIQUE (embed_model, embed_backend, served_by, embed_dim,
        pipeline_version, chunk_max_words, chunk_heading_break_words, chunk_min_words)
);

CREATE TABLE ingest_runs (
    id                 bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    index_id           bigint      NOT NULL REFERENCES vector_indexes (id),
    status             text        NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
    started_at         timestamptz NOT NULL,
    finished_at        timestamptz,
    corpus_hash        text        NOT NULL,
    reported_model     text,
    embedding_calls    integer     NOT NULL DEFAULT 0,
    pages_added        integer     NOT NULL DEFAULT 0,
    pages_changed      integer     NOT NULL DEFAULT 0,
    pages_retired      integer     NOT NULL DEFAULT 0,
    pages_unchanged    integer     NOT NULL DEFAULT 0,
    chunks_added       integer     NOT NULL DEFAULT 0,
    vectors_added      integer     NOT NULL DEFAULT 0,
    duplicates_skipped integer     NOT NULL DEFAULT 0,
    report             jsonb       NOT NULL
);

CREATE TABLE page_versions (
    id                bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    index_id          bigint      NOT NULL REFERENCES vector_indexes (id),
    source_id         text        NOT NULL,
    fingerprint       text        NOT NULL,
    file_sha256       text        NOT NULL,
    title             text        NOT NULL,
    address           text        NOT NULL,
    publishing_office text        NOT NULL,
    licence           text        NOT NULL,
    topics            text[]      NOT NULL,
    date_fetched      text        NOT NULL,
    status            text        NOT NULL CHECK (status IN ('current', 'superseded', 'retired')),
    created_run_id    bigint      NOT NULL REFERENCES ingest_runs (id),
    closed_run_id     bigint      REFERENCES ingest_runs (id),
    created_at        timestamptz NOT NULL DEFAULT now(),
    closed_at         timestamptz
);

CREATE UNIQUE INDEX page_versions_one_current
    ON page_versions (index_id, source_id) WHERE status = 'current';

CREATE TABLE vectors (
    index_id       bigint       NOT NULL REFERENCES vector_indexes (id),
    embed_sha256   text         NOT NULL,
    embedding      vector(1024) NOT NULL,
    created_run_id bigint       NOT NULL REFERENCES ingest_runs (id),
    PRIMARY KEY (index_id, embed_sha256)
);

CREATE TABLE chunks (
    page_version_id bigint  NOT NULL REFERENCES page_versions (id),
    position        integer NOT NULL,
    index_id        bigint  NOT NULL,
    chunk_id        text    NOT NULL,
    embed_sha256    text    NOT NULL,
    text            text    NOT NULL,
    words           integer NOT NULL,
    part_title      text    NOT NULL,
    address         text    NOT NULL,
    heading_path    text[]  NOT NULL,
    PRIMARY KEY (page_version_id, position),
    CONSTRAINT chunks_one_id_per_version UNIQUE (page_version_id, chunk_id),
    CONSTRAINT chunks_have_a_vector FOREIGN KEY (index_id, embed_sha256)
        REFERENCES vectors (index_id, embed_sha256)
);

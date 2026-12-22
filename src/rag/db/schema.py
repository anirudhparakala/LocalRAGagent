"""SQLite DDL for all 9 tables.

Schema per PHASE1_CKB_BUILD_SPEC.md §3.2 and PHASE2_RAG_BUILD_SPEC.md Step 9.
"""

import sqlite3


DDL_CKB = """
CREATE TABLE IF NOT EXISTS ckb (
    ckb_id TEXT PRIMARY KEY,
    name TEXT,
    created_at TEXT,
    updated_at TEXT,
    build_status TEXT,
    config_version TEXT
);
"""

DDL_INGEST_RUN = """
CREATE TABLE IF NOT EXISTS ingest_run (
    ingest_run_id TEXT PRIMARY KEY,
    ckb_id TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    status TEXT,
    stats_json TEXT,
    FOREIGN KEY (ckb_id) REFERENCES ckb(ckb_id)
);
"""

DDL_SOURCE = """
CREATE TABLE IF NOT EXISTS source (
    source_id TEXT PRIMARY KEY,
    ingest_run_id TEXT NOT NULL,
    ckb_id TEXT NOT NULL,
    url_original TEXT,
    url_final TEXT,
    canonical_url TEXT,
    domain TEXT,
    content_type TEXT,
    fetch_method TEXT,
    status TEXT,
    attempt_count INTEGER,
    retry_count INTEGER,
    error_reason TEXT,
    fetched_at TEXT,
    etag TEXT,
    last_modified TEXT,
    content_hash TEXT,
    duplicate_of_source_id TEXT,
    FOREIGN KEY (ingest_run_id) REFERENCES ingest_run(ingest_run_id),
    FOREIGN KEY (ckb_id) REFERENCES ckb(ckb_id)
);
"""

DDL_DOC = """
CREATE TABLE IF NOT EXISTS doc (
    doc_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    ckb_id TEXT NOT NULL,
    version INTEGER,
    active BOOLEAN,
    title TEXT,
    author TEXT,
    published_at TEXT,
    date_confidence TEXT,
    language TEXT,
    doc_type TEXT,
    parser_used TEXT,
    ocr_used BOOLEAN,
    ocr_engine TEXT,
    ocr_pages_processed INTEGER,
    quality_tier TEXT,
    quality_score REAL,
    quality_signals_json TEXT,
    outline_json TEXT,
    FOREIGN KEY (source_id) REFERENCES source(source_id),
    FOREIGN KEY (ckb_id) REFERENCES ckb(ckb_id)
);
"""

DDL_CHUNK = """
CREATE TABLE IF NOT EXISTS chunk (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    ckb_id TEXT NOT NULL,
    chunk_index INTEGER,
    active BOOLEAN,
    heading_path_json TEXT,
    chunk_type TEXT,
    page INTEGER,
    element_index_start INTEGER,
    element_index_end INTEGER,
    start_offset INTEGER,
    end_offset INTEGER,
    text_raw TEXT,
    text_norm TEXT,
    text_raw_path TEXT,
    text_norm_path TEXT,
    token_estimate INTEGER,
    duplicate_of_chunk_id TEXT,
    boilerplate_flag BOOLEAN,
    metadata_json TEXT,
    FOREIGN KEY (doc_id) REFERENCES doc(doc_id),
    FOREIGN KEY (ckb_id) REFERENCES ckb(ckb_id)
);
"""

DDL_EDGE = """
CREATE TABLE IF NOT EXISTS edge (
    edge_id TEXT PRIMARY KEY,
    ckb_id TEXT NOT NULL,
    from_chunk_id TEXT NOT NULL,
    to_chunk_id TEXT,
    to_external_ref TEXT,
    edge_type TEXT NOT NULL,
    suggested BOOLEAN,
    active BOOLEAN,
    confidence REAL,
    provenance TEXT,
    evidence_json TEXT,
    created_at TEXT,
    FOREIGN KEY (ckb_id) REFERENCES ckb(ckb_id),
    FOREIGN KEY (from_chunk_id) REFERENCES chunk(chunk_id),
    FOREIGN KEY (to_chunk_id) REFERENCES chunk(chunk_id),
    UNIQUE (from_chunk_id, to_chunk_id, edge_type)
);
"""

DDL_METRICS_SOURCE = """
CREATE TABLE IF NOT EXISTS metrics_source (
    source_id TEXT NOT NULL,
    ingest_run_id TEXT NOT NULL,
    fetch_time_ms INTEGER,
    parse_time_ms INTEGER,
    normalize_time_ms INTEGER,
    quality_time_ms INTEGER,
    chunk_time_ms INTEGER,
    validate_time_ms INTEGER,
    ocr_time_ms INTEGER,
    dedup_time_ms INTEGER,
    boilerplate_time_ms INTEGER,
    embed_time_ms INTEGER,
    qdrant_time_ms INTEGER,
    bm25_time_ms INTEGER,
    graph_time_ms INTEGER,
    total_time_ms INTEGER,
    extracted_chars INTEGER,
    chunk_count INTEGER,
    quality_tier TEXT,
    quality_score REAL,
    failure_reason TEXT,
    FOREIGN KEY (source_id) REFERENCES source(source_id),
    FOREIGN KEY (ingest_run_id) REFERENCES ingest_run(ingest_run_id),
    PRIMARY KEY (source_id, ingest_run_id)
);
"""

DDL_SESSION = """
CREATE TABLE IF NOT EXISTS session (
    session_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    selected_ckb_ids_json TEXT NOT NULL,
    answer_mode TEXT NOT NULL,
    state_json TEXT NOT NULL
);
"""

DDL_TURN_TRACE = """
CREATE TABLE IF NOT EXISTS turn_trace (
    trace_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    turn_number INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    raw_query TEXT,
    standalone_query TEXT,
    intent_label TEXT,
    plan_json TEXT,
    candidates_top_m_json TEXT,
    reranked_top_k_json TEXT,
    context_included_ids_json TEXT,
    context_dropped_ids_json TEXT,
    final_answer_text TEXT,
    citations_used_json TEXT,
    verification_status TEXT,
    verification_issues_json TEXT,
    timings_json TEXT,
    FOREIGN KEY (session_id) REFERENCES session(session_id)
);
"""


# --- CP-S02: entity graph (spaCy NER entities linking chunks) ---------------
# Created on demand by ensure_entity_tables(); NOT part of create_all_tables()
# so that existing CKB databases and the 9-table contract are unchanged.

DDL_ENTITY = """
CREATE TABLE IF NOT EXISTS entity (
    entity_id TEXT PRIMARY KEY,
    ckb_id TEXT NOT NULL,
    norm TEXT NOT NULL,
    label TEXT NOT NULL,
    df INTEGER NOT NULL DEFAULT 0,
    UNIQUE (ckb_id, norm, label)
);
"""

DDL_CHUNK_ENTITY = """
CREATE TABLE IF NOT EXISTS chunk_entity (
    chunk_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    mention_count INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (chunk_id, entity_id)
);
"""

DDL_IDX_CHUNK_ENTITY_ENTITY = """
CREATE INDEX IF NOT EXISTS idx_chunk_entity_entity ON chunk_entity(entity_id);
"""


def ensure_entity_tables(conn: sqlite3.Connection) -> None:
    """Create the entity / chunk_entity tables and index if absent (idempotent).

    Safe to run on an existing CKB database. Used by the backfill script, the
    ingest hook and the graph expander guard.

    Args:
        conn: SQLite connection
    """
    cursor = conn.cursor()
    cursor.execute(DDL_ENTITY)
    cursor.execute(DDL_CHUNK_ENTITY)
    cursor.execute(DDL_IDX_CHUNK_ENTITY_ENTITY)
    conn.commit()


def create_all_tables(conn: sqlite3.Connection) -> None:
    """Create all 9 tables in the database.

    Args:
        conn: SQLite connection
    """
    cursor = conn.cursor()

    # Phase 1 tables
    cursor.execute(DDL_CKB)
    cursor.execute(DDL_INGEST_RUN)
    cursor.execute(DDL_SOURCE)
    cursor.execute(DDL_DOC)
    cursor.execute(DDL_CHUNK)
    cursor.execute(DDL_EDGE)
    cursor.execute(DDL_METRICS_SOURCE)

    # Phase 2 tables
    cursor.execute(DDL_SESSION)
    cursor.execute(DDL_TURN_TRACE)

    conn.commit()

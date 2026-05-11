# Spec Patch: Multi-CKB Query Fix

**Status:** APPROVED — patches applied, ready for implementation  
**Scope:** Query pipeline only (no ingest or schema changes)  
**Risk:** Medium — touches 9 files, all changes are mechanical signature propagation

---

## 1. Problem Statement

When a session is created with `ckb_ids = ["ckb_A", "ckb_B"]`, all retrieval operates exclusively against `ckb_A`. Secondary CKBs are silently ignored. Root causes are in three layers:

### Layer 1 — Session index stores only first CKB

**`src/rag/api/app.py:52`**
```python
session_index[sid] = ckb_ids[0]   # BUG: discards all but first
```

**`src/rag/api/routers/sessions.py:85`**
```python
request.app.state.session_index[session.session_id] = body.ckb_ids[0]  # BUG
```

All subsequent query lookups use `session_index.get(session_id)` → get a single `ckb_id` string → build a single `db_path` and pass a single `bm25_store`.

### Layer 2 — `main.query()` opens only one of everything

**`src/rag/main.py:145–172`**
```python
ckb_id = session.ckb_ids[0]          # only first CKB
conn = get_db(db_path)                # one SQLite conn
qdrant_store = QdrantStore(ckb_id, …) # one Qdrant dir (per-CKB physically isolated)
answer_query(…, {ckb_id: bm25_store}, qdrant_store, conn, …)
```

Each CKB has its own Qdrant directory (`ckb/<ckb_id>/qdrant/`). Vectors for `ckb_B` cannot be found by searching `ckb_A`'s Qdrant store.

### Layer 3 — All downstream functions accept a single connection

- `retrieve_candidates(… qdrant_store, conn …)` — BM25 enrichment at line 81, warm-start at line 127, dense search hits wrong Qdrant store
- `rerank(… conn)` — chunk text lookup only hits primary DB
- `expand_graph(… conn)` — edge queries and chunk fetch only hit primary DB
- `prefetch_chunk_texts(conn, …)` — only hits primary DB
- `package_context(… conn …)` — only hits primary DB

---

## 2. Architecture of the Fix

### Central idea

Propagate two new types through the pipeline:

| Old | New | Notes |
|-----|-----|-------|
| `conn: sqlite3.Connection` | `conns: Dict[str, sqlite3.Connection]` | keyed by `ckb_id` |
| `qdrant_store: QdrantStore` | `qdrant_stores: List[QdrantStore]` | one per CKB, same order as `session.ckb_ids` |
| `bm25_store: Optional[BM25Store]` | `bm25_stores: Optional[Dict[str, BM25Store]]` | keyed by `ckb_id` |

Add one new helper: `get_chunks_by_ids_multi(conns, chunk_ids)` — queries every DB and unions results.

Session persistence (`save_session`, `persist_turn_trace`) always uses `conns[session.ckb_ids[0]]` — the primary CKB's DB.

Graph edge queries route to `conns[seed.ckb_id]` — edges are within-CKB (cross-CKB reference edges would be in future scope).

---

## 3. File-by-File Changes

### File 1: `src/rag/db/ops_chunk.py`

**Add one new function** after the existing `get_chunks_by_ids` function:

```python
def get_chunks_by_ids_multi(
    conns: Dict[str, "sqlite3.Connection"],
    chunk_ids: List[str],
) -> List[Dict[str, Any]]:
    """Retrieve chunks across multiple CKB databases.

    Queries each DB in conns, unions results, deduplicates by chunk_id.
    Missing IDs are silently skipped (same contract as get_chunks_by_ids).
    """
    if not chunk_ids or not conns:
        return []
    seen: set = set()
    results: List[Dict[str, Any]] = []
    for conn in conns.values():
        for chunk in get_chunks_by_ids(conn, chunk_ids):
            cid = chunk["chunk_id"]
            if cid not in seen:
                seen.add(cid)
                results.append(chunk)
    return results
```

Add `get_chunks_by_ids_multi` to the module-level `__all__` or ensure the import in callers uses it directly.

Also update the import line at the top to include `Dict` if not already present:
```python
from typing import Any, Dict, List, Optional  # add Dict if missing
```

---

### File 2: `src/rag/api/app.py`

**Line 31** — change type annotation:
```python
# Before
session_index: dict[str, str] = {}
# After
session_index: dict[str, list] = {}
```

**Line 52** — store full list:
```python
# Before
session_index[sid] = ckb_ids[0]
# After
session_index[sid] = ckb_ids
```

No other changes in this file. The BM25 cache (`app.state.bm25_cache`) is already keyed by `ckb_id` for all CKBs — no change needed there.

---

### File 3: `src/rag/api/routers/sessions.py`

**`create_session_endpoint` (line 84–85):**
```python
# Before
with request.app.state.session_index_lock:
    request.app.state.session_index[session.session_id] = body.ckb_ids[0]
# After
with request.app.state.session_index_lock:
    request.app.state.session_index[session.session_id] = body.ckb_ids
```

**`get_session_endpoint` (lines 94–103):**
```python
# Before
ckb_id = request.app.state.session_index.get(session_id)
if ckb_id is None:
    raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
# After
ckb_ids = request.app.state.session_index.get(session_id)
if ckb_ids is None:
    raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
db_path = ckb_config.ckb_base_dir / ckb_ids[0] / "data.db"
```

**`delete_session_endpoint` (lines 115–128):** same pattern — `ckb_id` → `ckb_ids`, `ckb_ids[0]` for `db_path`.

**`query_endpoint` non-streaming path (lines 136–163):**
```python
# Before
ckb_id = request.app.state.session_index.get(session_id)
if ckb_id is None:
    raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
…
turn = rag_main.query(text, session, ckb_config, rag_config,
                      bm25_store=request.app.state.bm25_cache.get(ckb_id))

# After
ckb_ids = request.app.state.session_index.get(session_id)
if ckb_ids is None:
    raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
db_path = ckb_config.ckb_base_dir / ckb_ids[0] / "data.db"
…
bm25_stores = {cid: request.app.state.bm25_cache.get(cid) for cid in ckb_ids}
turn = rag_main.query(text, session, ckb_config, rag_config,
                      bm25_stores=bm25_stores)
```

**`query_endpoint` SSE streaming path (line 185):**
```python
# Before
bm25_store=request.app.state.bm25_cache.get(ckb_id)
# After
bm25_stores={cid: request.app.state.bm25_cache.get(cid) for cid in ckb_ids}
```

**`query_endpoint` SSE streaming path — `db_path` (line 141):**
```python
# Before
db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
# After  (same line, now ckb_ids is a list)
db_path = ckb_config.ckb_base_dir / ckb_ids[0] / "data.db"
```

**`list_turns` endpoint (lines 231–235):**
```python
# Before
with request.app.state.session_index_lock:
    ckb_id = request.app.state.session_index.get(session_id)
if ckb_id is None:
    raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"

# After
with request.app.state.session_index_lock:
    ckb_ids = request.app.state.session_index.get(session_id)
if ckb_ids is None:
    raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
db_path = ckb_config.ckb_base_dir / ckb_ids[0] / "data.db"
```

---

### File 4: `src/rag/main.py`

**Imports — add:**
```python
import sqlite3
from typing import Dict, List  # if not already present
```

**`query()` signature change:**
```python
# Before
def query(
    raw_text: str,
    session: SessionState,
    ckb_config: CKBConfig,
    rag_config: RAGConfig,
    token_callback: Optional[Callable[[str], None]] = None,
    bm25_store: Optional[BM25Store] = None,
) -> TurnResult:

# After
def query(
    raw_text: str,
    session: SessionState,
    ckb_config: CKBConfig,
    rag_config: RAGConfig,
    token_callback: Optional[Callable[[str], None]] = None,
    bm25_stores: Optional[Dict[str, BM25Store]] = None,
) -> TurnResult:
```

**`query()` body — replace entirely:**
```python
# Open one SQLite connection per CKB
conns: Dict[str, sqlite3.Connection] = {}
for ckb_id in session.ckb_ids:
    db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
    conns[ckb_id] = get_db(db_path)

try:
    # Load BM25 for all CKBs if not provided by caller
    if bm25_stores is None:
        bm25_stores = {}
        for ckb_id in session.ckb_ids:
            store = BM25Store(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
            try:
                store.load()
                bm25_stores[ckb_id] = store
            except Exception:
                log.warning("BM25 index load failed for %s — dense-only retrieval", ckb_id)
                bm25_stores[ckb_id] = None

    # Open Qdrant for each CKB
    qdrant_stores: List[QdrantStore] = []
    for ckb_id in session.ckb_ids:
        qs = QdrantStore(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
        qs.ensure_collection()
        qdrant_stores.append(qs)

    try:
        result = answer_query(
            raw_text,
            session,
            ckb_config,
            rag_config,
            bm25_stores,
            qdrant_stores,
            conns,
            token_callback,
        )
    finally:
        for qs in qdrant_stores:
            qs.close()
finally:
    for conn in conns.values():
        conn.close()

return result
```

---

### File 5: `src/rag/query/pipeline.py`

**Imports — add/update:**
```python
from typing import Callable, Dict, List, Optional
```

**`answer_query()` signature change:**
```python
# Before
def answer_query(
    …
    bm25_stores: Dict[str, BM25Store],
    qdrant_store: QdrantStore,
    conn: sqlite3.Connection,
    …
) -> TurnResult:

# After
def answer_query(
    …
    bm25_stores: Dict[str, BM25Store],
    qdrant_stores: List[QdrantStore],
    conns: Dict[str, sqlite3.Connection],
    …
) -> TurnResult:
```

**Step 4 — retrieve_candidates call (line 87–89):**
```python
# Before
candidates = retrieve_candidates(plan, bm25_stores, qdrant_store, conn, ckb_config.runtime)
# After
candidates = retrieve_candidates(plan, bm25_stores, qdrant_stores, conns, ckb_config.runtime)
```

**Step 5 — rerank call (line 96):**
```python
# Before
evidence = rerank(plan, candidates, conn)
# After
evidence = rerank(plan, candidates, conns)
```

**Not-found gate — prefetch_chunk_texts (line 104):**
```python
# Before
chunk_texts = prefetch_chunk_texts(conn, chunk_ids)
# After
chunk_texts = prefetch_chunk_texts(conns, chunk_ids)
```

**Step 6 — package_context (line 118):**
```python
# Before
bundle = package_context(evidence, plan, conn, rag_config)
# After
bundle = package_context(evidence, plan, conns, rag_config)
```

**Step 9 — session persistence (lines 166–167):** use primary conn only:
```python
# Before
save_session(conn, session)
persist_turn_trace(conn, session.session_id, session.turn_count, raw_text, turn_result)
# After
primary_conn = conns[session.ckb_ids[0]]
save_session(primary_conn, session)
persist_turn_trace(primary_conn, session.session_id, session.turn_count, raw_text, turn_result)
```

---

### File 6: `src/rag/query/retriever.py`

**Imports — update:**
```python
from ..db.ops_chunk import get_chunks_by_ids, get_chunks_by_ids_multi
```

**`retrieve_candidates()` signature change:**
```python
# Before
def retrieve_candidates(
    plan: RetrievalPlan,
    bm25_stores: Dict[str, BM25Store],
    qdrant_store: QdrantStore,
    conn: sqlite3.Connection,
    ckb_config: dict,
) -> CandidateSet:

# After
def retrieve_candidates(
    plan: RetrievalPlan,
    bm25_stores: Dict[str, BM25Store],
    qdrant_stores: List[QdrantStore],
    conns: Dict[str, sqlite3.Connection],
    ckb_config: dict,
) -> CandidateSet:
```

**BM25 enrichment (line 81):**
```python
# Before
bm25_chunks = get_chunks_by_ids(conn, bm25_chunk_ids)
# After
bm25_chunks = get_chunks_by_ids_multi(conns, bm25_chunk_ids)
```

**Dense retrieval (line 106–110):** replace single store search with loop:
```python
# Before
dense_results = qdrant_store.search(
    query_vector=query_vector,
    limit=plan.budgets.n_dense,
    filters=qdrant_filter,
)

# After
raw_dense: list = []
for qs in qdrant_stores:
    raw_dense.extend(qs.search(
        query_vector=query_vector,
        limit=plan.budgets.n_dense,
        filters=qdrant_filter,
    ))
# Dedup by chunk_id keeping highest score
_seen_dense: Dict[str, dict] = {}
for hit in raw_dense:
    cid = hit["chunk_id"]
    if cid not in _seen_dense or hit["score"] > _seen_dense[cid]["score"]:
        _seen_dense[cid] = hit
dense_results = list(_seen_dense.values())
```

**Warm-start query (lines 127–144):** replace single-conn query with multi-conn iteration:
```python
# Before
cursor = conn.cursor()
cursor.execute("""
    SELECT chunk_id, doc_id, ckb_id FROM chunk
    WHERE doc_id IN ({placeholders}) AND active = 1
    AND boilerplate_flag = 0 AND duplicate_of_chunk_id IS NULL
    ORDER BY chunk_index ASC
    LIMIT ?
""", (*plan.soft_boosts.boost_doc_ids, plan.budgets.n_warm))
for i, row in enumerate(cursor.fetchall()):
    warm_candidates[row["chunk_id"]] = {…}

# After
_warm_rows: list = []
for _conn in conns.values():
    _cursor = _conn.cursor()
    _cursor.execute(
        f"""
        SELECT chunk_id, doc_id, ckb_id, chunk_index FROM chunk
        WHERE doc_id IN ({placeholders}) AND active = 1
        AND boilerplate_flag = 0 AND duplicate_of_chunk_id IS NULL
        ORDER BY chunk_index ASC
        """,
        tuple(plan.soft_boosts.boost_doc_ids),
    )
    _warm_rows.extend(_cursor.fetchall())
# Sort by chunk_index across all CKBs, dedup, take top n_warm
_warm_seen: set = set()
for row in sorted(_warm_rows, key=lambda r: r["chunk_index"]):
    if len(warm_candidates) >= plan.budgets.n_warm:
        break
    cid = row["chunk_id"]
    if cid in _warm_seen:
        continue
    _warm_seen.add(cid)
    warm_candidates[cid] = {
        "doc_id": row["doc_id"],
        "ckb_id": row["ckb_id"],
        "warm_rank": len(warm_candidates) + 1,
    }
```

**Missing warm metadata (line 148–153):**
```python
# Before
extra_chunks = get_chunks_by_ids(conn, missing_warm_ids)
# After
extra_chunks = get_chunks_by_ids_multi(conns, missing_warm_ids)
```

**Exclusions query (lines 179–187):** This queries for boilerplate/duplicate flags. Since chunk_ids are already known from the union set (which came from BM25+dense lookups in the correct DBs), this query can run against all conns safely:
```python
# Before
cursor = conn.cursor()
cursor.execute(f"SELECT chunk_id FROM chunk WHERE {where_clause}")
excluded_chunk_ids = {row["chunk_id"] for row in cursor.fetchall()}

# After
excluded_chunk_ids: set = set()
for _conn in conns.values():
    _cursor = _conn.cursor()
    _cursor.execute(f"SELECT chunk_id FROM chunk WHERE {where_clause}")
    excluded_chunk_ids.update(row["chunk_id"] for row in _cursor.fetchall())
```

---

### File 7: `src/rag/query/reranker.py`

**Imports — update:**
```python
from ..db.ops_chunk import get_chunks_by_ids_multi  # replace or add alongside get_chunks_by_ids
from typing import Dict, List, Optional, Protocol, runtime_checkable  # add Dict
```

**`Reranker` Protocol:**
```python
def rerank(
    self,
    plan: RetrievalPlan,
    candidates: CandidateSet,
    conns: Dict[str, sqlite3.Connection],  # was: conn
) -> RerankedEvidenceList: ...
```

**`HeuristicReranker.rerank()` signature:**
```python
# Before
def rerank(self, plan, candidates, conn: sqlite3.Connection) -> RerankedEvidenceList:
# After
def rerank(self, plan, candidates, conns: Dict[str, sqlite3.Connection]) -> RerankedEvidenceList:
```

**Inside `HeuristicReranker.rerank()`:**
```python
# Before
chunks = get_chunks_by_ids(conn, chunk_ids)
# After
chunks = get_chunks_by_ids_multi(conns, chunk_ids)
```

**Graph expansion call inside `HeuristicReranker.rerank()` (line ~147):**
```python
# Before
expansion_candidates = expand_graph(seeds, plan.graph_policy, conn)
# and the None-check: if plan.graph_policy.enabled and evidence and conn is not None:
# After
expansion_candidates = expand_graph(seeds, plan.graph_policy, conns)
# and: if plan.graph_policy.enabled and evidence and conns:
```

**`CrossEncoderReranker.rerank()` signature:**
```python
# Before
def rerank(self, plan, candidates, conn: sqlite3.Connection) -> RerankedEvidenceList:
# After
def rerank(self, plan, candidates, conns: Dict[str, sqlite3.Connection]) -> RerankedEvidenceList:
```

**Heuristic fallback call inside `CrossEncoderReranker.rerank()` (line 238):**
```python
# Before
return HeuristicReranker().rerank(plan, candidates, conn)
# After
return HeuristicReranker().rerank(plan, candidates, conns)
```

**Inside `CrossEncoderReranker.rerank()` — chunk text lookup (line 248):**
```python
# Before
chunks = get_chunks_by_ids(conn, chunk_ids)
# After
chunks = get_chunks_by_ids_multi(conns, chunk_ids)
```

**Inside `CrossEncoderReranker.rerank()` — graph expansion call (line ~325):**
```python
# Before
expansion_candidates = expand_graph(seeds, plan.graph_policy, conn)
# and the None-check: if plan.graph_policy.enabled and evidence and conn is not None:
# After
expansion_candidates = expand_graph(seeds, plan.graph_policy, conns)
# and: if plan.graph_policy.enabled and evidence and conns:
```

**Top-level `rerank()` function signature (line 379):**
```python
# Before
def rerank(plan, candidates, conn: Optional[sqlite3.Connection]) -> RerankedEvidenceList:
# After
def rerank(plan, candidates, conns: Optional[Dict[str, sqlite3.Connection]]) -> RerankedEvidenceList:
```

**Inside top-level `rerank()`:**
```python
# Before
return CrossEncoderReranker().rerank(plan, candidates, conn)
# After
return CrossEncoderReranker().rerank(plan, candidates, conns)
```

---

### File 8: `src/rag/query/graph_expander.py`

**Imports — update:**
```python
import sqlite3
from typing import Dict, List  # add Dict
from ..db.ops_chunk import get_chunks_by_ids, get_chunks_by_ids_multi  # add multi
```

**`expand_graph()` signature:**
```python
# Before
def expand_graph(
    seeds: List[EvidenceChunk],
    graph_policy: GraphPolicyConfig,
    conn: sqlite3.Connection,
) -> List[ExpansionCandidate]:

# After
def expand_graph(
    seeds: List[EvidenceChunk],
    graph_policy: GraphPolicyConfig,
    conns: Dict[str, sqlite3.Connection],
) -> List[ExpansionCandidate]:
```

**Edge traversal per seed (line 60–72):** route to the seed's own CKB DB:
```python
# Before
cursor = conn.cursor()
cursor.execute(…, (seed.chunk_id, *edge_allowlist, seed.chunk_id, *edge_allowlist))

# After
_seed_conn = conns.get(seed.ckb_id) or next(iter(conns.values()))
cursor = _seed_conn.cursor()
cursor.execute(…, (seed.chunk_id, *edge_allowlist, seed.chunk_id, *edge_allowlist))
```

**Batch fetch of expansion chunk metadata (line 116):**
```python
# Before
fetched = get_chunks_by_ids(conn, [ec.chunk_id for ec in expansion_candidates])
# After
fetched = get_chunks_by_ids_multi(conns, [ec.chunk_id for ec in expansion_candidates])
```

---

### File 9: `src/rag/query/not_found.py`

**`prefetch_chunk_texts()` signature:**
```python
# Before
def prefetch_chunk_texts(conn: sqlite3.Connection, chunk_ids: List[str]) -> Dict[str, str]:
    placeholders = ",".join("?" * len(chunk_ids))
    cursor = conn.execute(
        f"SELECT chunk_id, text_norm FROM chunk WHERE chunk_id IN ({placeholders})",
        chunk_ids,
    )
    return {row[0]: row[1] for row in cursor.fetchall() if row[1] is not None}

# After
def prefetch_chunk_texts(
    conns: Dict[str, sqlite3.Connection], chunk_ids: List[str]
) -> Dict[str, str]:
    if not chunk_ids or not conns:
        return {}
    result: Dict[str, str] = {}
    placeholders = ",".join("?" * len(chunk_ids))
    for conn in conns.values():
        cursor = conn.execute(
            f"SELECT chunk_id, text_norm FROM chunk WHERE chunk_id IN ({placeholders})",
            chunk_ids,
        )
        for row in cursor.fetchall():
            if row[1] is not None and row[0] not in result:
                result[row[0]] = row[1]
    return result
```

Add `Dict` to imports: `from typing import Dict, List, Optional`.

---

### File 10: `src/rag/query/packager.py`

**`package_context()` signature:**
```python
# Before
def package_context(
    evidence: RerankedEvidenceList,
    plan: RetrievalPlan,
    conn: sqlite3.Connection,
    rag_config: dict,
) -> ContextBundle:

# After
def package_context(
    evidence: RerankedEvidenceList,
    plan: RetrievalPlan,
    conns: Dict[str, sqlite3.Connection],
    rag_config: dict,
) -> ContextBundle:
```

**All `get_chunks_by_ids(conn, …)` calls inside packager.py:**
```python
# Before
chunks = get_chunks_by_ids(conn, chunk_ids)
# After
chunks = get_chunks_by_ids_multi(conns, chunk_ids)
```

Update imports:
```python
from ..db.ops_chunk import get_chunks_by_ids_multi  # replaces get_chunks_by_ids
from typing import Dict, List  # add Dict if not present
```

---

### File 11: Test files with direct call-site references

The following test files call `retrieve_candidates`, `rerank`, `package_context`, `expand_graph`, and `HeuristicReranker/CrossEncoderReranker.rerank()` directly with the old single-conn / single-store signatures. They will raise `TypeError` after the production signature changes. Each call site requires a mechanical wrap — no test logic changes.

**Complete list of files affected:**

| File | Standard sites | Special (`conn=None`) sites |
|------|---------------|----------------------------|
| `tests/test_cp07_vertical.py` | ~21 | 0 |
| `tests/test_cp07_robust.py` | ~34 | 2 |
| `tests/diag_test09.py` | 3 | 0 |
| `tests/diag_quality_compare.py` | 3 | 0 |
| `tests/test_cp15.py` | ~35 | 1 |
| `tests/test_cp17.py` | ~35 | 0 |
| `tests/test_system_gaps.py` | ~11 | 0 |
| `tests/test_cp_prd.py` | ~3 | 0 |
| `tests/test_spec_patch_fixes.py` | 0 | 0 — no changes needed |

---

**Standard pattern (apply at every call site where `conn` is a real connection object):**

`retrieve_candidates` — wrap `qdrant_store` in a list, `conn` in a dict:
```python
# Before (positional)
retrieve_candidates(plan, {ckb_id: bm25_store}, qdrant_store, conn, ckb_config.runtime)
# After
retrieve_candidates(plan, {ckb_id: bm25_store}, [qdrant_store], {ckb_id: conn}, ckb_config.runtime)

# Before (keyword-argument form — used in test_cp07_vertical.py:268, test_cp17.py)
retrieve_candidates(plan=plan, bm25_stores=..., qdrant_store=qdrant_store, conn=conn, ckb_config=...)
# After — rename the keyword arguments, same values
retrieve_candidates(plan=plan, bm25_stores=..., qdrant_stores=[qdrant_store], conns={ckb_id: conn}, ckb_config=...)
```

`rerank` / `HeuristicReranker().rerank()` / `CrossEncoderReranker().rerank()` — wrap `conn` in a dict:
```python
# Before
rerank(plan, candidates, conn)
HeuristicReranker().rerank(plan, candidates, conn)
CrossEncoderReranker().rerank(plan, candidates, conn)
# After
rerank(plan, candidates, {ckb_id: conn})
HeuristicReranker().rerank(plan, candidates, {ckb_id: conn})
CrossEncoderReranker().rerank(plan, candidates, {ckb_id: conn})
```

`package_context` — wrap `conn` in a dict:
```python
# Before
package_context(evidence_list, plan, conn, rag_config)
# After
package_context(evidence_list, plan, {ckb_id: conn}, rag_config)
```

`expand_graph` — wrap `conn` in a dict:
```python
# Before
expand_graph(seeds, graph_policy, conn)
# After
expand_graph(seeds, graph_policy, {ckb_id: conn})
```

`prefetch_chunk_texts` (if called directly in any test) — wrap `conn` in a dict:
```python
# Before
prefetch_chunk_texts(conn, chunk_ids)
# After
prefetch_chunk_texts({ckb_id: conn}, chunk_ids)
```

---

**`ckb_id` value to use at each file's call sites:**

Not all files have `ckb_id` as a pre-existing local variable. Use the literal string where noted:

| File | `ckb_id` source | Value |
|------|----------------|-------|
| `test_cp07_vertical.py` | Local variable `ckb_id` already in fixture scope | use as-is |
| `test_cp07_robust.py` | Local variable `ckb_id` already in fixture scope | use as-is |
| `diag_test09.py` | Local variable `ckb_id` already in scope | use as-is |
| `diag_quality_compare.py` | Local variable `ckb_id` already in scope | use as-is |
| `test_cp15.py` | `_make_candidates()` hardcodes `ckb_id="ckb_test"`; chunk specs built from candidates carry same value | use literal `"ckb_test"` |
| `test_cp17.py` | `CHUNK_SPECS` all use `"ckb_1"`; `_make_evidence()` defaults to `ckb_id="ckb_1"` | use literal `"ckb_1"` |
| `test_system_gaps.py` — single-CKB retriever tests | chunk specs use `"ckb_1"` | use literal `"ckb_1"` |
| `test_system_gaps.py` — two-CKB retriever tests | chunks from both ckb_1 and ckb_2 in one conn | use `{"ckb_1": conn, "ckb_2": conn}` — same conn for both keys |
| `test_system_gaps.py` — rerank call (line 931) | candidates built with `ckb_id="ckb_test"` | use literal `"ckb_test"` |
| `test_cp_prd.py` | Local variable `ckb_id` already in scope | use as-is |

**Note for `test_system_gaps.py` two-CKB tests**: passing `{"ckb_1": conn, "ckb_2": conn}` (same in-memory conn under two keys) is safe. `get_chunks_by_ids_multi` deduplicates by chunk_id, so querying the same conn twice produces no duplicates in the result.

**Note for `test_system_gaps.py` empty-ckb_ids test (line 196–209)**: the `ValueError` fires before any `conns` or `qdrant_stores` access, so both new parameters need keyword-renames only — neither value is read. Apply both changes:
- `qdrant_store=_FakeQdrantStore()` → `qdrant_stores=[_FakeQdrantStore()]`
- `conn=conn` → `conns={"_": conn}` (placeholder key, never read)

---

**Special case — `conn=None` keyword-argument call sites (do NOT use the dict-wrap pattern):**

Three call sites pass `conn=None` as an explicit keyword argument on early-exit paths (empty evidence / empty candidates). The dict-wrap pattern must NOT be used here. `{ckb_id: None}` is a truthy non-empty dict — `not conns` evaluates to `False`, so if the early-exit guard were ever removed, the code would iterate `conns.values()` and call `get_chunks_by_ids(None, [...])`, raising `AttributeError`. For these three call sites, apply a **keyword rename only**:

`test_cp07_robust.py:986`:
```python
# Before
bundle = package_context(evidence, plan=None, conn=None, rag_config=None)
# After
bundle = package_context(evidence, plan=None, conns=None, rag_config=None)
```

`test_cp07_robust.py:1148`:
```python
# Before
result = rerank(plan=None, candidates=empty_candidates, conn=None)
# After
result = rerank(plan=None, candidates=empty_candidates, conns=None)
```

`test_cp15.py:882`:
```python
# Before
result = rerank(plan=None, candidates=empty_set, conn=None)
# After
result = rerank(plan=None, candidates=empty_set, conns=None)
```

---

## 4. What Does NOT Change

- **Schema**: no DDL changes; edges remain within-CKB by design
- **Session persistence**: `save_session` and `persist_turn_trace` always use `conns[session.ckb_ids[0]]` (primary CKB's DB)
- **BM25 cache in `app.py`**: already loads all CKBs at startup — no change
- **Ingest pipeline**: no changes
- **`QdrantStore` class**: no changes; just instantiated multiple times
- **`bm25_stores` dict in `retriever.py`**: already correctly written as multi-CKB — no change to BM25 query loop
- **Session object (`SessionState`)**: already stores `ckb_ids: List[str]` — no change

---

## 5. Edge Cases and Constraints

| Case | Handling |
|------|----------|
| Single-CKB session | `session.ckb_ids = ["ckb_A"]` → `conns` has one entry → all functions work identically to before |
| BM25 unavailable for one CKB | `bm25_stores[ckb_id] = None` → retriever's BM25 loop already skips `None` stores |
| Qdrant empty for one CKB | `qs.search(…)` returns `[]` → merged dense_results simply shorter |
| Chunk belongs to CKB not in conns | Impossible at runtime: `conns` is built from `session.ckb_ids`, same IDs that generated the chunks |
| Graph seed from secondary CKB | `conns.get(seed.ckb_id)` finds the right conn; edges are in that CKB's DB |
| Session persistence | Always goes to `conns[session.ckb_ids[0]]` — primary CKB |

---

## 6. Test Commands (after implementation)

```bash
# Unit smoke — test_cp07_vertical, test_cp07_robust, diag files will pass
# ONLY after the File 11 call-site wraps are applied alongside the production changes.
# Without File 11 updates these files raise TypeError on every direct call site.
python -m pytest tests/ -x -q

# Manual multi-CKB smoke test (requires two CKBs ingested)
# Start server, create session with both CKB ids, query something from each CKB,
# verify citations from both CKBs appear in the response.

# Regression — eval set (single-CKB queries must still score 17/20)
python scripts/run_eval.py
```

---

## 7. Verdict

**APPROVABLE AS-IS** — all changes are mechanical signature propagation + one new helper function. No business logic changes. Single-CKB behavior is identical to current.

File 11 (test call-site wraps) covers 8 test files (original 4 + `test_cp15.py`, `test_cp17.py`, `test_system_gaps.py`, `test_cp_prd.py`) and 3 `conn=None` keyword-rename-only sites. All wraps are mechanical and require no test logic changes. Without File 11 the test suite will TypeError on every direct pipeline call site.

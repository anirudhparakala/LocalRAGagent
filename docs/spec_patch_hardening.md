# Spec Patch — Production Hardening (CP-HRD1 through CP-HRD4)

**Status**: Proposed
**Date**: 2026-03-15
**Context**: Post-CP-19 system readiness assessment identified four production risks that pass all current tests but will silently fail or crash in real deployments. This patch defines four hardening checkpoints to be implemented before or alongside CP-20.

---

## CP-HRD1 — Absolute base-path config

### Problem

Every path consumer in the system constructs CKB paths by concatenating a `cache_root` string literal `"ckb"` with `Path(...)`. This is relative to `os.getcwd()` at call time. If the process is invoked from any directory other than the repo root — a CLI wrapper, a service, a different working directory — all artifact reads and writes fail. `create_session()` raises `SessionCreationError("BM25 index not found")` even though the index exists on disk.

Affected files (8 total):
- `src/rag/index/bm25_store.py` — `BM25Store(cache_root="ckb")`
- `src/rag/index/qdrant_store.py` — `QdrantStore(cache_root="ckb")`
- `src/rag/ingest/cache.py` — `cache_fetch_result(cache_root="ckb")`, `cache_rendered_result(cache_root="ckb")`
- `src/rag/ingest/normalize.py` — `_persist_normalized_text`: hardcoded `Path("ckb") / ckb_id / "parsed" / doc_id` (no `cache_root` param — different fix, see §Fix §3)
- `src/rag/ingest/readiness.py` — `check_readiness(cache_root="ckb")`
- `src/rag/ingest/rescue_html.py` — `cache_rendered_result(ckb_id, source_id, rendered_bytes)` at line 183 (no `cache_root` arg; uses default)
- `src/rag/ingest/table_handler.py` — `persist_tables_json(cache_root="ckb")`
- `src/rag/query/session.py` — `Path("ckb") / ckb_id / "indexes" / "bm25" / ...`

### Fix

#### 1. Resolution logic (in `config.py`)

Add `ckb_base_dir: Path` to `CKBConfig`:

```python
import os
from pathlib import Path

# Resolution order (first match wins):
# 1. Environment variable CKB_BASE_DIR (absolute or relative — resolved to absolute)
# 2. ckb_config.yaml key runtime.ckb_base_dir (if present and non-null)
# 3. Default: Path(os.getcwd()).resolve() / "ckb"

def _resolve_ckb_base(runtime: dict) -> Path:
    env = os.environ.get("CKB_BASE_DIR")
    if env:
        return Path(env).resolve()
    yaml_val = runtime.get("ckb_base_dir")
    if yaml_val:
        return Path(yaml_val).resolve()
    return Path(os.getcwd()).resolve() / "ckb"
```

`CKBConfig` gains the new field and `from_dict` calls `_resolve_ckb_base`:

```python
import os
from dataclasses import dataclass, field   # field already imported in config.py

@dataclass
class CKBConfig:
    config_version: str
    runtime: Dict[str, Any]
    # NEW — resolved absolute path at load time.
    # Default matches resolution rule #3 (CWD/ckb) so that tests which construct
    # CKBConfig(config_version=..., runtime=...) directly continue to work without
    # supplying ckb_base_dir explicitly.  from_dict() always overrides it via
    # _resolve_ckb_base(), which honours the env-var and YAML-key rules.
    ckb_base_dir: Path = field(
        default_factory=lambda: Path(os.getcwd()).resolve() / "ckb"
    )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CKBConfig":
        defaults = data.get("ckb_config_yaml_defaults", {})
        runtime = defaults.get("runtime", {})
        return cls(
            config_version=defaults.get("config_version", "phase1_v1"),
            runtime=runtime,
            ckb_base_dir=_resolve_ckb_base(runtime),   # NEW — overrides default
        )
```

`CKBConfig.ckb_base_dir` is an absolute `Path` — callers never call `.resolve()` on it again.

**Backward-compatibility guarantee**: existing tests that construct `CKBConfig(config_version=..., runtime=...)` without supplying `ckb_base_dir` continue to work — the default resolves to `Path(os.getcwd()).resolve() / "ckb"`, identical to the legacy hard-coded behaviour. No existing test file needs to be modified solely due to this change.

`_resolve_ckb_base(runtime_dict) -> Path` is a module-level function in `config.py` so it can be called without a full `CKBConfig` instance (needed by `session.py` which receives a raw dict).

#### 2. Propagation — seven files with `cache_root`

**Rule**: rename the `cache_root: str` parameter to `base_dir: Path` in every affected module. Internal path construction becomes `self.base_dir / ...` (already an absolute Path). All callers pass `config.ckb_base_dir`.

**Note on `html_rescue_ladder` type annotation**: The actual signature uses `config: Any`, not `config: CKBConfig`. This is a pre-existing annotation weakness. The fix described below works correctly because all callers always pass a `CKBConfig` instance. No annotation change is required by this checkpoint, but the attribute `config.ckb_base_dir` will be present on the object at runtime after CP-HRD1.

**`BM25Store` and `QdrantStore`** — rename parameter only; `config: dict` (runtime dict) stays unchanged:

```python
# Before:
def __init__(self, ckb_id: str, config: dict, cache_root: str = "ckb"):
    self.index_dir = Path(self.cache_root) / ckb_id / "indexes" / "bm25"

# After:
def __init__(self, ckb_id: str, config: dict, base_dir: Path):
    self.index_dir = self.base_dir / ckb_id / "indexes" / "bm25"
```

No default value — `base_dir` is required; callers must always pass `config.ckb_base_dir` explicitly.

**`cache.py`** (`cache_fetch_result`, `cache_rendered_result`) — rename parameter in **both** functions:

```python
# Before:
def cache_fetch_result(ckb_id, source_id, content_bytes, headers, cache_root: str = "ckb"):
    raw_dir = Path(cache_root) / ckb_id / "raw" / source_id

def cache_rendered_result(ckb_id, source_id, rendered_bytes, cache_root: str = "ckb"):
    raw_dir = Path(cache_root) / ckb_id / "raw" / source_id

# After:
def cache_fetch_result(ckb_id, source_id, content_bytes, headers, base_dir: Path):
    raw_dir = base_dir / ckb_id / "raw" / source_id

def cache_rendered_result(ckb_id, source_id, rendered_bytes, base_dir: Path):
    raw_dir = base_dir / ckb_id / "raw" / source_id
```

**`readiness.py`** (`check_readiness`) — rename parameter:

```python
# Before:
def check_readiness(conn, ckb_id, config: CKBConfig, cache_root: str = "ckb"):
    qdrant_path = Path(cache_root, ckb_id, "qdrant")

# After:
def check_readiness(conn, ckb_id, config: CKBConfig, base_dir: Path):
    qdrant_path = base_dir / ckb_id / "qdrant"
```

**`table_handler.py`** (`persist_tables_json`) — rename parameter:

```python
# Before:
def persist_tables_json(tables, doc_id, ckb_id, cache_root: str = "ckb"):
    tables_dir = Path(cache_root) / ckb_id / "parsed" / doc_id

# After:
def persist_tables_json(tables, doc_id, ckb_id, base_dir: Path):
    tables_dir = base_dir / ckb_id / "parsed" / doc_id
```

#### 3. `normalize.py` — different fix (no existing `cache_root` param)

`_persist_normalized_text` currently has no path parameter — it hardcodes `Path("ckb")`. The public `normalize_text` already receives `config: CKBConfig`. Thread the resolved path through:

```python
# Before:
def _persist_normalized_text(doc_id, ckb_id, text_raw, text_norm, elements):
    parsed_dir = Path("ckb") / ckb_id / "parsed" / doc_id

# After:
def _persist_normalized_text(doc_id, ckb_id, text_raw, text_norm, elements, base_dir: Path):
    parsed_dir = base_dir / ckb_id / "parsed" / doc_id
```

`normalize_text` (public) already receives `config: CKBConfig`; add the pass-through:

```python
def normalize_text(elements, doc_id, ckb_id, config: CKBConfig) -> Tuple[str, str]:
    ...
    _persist_normalized_text(doc_id, ckb_id, text_raw, text_norm, elements,
                             base_dir=config.ckb_base_dir)   # NEW
```

No signature change to `normalize_text` — `config: CKBConfig` already carries `ckb_base_dir`.

#### 4. Session BM25 check

`create_session()` in `session.py` receives `ckb_config` as a raw runtime dict (`ckb_config: dict`). Call `_resolve_ckb_base` directly:

```python
# Before:
bm25_index_path = Path("ckb") / ckb_id / "indexes" / "bm25" / "bm25_index.bin"

# After:
from ..config import _resolve_ckb_base
bm25_base = _resolve_ckb_base(ckb_config)   # ckb_config is the runtime dict
bm25_index_path = bm25_base / ckb_id / "indexes" / "bm25" / "bm25_index.bin"
```

#### 5. Config YAML (no breaking change)

`ckb_config.yaml` gains one optional key under `ckb_config_yaml_defaults.runtime`:

```yaml
runtime:
  ckb_base_dir: null  # null = use CKB_BASE_DIR env var or cwd/ckb default
```

`null` means "use resolution order above." Existing configs without it behave identically to today when invoked from the repo root.

#### 6. Callers updated

All callers that construct `BM25Store`, `QdrantStore`, call `cache_fetch_result`/`cache_rendered_result`, `check_readiness`, or `persist_tables_json` must pass `config.ckb_base_dir`:

| Caller | Site | Change |
|--------|------|--------|
| `orchestrator.py` | `QdrantStore(ckb_id, config.runtime)` | → `QdrantStore(ckb_id, config.runtime, base_dir=config.ckb_base_dir)` |
| `orchestrator.py` | `BM25Store(ckb_id, config.runtime)` | → `BM25Store(ckb_id, config.runtime, base_dir=config.ckb_base_dir)` |
| `orchestrator.py` | `check_readiness(conn, ckb_id, config)` | → `check_readiness(conn, ckb_id, config, base_dir=config.ckb_base_dir)` |
| `pipeline.py` | `cache_fetch_result(ckb_id, source_id, ...)` (2 sites) | add `base_dir=config.ckb_base_dir` |
| `pipeline.py` | `persist_tables_json(..., ckb_id)` | add `base_dir=config.ckb_base_dir` |
| `rescue_html.py` | `cache_rendered_result(ckb_id, source_id, rendered_bytes)` | add `base_dir=config.ckb_base_dir` (`config: CKBConfig` already in `html_rescue_ladder` signature) |
| `session.py` | BM25 path check | use `_resolve_ckb_base(ckb_config)` (see §4) |
| `session.py` | `QdrantStore(ckb_id, ckb_config, cache_root="ckb")` | → `QdrantStore(ckb_id, ckb_config, base_dir=_resolve_ckb_base(ckb_config))` |
| All test files | any `BM25Store`, `QdrantStore`, `cache_fetch_result`, etc. | pass `base_dir=tmp_path` (absolute `Path`) |

`retriever.py` and `query/pipeline.py` receive pre-constructed `BM25Store`/`QdrantStore` instances — no change needed at those sites.

#### 7. Existing test files requiring `base_dir` update

Because `base_dir` has no default, every existing test that constructs the 6 affected functions/classes will fail with `TypeError` unless updated. The mechanical change in every case is:
- `cache_root=str(some_path)` → `base_dir=Path(some_path)` (change kwarg name, wrap in `Path`)
- `cache_root="ckb"` → `base_dir=Path.cwd() / "ckb"` (or the contextually appropriate absolute Path)
- Calls with no `cache_root` kwarg that relied on the default → add `base_dir=tmp_path` (for test isolation)

| Test file | Affected call sites | Required update |
|-----------|--------------------|----|
| `tests/test_cp02.py` | `cache_fetch_result(...)` × 4, no `cache_root` kwarg | add `base_dir=tmp_path` |
| `tests/test_cp05.py` | `QdrantStore(...)` × ~15, `BM25Store(...)` × ~20, all with `cache_root=temp_cache_root` | rename to `base_dir=Path(temp_cache_root)` |
| `tests/test_cp06_integrate.py` | `QdrantStore(...)`, `BM25Store(...)`, `cache_root=str(Path.cwd()/"ckb")` | `base_dir=Path.cwd()/"ckb"` |
| `tests/test_cp07_robust.py` | `QdrantStore(...)` × 1, `BM25Store(...)` × ~18, `cache_root=str(temp_dir/"ckb")` | `base_dir=tmp_path/"ckb"` (use pytest `tmp_path`) |
| `tests/test_cp07_vertical.py` | `QdrantStore(...)` × 1, `BM25Store(...)` × ~8, `cache_root=str(Path.cwd()/"ckb")` | `base_dir=Path.cwd()/"ckb"` |
| `tests/test_cp08.py` | `cache_rendered_result(...)` × 1, no `cache_root` | add `base_dir=tmp_path` |
| `tests/test_cp09.py` | `persist_tables_json(...)` × 2, no `cache_root` | add `base_dir=tmp_path` |
| `tests/test_cp10_integrate.py` | `BM25Store(..., cache_root="ckb")` × 1 | `base_dir=Path.cwd()/"ckb"` |
| `tests/test_cp14_integrate.py` | `check_readiness(..., cache_root=str(tmp_path))` × ~13 | rename to `base_dir=tmp_path` (drop `str()`) |
| `tests/test_cp18_integrate.py` | `BM25Store(...)`, `QdrantStore(...)`, `cache_root=str(Path.cwd()/"ckb")` | `base_dir=Path.cwd()/"ckb"` |
| `tests/test_p1q04.py` | `BM25Store(..., cache_root=str(tmp_path))` × 1 | `base_dir=tmp_path` |
| `tests/test_p1q_integrate.py` | `BM25Store(..., cache_root=cache_root)` × 1 (var is a str) | `base_dir=Path(cache_root)` |
| `tests/test_cp01_cp02_integration.py` | `cache_fetch_result(...)` × 1, no `cache_root` | add `base_dir=tmp_path` |
| `tests/test_cp01_cp02_cp03_integration.py` | `cache_fetch_result(...)` × 1, no `cache_root` | add `base_dir=tmp_path` |
| `tests/test_cp01_cp04_integration.py` | `cache_fetch_result(...)` × 1, no `cache_root` | add `base_dir=tmp_path` |
| `tests/diag_test09.py` | `BM25Store(..., cache_root=str(temp_dir/"ckb"))` × 1 | `base_dir=Path(temp_dir)/"ckb"` |
| `tests/diag_quality_compare.py` | `BM25Store(...)`, `QdrantStore(...)`, `cache_root=str(Path.cwd()/"ckb")` | `base_dir=Path.cwd()/"ckb"` |

**Note**: `tests/test_system_gaps.py` and `tests/test_cp11_integrate.py` use fake/mock subclasses (`_FakeBM25Store`, `_FakeQdrantStore`) and `patch.object` — they do not construct the real classes and require no update.

#### 8. Tests (`tests/test_cp_hrd1.py`)

All path assertions use `tmp_path` (pytest built-in fixture) — never `/tmp/...` literals (not portable on Windows):

1. Set env var `CKB_BASE_DIR=str(tmp_path)`, call `_resolve_ckb_base({})` → assert result equals `tmp_path.resolve()`
2. Pass `runtime={"ckb_base_dir": str(tmp_path)}`, no env var → assert result equals `tmp_path.resolve()`
3. Neither set → assert result equals `Path(os.getcwd()).resolve() / "ckb"`
4. Env var takes precedence over yaml key when both are set → env var value wins
5. `BM25Store` constructed with `base_dir=tmp_path` (absolute `Path`) → `build()` + `persist()` + `load()` roundtrip succeeds; `QdrantStore` constructed with `base_dir=tmp_path` → `ensure_collection()` creates collection successfully; `check_readiness` constructed with `base_dir=tmp_path` → paths resolve under `tmp_path`. **Setup required**: this test must create an in-memory (or `tmp_path`) SQLite DB and call `create_schema(conn)` before passing `conn` to `check_readiness`, otherwise the function fails before reaching any path check. The assertion is that Qdrant/BM25/manifest paths are constructed under `tmp_path`, not that `check_readiness` returns `True` (it won't — no chunks are indexed).

**Files touched**: `src/rag/config.py`, `src/rag/index/bm25_store.py`, `src/rag/index/qdrant_store.py`, `src/rag/ingest/cache.py`, `src/rag/ingest/normalize.py`, `src/rag/ingest/readiness.py`, `src/rag/ingest/rescue_html.py`, `src/rag/ingest/table_handler.py`, `src/rag/ingest/orchestrator.py`, `src/rag/ingest/pipeline.py`, `src/rag/query/session.py`, `config/ckb_config.yaml`, `tests/test_cp_hrd1.py`

**Breaking change**: `cache_root: str` parameter on `BM25Store`, `QdrantStore`, `cache_fetch_result`, `cache_rendered_result`, `readiness.py`, `table_handler.py` renamed to `base_dir: Path` with no default. `normalize.py::_persist_normalized_text` gains a new `base_dir: Path` parameter. All callers must pass `config.ckb_base_dir` (absolute Path) — this is a mechanical update with no logic changes.

**Acceptance check**: All five `_resolve_ckb_base` resolution rules pass; `BM25Store`, `QdrantStore`, and `check_readiness` complete a roundtrip in a temp directory.

**Commands**:
```bash
pytest tests/test_cp_hrd1.py -v
```

---

## CP-HRD2 — Session deserialization round-trip

### Problem

`ops_session.py::load_session()` returns a raw dict with `state_json` as an unparsed JSON string. There is no `deserialize_session()` function. Any caller that needs to resume a session from the database (process restart, multi-process server, crash recovery) must manually `json.loads(row["state_json"])` and reconstruct the `SessionState` dataclass with all nested objects (`TopicEntry`, `EntityEntry`, `LastTurnAnchors`). This is a missing API contract that will cause `AttributeError` or `TypeError` at runtime when the caller assumes the returned object is a `SessionState`.

### Fix

#### 1. `deserialize_session(row: dict) -> Optional[SessionState]`

Add to `ops_session.py`. Also add `TopicEntry`, `EntityEntry`, `LastTurnAnchors` to the existing import from `..models.schemas` (currently only `SessionState` is imported):

```python
from ..models.schemas import SessionState, TopicEntry, EntityEntry, LastTurnAnchors

def deserialize_session(row: dict) -> Optional[SessionState]:
    """Reconstruct SessionState from a load_session() row dict.

    Parses state_json and rebuilds all nested dataclasses.
    Returns None if row is None or state_json is missing/corrupt.

    Args:
        row: dict returned by load_session(). May be None (session not found).

    Returns:
        SessionState if deserialization succeeds, None otherwise.
    """
    if row is None:
        return None
    try:
        data = json.loads(row["state_json"])
    except (KeyError, json.JSONDecodeError):
        return None

    try:
        return SessionState(
            session_id=data["session_id"],
            ckb_ids=data["ckb_ids"],
            answer_mode=data["answer_mode"],
            topic_stack=[TopicEntry(**t) for t in data.get("topic_stack", [])],
            entity_registry=[EntityEntry(**e) for e in data.get("entity_registry", [])],
            last_turn_anchors=LastTurnAnchors(**data.get("last_turn_anchors", {})),
            turn_count=data.get("turn_count", 0),
            created_at=data.get("created_at", ""),
            last_updated_at=data.get("last_updated_at", ""),
        )
    except (KeyError, TypeError):
        return None
```

Returns `None` on any parse failure rather than raising — callers treat `None` as "session not resumable, create a new one."

#### 2. `load_and_deserialize_session(conn, session_id) -> Optional[SessionState]`

Convenience wrapper:

```python
def load_and_deserialize_session(
    conn: sqlite3.Connection,
    session_id: str,
) -> Optional[SessionState]:
    """Load and deserialize a session in one call.

    Returns SessionState if found and valid, None otherwise.
    """
    return deserialize_session(load_session(conn, session_id))
```

#### 3. Tests (in `tests/test_cp_hrd2.py`)

1. **Round-trip — fresh session**: `create SessionState → save_session → load_session → deserialize_session` → assert all fields equal original (session_id, ckb_ids, answer_mode, turn_count, created_at)
2. **Round-trip — populated session**: Session with non-empty `topic_stack` (2 entries), `entity_registry` (3 entries), `last_turn_anchors` with chunk/doc IDs and `last_outline` dict → save → load → deserialize → assert nested objects reconstruct correctly (TopicEntry fields, EntityEntry aliases list, LastTurnAnchors.last_outline)
3. **None on missing session**: `load_and_deserialize_session(conn, "nonexistent_id")` → returns `None`
4. **None on corrupt JSON**: Insert row with `state_json = "not-json"` directly → `deserialize_session` returns `None` without raising
5. **None on partial data**: Insert row with `state_json = "{}"` (empty object, missing required keys) → `deserialize_session` returns `None` without raising
6. **`load_and_deserialize_session` convenience**: Single call roundtrip with valid session_id → returns `SessionState`

**Files touched**: `src/rag/db/ops_session.py`, `tests/test_cp_hrd2.py`

**Acceptance check**: All 6 round-trip and failure-mode tests pass; no `AttributeError` or `TypeError` leaks out of `deserialize_session`.

**Commands**:
```bash
pytest tests/test_cp_hrd2.py -v
```

---

## CP-HRD3 — Generator robustness

### Problem A — `token_callback` unguarded

`generator.py` line 204 calls `token_callback(token)` with no exception handling. If the caller provides a UI callback (e.g., a websocket send, a progress bar update) that raises any exception, the exception propagates up through `generate_answer()` → `answer_query()`. The Step 9 guard in `pipeline.py` only wraps session persistence, not generation. The turn crashes with no `TurnResult` returned, no session update, and no trace persisted.

### Fix A

Wrap the callback invocation:

```python
# Before:
if token and token_callback:
    token_callback(token)

# After:
if token and token_callback:
    try:
        token_callback(token)
    except Exception:
        log.warning("token_callback raised; disabling for this turn", exc_info=True)
        token_callback = None  # disable for remainder of this generation
```

Setting `token_callback = None` after the first failure prevents repeated log spam on every subsequent token while still completing the generation normally.

### Problem B — Ollama model tag matching

`session.py` `create_session()` checks `if gen_model_id not in model_names`. Ollama returns model names with full tags, e.g. `qwen2.5:7b-instruct` or `qwen2.5:7b-instruct:latest`. If the user pulled the model and Ollama stored it under a slightly different tag string, the exact string `in` check fails and `SessionCreationError` is raised even though the model is available and functional.

### Fix B

Normalize both sides before comparison:

```python
def _model_name_matches(config_name: str, available_names: list[str]) -> bool:
    """Check if config_name matches any entry in available_names.

    Matching rules (applied in order, first match wins):
    1. Exact string match
    2. Strip ':latest' suffix from available name, then exact match
    3. config_name is a prefix of an available name up to the next ':'
       (e.g. "qwen2.5:7b-instruct" matches "qwen2.5:7b-instruct:q4_k_m")
    """
    for name in available_names:
        if name == config_name:
            return True
        # Strip :latest suffix
        stripped = name[:-7] if name.endswith(":latest") else name
        if stripped == config_name:
            return True
        # Prefix match on base tag (everything before the second colon)
        if name.startswith(config_name + ":"):
            return True
    return False
```

Replace the inline check in `create_session()`:

```python
# Before:
if gen_model_id not in model_names:
    raise SessionCreationError(...)

# After:
if not _model_name_matches(gen_model_id, model_names):
    raise SessionCreationError(
        f"Ollama generation model {gen_model_id} not found. "
        f"Available: {model_names}. Run: ollama pull {gen_model_id}"
    )
```

`_model_name_matches` is a module-private function in `session.py`.

#### Tests (in `tests/test_cp_hrd3.py`)

**Mocking approach**: Use `unittest.mock.patch` to replace `httpx.Client` with a mock that returns a controlled response. All tests that exercise `create_session()` patch `httpx.Client` so no real Ollama process is needed:

```python
from unittest.mock import patch, MagicMock

def _make_ollama_mock(model_names: list[str]):
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.json.return_value = {"models": [{"name": n} for n in model_names]}
    mock_response.raise_for_status.return_value = None
    mock_client.__enter__.return_value.get.return_value = mock_response
    return mock_client

# Usage in test:
with patch("src.rag.query.session.httpx.Client", return_value=_make_ollama_mock([...])):
    ...
```

**token_callback guard:**

All three token_callback tests mock Ollama with a fake streaming response. Use the helper below, which correctly sets up `httpx.Client.stream()` as a context manager:

```python
from contextlib import contextmanager
from unittest.mock import patch, MagicMock

def _make_stream_mock(token_words: list[str]):
    """Return a patch target for httpx.Client that simulates a streaming generation response.

    token_words: list of non-empty token strings to yield (e.g. ["Hello", " world", "."])
    The mock yields one JSON line per token, then a final done=true line.
    Patch target: "src.rag.query.generator.httpx.Client"
    """
    import json

    lines = [json.dumps({"response": w, "done": False}) for w in token_words]
    lines.append(json.dumps({"response": "", "done": True,
                              "prompt_eval_count": 5, "eval_count": len(token_words)}))

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.iter_lines.return_value = iter(lines)
    # stream() is used as a context manager: `with client.stream(...) as response:`
    mock_stream_cm = MagicMock()
    mock_stream_cm.__enter__ = MagicMock(return_value=mock_response)
    mock_stream_cm.__exit__ = MagicMock(return_value=False)

    mock_client_instance = MagicMock()
    mock_client_instance.stream.return_value = mock_stream_cm

    mock_client_cm = MagicMock()
    mock_client_cm.__enter__ = MagicMock(return_value=mock_client_instance)
    mock_client_cm.__exit__ = MagicMock(return_value=False)

    return mock_client_cm

# Usage in test:
with patch("src.rag.query.generator.httpx.Client", return_value=_make_stream_mock(["Hello", " world"])):
    result, outline = generate_answer(bundle, session, rag_config, token_callback=my_cb)
```

1. Callback that raises `RuntimeError` on first call → `generate_answer` completes normally, returns valid `GeneratedAnswer`, callback disabled after first failure (assert callback called exactly once despite multiple tokens)
2. Callback that is `None` → no error, generation proceeds normally (existing behavior unchanged)
3. Callback that never raises → called for every non-empty token (existing behavior unchanged)

**Model tag matching:**
4. `_model_name_matches("qwen2.5:7b-instruct", ["qwen2.5:7b-instruct"])` → `True` (exact)
5. `_model_name_matches("qwen2.5:7b-instruct", ["qwen2.5:7b-instruct:latest"])` → `True` (strip :latest)
6. `_model_name_matches("qwen2.5:7b-instruct", ["qwen2.5:7b-instruct:q4_k_m"])` → `True` (prefix)
7. `_model_name_matches("qwen2.5:7b-instruct", ["llama3:8b", "mistral:7b"])` → `False`
8. `_model_name_matches("qwen2.5:7b-instruct", [])` → `False` (empty list)
9. `create_session()` mock: Ollama returns `["qwen2.5:7b-instruct:latest"]` in tags, config has `"qwen2.5:7b-instruct"` → session created successfully (no `SessionCreationError`). Use the concrete helper below to isolate the model-matching logic from Qdrant and BM25 checks.
10. `create_session()` mock: Ollama returns `["llama3:8b"]` → raises `SessionCreationError` with message containing available model names. Use the same Qdrant/BM25 mocks as test 9.

**Concrete mocking helper for tests 9–10** (`create_session()` integration):

```python
from unittest.mock import patch, MagicMock

def _run_create_session(model_names: list[str]):
    """
    Run create_session() with Qdrant, BM25 file existence, and Ollama all mocked.

    Patch targets:
    - "src.rag.index.qdrant_store.QdrantStore" — constructor + get_collection succeed.
      NOTE: QdrantStore is imported lazily *inside* create_session() via
      `from ..index.qdrant_store import QdrantStore`, so it is never bound in the
      session module's namespace. Patching "src.rag.query.session.QdrantStore" would
      raise AttributeError. The correct target is the source module where QdrantStore
      is defined; Python resolves the lazy import from there at call time.
    - "src.rag.query.session.Path.exists"  — BM25 index file always exists
    - "src.rag.query.session.httpx.Client" — Ollama /api/tags returns model_names
    """
    mock_qs_instance = MagicMock()
    mock_qs_instance.client.get_collection.return_value = MagicMock()
    mock_qs_class = MagicMock(return_value=mock_qs_instance)

    ckb_config = {}   # minimal runtime dict; _resolve_ckb_base({}) falls back to CWD/ckb
    rag_config = MagicMock()
    rag_config.models.get.return_value = {"model_id": "qwen2.5:7b-instruct"}

    with patch("src.rag.index.qdrant_store.QdrantStore", mock_qs_class), \
         patch("src.rag.query.session.Path.exists", return_value=True), \
         patch("src.rag.query.session.httpx.Client",
               return_value=_make_ollama_mock(model_names)):
        return create_session(["ckb_test"], "short", ckb_config, rag_config)
```

Rationale for `patch("src.rag.query.session.Path.exists", return_value=True)`:
patching the name `Path.exists` inside the `session` module namespace means the BM25 `bm25_index_path.exists()` call returns `True` without any file on disk. After CP-HRD1 the BM25 path is resolved via `_resolve_ckb_base(ckb_config)` — with an empty runtime dict this falls back to `Path(os.getcwd()).resolve() / "ckb"`. The mock makes the existence check pass regardless of that resolved path.

**Files touched**: `src/rag/query/generator.py`, `src/rag/query/session.py`, `tests/test_cp_hrd3.py`

**Acceptance check**: All 10 tests pass; token_callback failure does not propagate; model tag suffix variants are accepted.

**Commands**:
```bash
pytest tests/test_cp_hrd3.py -v
```

---

## CP-HRD4 — `datetime.utcnow()` deprecation

### Problem

`datetime.utcnow()` is deprecated since Python 3.12 and will emit `DeprecationWarning` on every call. Used in 6 files (10 call sites). Not breaking today but will generate warning noise in logs and will break on Python 3.14+ when the method is removed.

### Fix

Replace all occurrences with `datetime.now(timezone.utc)`. The existing DB schema stores naive ISO strings (no timezone offset), so strip `tzinfo` before calling `.isoformat()`:

```python
# Before:
datetime.utcnow().isoformat()

# After:
from datetime import datetime, timezone        # add timezone to existing import
datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
```

`.replace(tzinfo=None)` produces the same naive ISO string as `utcnow().isoformat()` — no schema migration, no change to existing stored values.

For arithmetic (ops_session.py), the pattern becomes:

```python
# Before:
cutoff = (datetime.utcnow() - timedelta(days=retention_days)).isoformat()

# After:
cutoff = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=retention_days)).isoformat()
```

**Import update required in each file**: Add `timezone` to the existing `from datetime import ...` line. `timedelta` is already imported where needed; do not remove it.

**Occurrences to fix** (6 files, 10 call sites — mechanical replacement):

| File | Call sites | Context |
|------|-----------|---------|
| `src/rag/query/session.py` | 2 | `update_session()` sets `last_updated_at`; `create_session()` sets `created_at` and `last_updated_at` |
| `src/rag/query/trace.py` | 1 | `persist_turn_trace()` sets `created_at` |
| `src/rag/db/ops_session.py` | 2 | `prune_old_traces()` and `cleanup_expired_sessions()` compute cutoff datetime |
| `src/rag/ingest/graph_builder.py` | 3 | Edge timestamp fields (3 separate `now =` assignments) |
| `src/rag/ingest/edge_extractors/spacy_matcher.py` | 1 | Edge timestamp |
| `src/rag/ingest/edge_extractors/pattern_matcher.py` | 1 | Edge timestamp |

#### Tests (in `tests/test_cp_hrd4.py`)

1. **Zero DeprecationWarnings** — for each of the 6 modules, call the relevant public function with `warnings.catch_warnings(record=True)` and `warnings.simplefilter("always")` (required to capture warnings that may have already fired in the same process):

```python
import warnings

def test_no_deprecation_warning_session_update(in_memory_db, minimal_turn_result):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")   # capture all, including duplicates
        update_session(session, turn_result, "query text")
    assert not [x for x in w if issubclass(x.category, DeprecationWarning)]
```

   Fixtures required per module:
   - `session.py`: minimal `SessionState` + `TurnResult` (use existing CP-19 test pattern)
   - `trace.py`: minimal `TurnResult` + in-memory SQLite conn
   - `ops_session.py`: in-memory SQLite conn (call `prune_old_traces` and `cleanup_expired_sessions` directly)
   - `graph_builder.py`: non-empty `chunk_list` (≥1 `ChunkRecord`) so adjacency edges are built and `now =` lines execute
   - `spacy_matcher.py`: chunk with text `"see Section 3.2"` so at least one edge is produced and the `now =` line at line 120 executes; if spaCy is unavailable the test is skipped with `pytest.mark.skipif(not spacy_available, ...)`. Define `spacy_available` at module level in the test file:
     ```python
     try:
         import spacy; spacy.load("en_core_web_sm"); spacy_available = True
     except Exception:
         spacy_available = False
     ```
   - `pattern_matcher.py`: chunk with text containing `"https://doi.org/10.1234/example"` so at least one edge is produced and the `now =` line executes

2. **`prune_old_traces` cutoff correctness** (regression guard): insert a trace with `created_at = (now - 2 days)` and one with `created_at = now`, call `prune_old_traces(conn, retention_days=1)` → only the old trace is deleted.
3. **`cleanup_expired_sessions` cutoff correctness**: same pattern with session `updated_at`; call `cleanup_expired_sessions(conn, timeout_minutes=60)` → only the expired session is deleted.

**Files touched**: `src/rag/query/session.py`, `src/rag/query/trace.py`, `src/rag/db/ops_session.py`, `src/rag/ingest/graph_builder.py`, `src/rag/ingest/edge_extractors/spacy_matcher.py`, `src/rag/ingest/edge_extractors/pattern_matcher.py`, `tests/test_cp_hrd4.py`

**Acceptance check**: Zero `DeprecationWarning` from all 6 modules; cutoff regression tests for prune and cleanup pass.

**Commands**:
```bash
pytest tests/test_cp_hrd4.py -v
```

---

## Dependency order

```
CP-HRD1 (path) → CP-HRD2 (session deser) → CP-HRD3 (generator) → CP-HRD4 (datetime)
```

CP-HRD1 changes the `base_dir` parameter type across several modules; implement it first so subsequent checkpoints don't need to touch those files again. CP-HRD2 through CP-HRD4 are independent of each other and can be done in any order after CP-HRD1.

CP-HRD1 must complete before CP-20 (versioning) since CP-20 creates new Qdrant collections and BM25 indexes — it needs the resolved absolute path from day one.

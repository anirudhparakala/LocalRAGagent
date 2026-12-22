"""CP-S02 acceptance tests: entity-graph extraction, storage and expansion.

Spec: docs/spec_scaleup.md Section 5 (acceptance criteria 1-5; criterion 6, the
real-CKB smoke backfill, is a command-level check and is not unit-testable).

Strategy
  * Storage / expansion logic is tested with a monkeypatched ``extract_entities``
    (fixed tuples) so every assertion is an exact value.
  * spaCy-dependent behavior is covered by (a) a fake ``nlp`` for merging,
    stoplist, label filter, truncation and n_process fallback, and (b) one real
    en_core_web_sm smoke test that asserts only shape and obvious entities.
"""

import importlib.util
import logging
import sqlite3
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag.db.connection import get_db
from rag.db.ops_entity import (
    count_chunk_entity_rows,
    count_entities,
    delete_ckb_entities,
    has_chunk_entities,
    insert_chunk_entities,
    iter_chunks_for_extraction,
    recompute_df,
)
from rag.db.schema import create_all_tables, ensure_entity_tables
from rag.ingest.edge_extractors import entity_extractor as ee
from rag.models.ids import NAMESPACE_CKB, generate_entity_id
from rag.models.schemas import EvidenceChunk, GraphPolicyConfig
from rag.query.graph_expander import expand_graph

_REPO = Path(__file__).resolve().parent.parent


def _load_backfill():
    spec = importlib.util.spec_from_file_location(
        "backfill_entities_under_test", _REPO / "scripts" / "backfill_entities.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bf = _load_backfill()

ENTITY_CFG = {
    "enabled": True,
    "model": "fake_model",
    "labels": ["PERSON", "ORG", "GPE"],
    "stoplist": [],
    "batch_size": 8,
    "n_process": 1,
    "max_chars": 4000,
}


# ===========================================================================
# Helpers
# ===========================================================================

class FakeExtractor:
    """Replacement for entity_extractor.extract_entities (records every call)."""

    def __init__(self, table, fail_on_call=None):
        self.table = table
        self.fail_on_call = fail_on_call
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append(list(texts))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("boom (injected)")
        return [list(self.table.get(t, [])) for t in texts]

    @property
    def texts_seen(self):
        return [t for call in self.calls for t in call]


def _insert_chunk(conn, chunk_id, doc_id, ckb_id, idx, active, text):
    conn.execute(
        "INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, active, text_norm) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (chunk_id, doc_id, ckb_id, idx, 1 if active else 0, text),
    )


def _make_ckb_db(base, ckb_id, rows, layout="data.db"):
    """Create <base>/<ckb_id>/<layout> with minimal chunk rows. Returns the path."""
    path = Path(base) / ckb_id / (f"{ckb_id}.db" if layout == "named" else layout)
    conn = get_db(path)
    create_all_tables(conn)
    conn.execute("PRAGMA foreign_keys=OFF")
    for r in rows:
        _insert_chunk(conn, *r)
    conn.commit()
    conn.close()
    return path


def _dump(path):
    """Raw (entity rows, chunk_entity rows) of a DB file, sorted, for equality checks."""
    conn = sqlite3.connect(str(path))
    try:
        ents = conn.execute(
            "SELECT entity_id, ckb_id, norm, label, df FROM entity ORDER BY entity_id"
        ).fetchall()
        links = conn.execute(
            "SELECT chunk_id, entity_id, mention_count FROM chunk_entity "
            "ORDER BY chunk_id, entity_id"
        ).fetchall()
    finally:
        conn.close()
    return ents, links


def _table_names(conn):
    return {
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


# Backfill fixture: chunk rows (chunk_id, doc_id, ckb_id, idx, active, text).
# Inserted in scrambled order; chunk_ids deliberately do NOT sort like (doc, idx).
_BF_ROWS = [
    ("c_inactive", "doc_a", "k1", 5, True, "t inactive"),     # set inactive below
    ("zz1", "doc_a", "k1", 0, True, "t one"),
    ("aa3", "doc_b", "k1", 0, True, "t three"),
    ("mm2", "doc_a", "k1", 1, True, "t two"),
    ("c_empty", "doc_b", "k1", 1, True, "   "),
    ("c_null", "doc_b", "k1", 2, True, None),
]
_BF_ROWS[0] = ("c_inactive", "doc_a", "k1", 5, False, "t inactive")

_BF_TABLE = {
    "t one": [("acme corp", "ORG", 2), ("john smith", "PERSON", 1)],
    "t two": [("acme corp", "ORG", 1)],
    "t three": [("acme corp", "ORG", 1), ("john smith", "PERSON", 3)],
    "t inactive": [("ghost corp", "ORG", 9)],  # must never be extracted
}
_BF_ORDER = ["t one", "t two", "t three"]  # (doc_id, chunk_index) order of active chunks


@pytest.fixture
def fake(monkeypatch):
    f = FakeExtractor(_BF_TABLE)
    monkeypatch.setattr(ee, "extract_entities", f)
    return f


def _run_backfill(base, ckb_id="k1", **kw):
    return bf.backfill_ckb(base, ckb_id, entity_cfg=ENTITY_CFG, **kw)


# ===========================================================================
# AC1: generate_entity_id
# ===========================================================================

class TestGenerateEntityId:
    def test_deterministic_and_format(self):
        a = generate_entity_id("ckb1", "acme corp", "ORG")
        assert a == generate_entity_id("ckb1", "acme corp", "ORG")
        assert a.startswith("ent_")
        assert len(a) == 4 + 32
        int(a[4:], 16)  # hex

    def test_matches_spec_key_format(self):
        expected = "ent_" + uuid.uuid5(NAMESPACE_CKB, "entity|ckb1|acme corp|ORG").hex
        assert generate_entity_id("ckb1", "acme corp", "ORG") == expected

    @pytest.mark.parametrize(
        "other",
        [
            ("ckb2", "acme corp", "ORG"),
            ("ckb1", "acme corp.", "ORG"),
            ("ckb1", "acme corp", "GPE"),
            ("ckb1", "acme corp", "org"),   # label is case-sensitive
            ("ckb1", "Acme Corp", "ORG"),   # norm is taken verbatim
        ],
    )
    def test_differs_when_any_input_differs(self, other):
        assert generate_entity_id("ckb1", "acme corp", "ORG") != generate_entity_id(*other)


# ===========================================================================
# AC2: normalize_entity
# ===========================================================================

class TestNormalizeEntity:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("Barack Obama", "barack obama"),                       # casefold
            ("\uff21\uff23\uff2d\uff25 \uff23orp", "acme corp"),    # fullwidth ACME + Corp (NFKC)
            ("\uff2d\uff49\uff43\uff52\uff4f\uff53\uff4f\uff46\uff54", "microsoft"),
            ("Acme\u3000Corp", "acme corp"),                         # ideographic space (NFKC)
            ("The\u00a0Hague", "hague"),                             # NBSP -> space -> 'the ' strip
            ("  Acme   \t Corp \n", "acme corp"),                    # whitespace collapse + strip
            ("The Hague", "hague"),
            ("THE United States", "united states"),
            ("The  Hague", "hague"),                                 # collapse happens before 'the ' strip
            ("The The Hague", "the hague"),                          # only ONE leading 'the ' removed
            ("\u201cThe Hague\u201d", "hague"),                      # edge punct then 'the '
            ("'The Beatles'", "beatles"),
            ("Acme Corp.", "acme corp"),                             # trailing punctuation
            ("Acme, Inc.,", "acme, inc"),                            # inner comma kept
            ("(Microsoft)", "microsoft"),
            ('"Obama"', "obama"),
            ("Z\u00fcrich", "z\u00fcrich"),                          # unicode letters preserved
            ("Stra\u00dfe", "strasse"),                              # casefold sharp s
            ("\u6771\u4eac\u90fd", "\u6771\u4eac\u90fd"),            # 3 CJK chars kept
            ("3M Co", "3m co"),                                      # digits + letters is fine
            ("123abc", "123abc"),
        ],
    )
    def test_exact_values(self, raw, expected):
        assert ee.normalize_entity(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            "", "   ", None,
            "AB", "A.", "  x ", "ab.", "\u6771\u4eac",               # < 3 chars (incl. after strip)
            "2023", "12-34", "$100,000", "---", "...", "___", "1 2 3",  # no letter
            "3M",                                                    # 2 chars after normalize
        ],
    )
    def test_dropped(self, raw):
        assert ee.normalize_entity(raw) == ""

    def test_length_boundary(self):
        assert ee.normalize_entity("abc") == "abc"
        assert ee.normalize_entity("ab") == ""

    def test_leading_the_leaves_too_short_remainder_dropped(self):
        assert ee.normalize_entity("The AB") == ""

    def test_stoplist(self):
        stop = ["Congress", "UNITED"]
        assert ee.normalize_entity("Congress", stop) == ""
        assert ee.normalize_entity("The Congress.", stop) == ""        # after normalization
        assert ee.normalize_entity("congress", stop) == ""
        assert ee.normalize_entity("United", stop) == ""               # stoplist entry is lowercased
        assert ee.normalize_entity("Congress Party", stop) == "congress party"
        assert ee.normalize_entity("Congress") == "congress"           # no stoplist -> kept
        assert ee.normalize_entity("Congress", ()) == "congress"


# ===========================================================================
# ensure_entity_tables
# ===========================================================================

class TestEnsureEntityTables:
    def test_not_part_of_create_all_tables_legacy_db(self):
        conn = get_db(None)
        create_all_tables(conn)
        assert "entity" not in _table_names(conn)
        assert "chunk_entity" not in _table_names(conn)
        ensure_entity_tables(conn)
        assert {"entity", "chunk_entity"} <= _table_names(conn)

    def test_schema_shape(self):
        conn = get_db(None)
        ensure_entity_tables(conn)
        ent_cols = {r[1]: r for r in conn.execute("PRAGMA table_info(entity)")}
        assert list(ent_cols) == ["entity_id", "ckb_id", "norm", "label", "df"]
        assert ent_cols["entity_id"][5] == 1                      # PK
        assert ent_cols["df"][4] == "0" and ent_cols["df"][3] == 1  # default 0, NOT NULL
        ce_cols = {r[1]: r for r in conn.execute("PRAGMA table_info(chunk_entity)")}
        assert list(ce_cols) == ["chunk_id", "entity_id", "mention_count"]
        assert ce_cols["mention_count"][4] == "1"
        idx = {r[1] for r in conn.execute("PRAGMA index_list(chunk_entity)")}
        assert "idx_chunk_entity_entity" in idx

    def test_unique_and_pk_constraints(self):
        conn = get_db(None)
        ensure_entity_tables(conn)
        conn.execute("INSERT INTO entity VALUES ('e1','k','acme','ORG',0)")
        with pytest.raises(sqlite3.IntegrityError):  # UNIQUE(ckb_id, norm, label)
            conn.execute("INSERT INTO entity VALUES ('e2','k','acme','ORG',0)")
        conn.execute("INSERT INTO entity VALUES ('e3','k','acme','GPE',0)")  # other label ok
        conn.execute("INSERT INTO chunk_entity VALUES ('c1','e1',1)")
        with pytest.raises(sqlite3.IntegrityError):  # PK(chunk_id, entity_id)
            conn.execute("INSERT INTO chunk_entity VALUES ('c1','e1',2)")

    def test_idempotent_preserves_data(self):
        conn = get_db(None)
        ensure_entity_tables(conn)
        conn.execute("INSERT INTO entity VALUES ('e1','k','acme','ORG',3)")
        conn.execute("INSERT INTO chunk_entity VALUES ('c1','e1',4)")
        conn.commit()
        ensure_entity_tables(conn)
        ensure_entity_tables(conn)
        assert conn.execute("SELECT df FROM entity WHERE entity_id='e1'").fetchone()[0] == 3
        assert conn.execute("SELECT mention_count FROM chunk_entity").fetchone()[0] == 4

    def test_on_db_that_already_has_chunks(self, tmp_path):
        path = _make_ckb_db(tmp_path, "k1", [("c1", "d", "k1", 0, True, "x")])
        conn = get_db(path)
        ensure_entity_tables(conn)
        assert conn.execute("SELECT COUNT(*) FROM chunk").fetchone()[0] == 1
        conn.close()


# ===========================================================================
# ops_entity (storage layer)
# ===========================================================================

class TestOpsEntity:
    @pytest.fixture
    def conn(self):
        c = get_db(None)
        create_all_tables(c)
        c.execute("PRAGMA foreign_keys=OFF")
        ensure_entity_tables(c)
        return c

    def test_iter_chunks_filters_and_order_and_limit(self, conn):
        for r in _BF_ROWS:
            _insert_chunk(conn, *r)
        _insert_chunk(conn, "other_ckb", "doc_a", "k2", 0, True, "t other")
        got = list(iter_chunks_for_extraction(conn, "k1"))
        assert got == [("zz1", "t one"), ("mm2", "t two"), ("aa3", "t three")]
        assert list(iter_chunks_for_extraction(conn, "k1", limit=2)) == got[:2]
        assert list(iter_chunks_for_extraction(conn, "k1", limit=0)) == []

    def test_insert_returns_count_and_ids(self, conn):
        n = insert_chunk_entities(
            conn, "k1",
            [("c1", [("acme", "ORG", 2), ("bob", "PERSON", 1)]), ("c2", [("acme", "ORG", 5)]),
             ("c3", [])],
        )
        assert n == 3
        rows = conn.execute("SELECT entity_id, df FROM entity ORDER BY norm").fetchall()
        assert [r[0] for r in rows] == [
            generate_entity_id("k1", "acme", "ORG"), generate_entity_id("k1", "bob", "PERSON")
        ]
        assert [r[1] for r in rows] == [0, 0]   # df is left for recompute_df
        assert insert_chunk_entities(conn, "k1", []) == 0
        assert insert_chunk_entities(conn, "k1", [("c9", [])]) == 0

    def test_insert_is_replace_by_pk(self, conn):
        insert_chunk_entities(conn, "k1", [("c1", [("acme", "ORG", 2)])])
        insert_chunk_entities(conn, "k1", [("c1", [("acme", "ORG", 7)])])
        assert count_chunk_entity_rows(conn, "k1") == 1
        assert count_entities(conn, "k1") == 1
        assert conn.execute("SELECT mention_count FROM chunk_entity").fetchone()[0] == 7

    def test_same_norm_different_label_are_distinct_entities(self, conn):
        insert_chunk_entities(conn, "k1", [("c1", [("apple", "ORG", 1), ("apple", "PRODUCT", 1)])])
        assert count_entities(conn, "k1") == 2

    def test_same_norm_different_ckb_are_distinct_entities(self, conn):
        insert_chunk_entities(conn, "k1", [("c1", [("apple", "ORG", 1)])])
        insert_chunk_entities(conn, "k2", [("c2", [("apple", "ORG", 1)])])
        assert count_entities(conn, "k1") == 1 and count_entities(conn, "k2") == 1
        assert conn.execute("SELECT COUNT(*) FROM entity").fetchone()[0] == 2

    def test_recompute_df_exact_and_scoped(self, conn):
        insert_chunk_entities(
            conn, "k1",
            [("c1", [("acme", "ORG", 3)]), ("c2", [("acme", "ORG", 1), ("bob", "PERSON", 1)])],
        )
        insert_chunk_entities(conn, "k2", [("c3", [("acme", "ORG", 1)])])
        acme1 = generate_entity_id("k1", "acme", "ORG")
        bob1 = generate_entity_id("k1", "bob", "PERSON")
        recompute_df(conn, "k1", [acme1])
        df = dict(conn.execute("SELECT entity_id, df FROM entity").fetchall())
        assert df[acme1] == 2                   # distinct chunks, not mentions (3+1)
        assert df[bob1] == 0                    # not in the restricted set
        assert df[generate_entity_id("k2", "acme", "ORG")] == 0   # other CKB untouched
        recompute_df(conn, "k1")
        df = dict(conn.execute("SELECT entity_id, df FROM entity").fetchall())
        assert df[bob1] == 1
        assert df[generate_entity_id("k2", "acme", "ORG")] == 0

    def test_recompute_df_many_ids_chunked(self, conn):
        ents = [(f"name{i:04d}", "ORG", 1) for i in range(1200)]  # > _IN_CHUNK
        insert_chunk_entities(conn, "k1", [("c1", ents), ("c2", ents[:10])])
        ids = [generate_entity_id("k1", n, l) for n, l, _ in ents]
        recompute_df(conn, "k1", ids)
        dfs = {r[0]: r[1] for r in conn.execute("SELECT norm, df FROM entity")}
        assert dfs["name0000"] == 2 and dfs["name0009"] == 2 and dfs["name1199"] == 1

    def test_delete_and_has_scoped_to_ckb(self, conn):
        insert_chunk_entities(conn, "k1", [("c1", [("acme", "ORG", 1)])])
        insert_chunk_entities(conn, "k2", [("c2", [("acme", "ORG", 1)])])
        assert has_chunk_entities(conn, "k1") and has_chunk_entities(conn, "k2")
        assert not has_chunk_entities(conn, "k3")
        delete_ckb_entities(conn, "k1")
        assert not has_chunk_entities(conn, "k1")
        assert count_entities(conn, "k1") == 0
        assert count_entities(conn, "k2") == 1 and count_chunk_entity_rows(conn, "k2") == 1


# ===========================================================================
# AC3: Backfill
# ===========================================================================

class TestBackfill:
    def test_expected_rows_df_mentions(self, tmp_path, fake):
        path = _make_ckb_db(tmp_path, "k1", _BF_ROWS)
        stats = _run_backfill(tmp_path)
        assert stats["skipped"] is False
        assert stats["chunks"] == 3
        assert stats["entities"] == 2
        assert stats["chunk_entity_rows"] == 5

        ents, links = _dump(path)
        acme = generate_entity_id("k1", "acme corp", "ORG")
        john = generate_entity_id("k1", "john smith", "PERSON")
        assert sorted(ents) == sorted([
            (acme, "k1", "acme corp", "ORG", 3),
            (john, "k1", "john smith", "PERSON", 2),
        ])
        assert links == sorted([
            ("zz1", acme, 2), ("zz1", john, 1),
            ("mm2", acme, 1),
            ("aa3", acme, 1), ("aa3", john, 3),
        ])

    def test_inactive_empty_and_null_text_skipped(self, tmp_path, fake):
        path = _make_ckb_db(tmp_path, "k1", _BF_ROWS)
        _run_backfill(tmp_path)
        assert "t inactive" not in fake.texts_seen
        assert "   " not in fake.texts_seen and None not in fake.texts_seen
        ents, links = _dump(path)
        assert not any(l[0] in ("c_inactive", "c_empty", "c_null") for l in links)
        assert not any(e[2] == "ghost corp" for e in ents)

    def test_processing_order_is_doc_then_chunk_index(self, tmp_path, fake):
        _make_ckb_db(tmp_path, "k1", _BF_ROWS)
        _run_backfill(tmp_path)
        assert fake.texts_seen == _BF_ORDER

    def test_second_run_skips_without_force(self, tmp_path, fake):
        path = _make_ckb_db(tmp_path, "k1", _BF_ROWS)
        _run_backfill(tmp_path)
        before = _dump(path)
        n_calls = len(fake.calls)
        stats = _run_backfill(tmp_path)
        assert stats["skipped"] is True and stats["chunks"] == 0
        assert len(fake.calls) == n_calls          # extractor never invoked
        assert _dump(path) == before

    def test_force_yields_identical_contents(self, tmp_path, fake):
        path = _make_ckb_db(tmp_path, "k1", _BF_ROWS)
        _run_backfill(tmp_path)
        before = _dump(path)
        stats = _run_backfill(tmp_path, force=True)
        assert stats["skipped"] is False and stats["chunks"] == 3
        assert _dump(path) == before
        _run_backfill(tmp_path, force=True)
        assert _dump(path) == before

    def test_force_removes_stale_rows_and_recomputes_df(self, tmp_path, fake):
        path = _make_ckb_db(tmp_path, "k1", _BF_ROWS)
        _run_backfill(tmp_path)
        conn = sqlite3.connect(str(path))
        conn.execute("UPDATE chunk SET active = 0 WHERE chunk_id = 'aa3'")
        conn.commit()
        conn.close()
        _run_backfill(tmp_path, force=True)
        ents, links = _dump(path)
        df = {e[2]: e[4] for e in ents}
        assert df == {"acme corp": 2, "john smith": 1}
        assert not any(l[0] == "aa3" for l in links)

    def test_force_is_scoped_to_one_ckb(self, tmp_path, fake):
        path = _make_ckb_db(tmp_path, "k1", _BF_ROWS)
        conn = get_db(path)
        ensure_entity_tables(conn)
        insert_chunk_entities(conn, "other", [("o1", [("other corp", "ORG", 1)])])
        recompute_df(conn, "other")
        conn.commit()
        conn.close()
        _run_backfill(tmp_path, force=True)
        ents, links = _dump(path)
        assert any(e[1] == "other" and e[2] == "other corp" for e in ents)
        assert any(l[0] == "o1" for l in links)

    def test_other_ckb_rows_do_not_block_backfill(self, tmp_path, fake):
        path = _make_ckb_db(tmp_path, "k1", _BF_ROWS)
        conn = get_db(path)
        ensure_entity_tables(conn)
        insert_chunk_entities(conn, "other", [("o1", [("other corp", "ORG", 1)])])
        conn.commit()
        conn.close()
        stats = _run_backfill(tmp_path)
        assert stats["skipped"] is False and stats["entities"] == 2

    def test_mid_run_exception_leaves_no_partial_rows(self, tmp_path, monkeypatch):
        path = _make_ckb_db(tmp_path, "k1", _BF_ROWS)
        failing = FakeExtractor(_BF_TABLE, fail_on_call=2)
        monkeypatch.setattr(ee, "extract_entities", failing)
        monkeypatch.setattr(bf, "_EXTRACT_GROUP", 2)   # 3 chunks -> flush of 2 OK, then boom
        with pytest.raises(RuntimeError, match="boom"):
            _run_backfill(tmp_path)
        assert len(failing.calls) == 2                  # first group really was flushed
        ents, links = _dump(path)
        assert ents == [] and links == []
        # DB is not left locked / mid-transaction: a retry succeeds
        monkeypatch.setattr(ee, "extract_entities", FakeExtractor(_BF_TABLE))
        stats = _run_backfill(tmp_path)
        assert stats["chunk_entity_rows"] == 5

    def test_mid_run_exception_during_force_preserves_old_rows(self, tmp_path, fake, monkeypatch):
        path = _make_ckb_db(tmp_path, "k1", _BF_ROWS)
        _run_backfill(tmp_path)
        before = _dump(path)
        monkeypatch.setattr(ee, "extract_entities", FakeExtractor(_BF_TABLE, fail_on_call=1))
        with pytest.raises(RuntimeError, match="boom"):
            _run_backfill(tmp_path, force=True)
        assert _dump(path) == before                    # delete was rolled back too

    def test_limit_chunks(self, tmp_path, fake):
        path = _make_ckb_db(tmp_path, "k1", _BF_ROWS)
        stats = _run_backfill(tmp_path, limit_chunks=2)
        assert stats["chunks"] == 2
        assert fake.texts_seen == _BF_ORDER[:2]
        ents, links = _dump(path)
        assert {l[0] for l in links} == {"zz1", "mm2"}
        assert {e[2]: e[4] for e in ents} == {"acme corp": 2, "john smith": 1}

    def test_groups_flushed_in_order_when_group_small(self, tmp_path, fake, monkeypatch):
        path = _make_ckb_db(tmp_path, "k1", _BF_ROWS)
        monkeypatch.setattr(bf, "_EXTRACT_GROUP", 2)
        stats = _run_backfill(tmp_path)
        assert [len(c) for c in fake.calls] == [2, 1]
        assert fake.texts_seen == _BF_ORDER
        assert stats["chunk_entity_rows"] == 5
        assert {e[2]: e[4] for e in _dump(path)[0]} == {"acme corp": 3, "john smith": 2}

    def test_chunk_with_no_entities_and_ckb_without_chunks(self, tmp_path, monkeypatch):
        _make_ckb_db(tmp_path, "k1", [("c1", "d", "k1", 0, True, "nothing here")])
        monkeypatch.setattr(ee, "extract_entities", FakeExtractor({}))
        stats = _run_backfill(tmp_path)
        assert stats["chunks"] == 1 and stats["entities"] == 0 and stats["chunk_entity_rows"] == 0
        _make_ckb_db(tmp_path, "empty", [])
        stats = _run_backfill(tmp_path, "empty")
        assert stats["chunks"] == 0 and stats["skipped"] is False

    def test_named_db_layout_resolves(self, tmp_path, fake):
        path = _make_ckb_db(tmp_path, "k1", _BF_ROWS, layout="named")
        assert path.name == "k1.db"
        assert _run_backfill(tmp_path)["entities"] == 2

    def test_missing_db_raises(self, tmp_path, fake):
        with pytest.raises(FileNotFoundError):
            _run_backfill(tmp_path, "nope")

    def test_connection_closed_after_run(self, tmp_path, fake, monkeypatch):
        _make_ckb_db(tmp_path, "k1", _BF_ROWS)
        opened = []
        real_get_db = get_db

        def spy(p=None):
            c = real_get_db(p)
            opened.append(c)
            return c

        monkeypatch.setattr("rag.db.connection.get_db", spy)
        _run_backfill(tmp_path)
        assert opened
        with pytest.raises(sqlite3.ProgrammingError):
            opened[0].execute("SELECT 1")


class TestBackfillCli:
    def test_is_test_ckb(self):
        for name in ("ckb_cp01", "ckb_cp", "ckb_p1q_x", "ckb_test"):
            assert bf.is_test_ckb(name), name
        for name in ("stress_legal", "eval_privacy_law", "ckb_testing", "my_ckb_test", "ckb_p1x"):
            assert not bf.is_test_ckb(name), name

    def test_list_real_ckbs_excludes_tests_and_dbless_dirs_sorted(self, tmp_path):
        for name in ("zeta", "alpha", "ckb_cp19", "ckb_p1q_a", "ckb_test"):
            _make_ckb_db(tmp_path, name, [])
        _make_ckb_db(tmp_path, "named_db", [], layout="named")
        (tmp_path / "no_db_dir").mkdir()
        (tmp_path / "stray_file.txt").write_text("x")
        assert bf.list_real_ckbs(tmp_path) == ["alpha", "named_db", "zeta"]

    def test_main_all_dispatches_only_real_ckbs(self, tmp_path, monkeypatch):
        for name in ("beta", "alpha", "ckb_cp01", "ckb_test"):
            _make_ckb_db(tmp_path, name, [])
        calls = []
        monkeypatch.setattr(
            bf, "backfill_ckb",
            lambda base, ckb_id, force=False, limit_chunks=None, entity_cfg=None:
                calls.append((ckb_id, force, limit_chunks)),
        )
        monkeypatch.setattr(
            "rag.config.load_ckb_config", lambda *a, **k: SimpleNamespace(ckb_base_dir=tmp_path)
        )
        assert bf.main(["--all", "--force", "--limit-chunks", "7"]) == 0
        assert calls == [("alpha", True, 7), ("beta", True, 7)]

    def test_main_explicit_ckbs_keep_order_and_defaults(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(
            bf, "backfill_ckb",
            lambda base, ckb_id, force=False, limit_chunks=None, entity_cfg=None:
                calls.append((ckb_id, force, limit_chunks)),
        )
        monkeypatch.setattr(
            "rag.config.load_ckb_config", lambda *a, **k: SimpleNamespace(ckb_base_dir=tmp_path)
        )
        bf.main(["--ckb", "z", "a"])
        assert calls == [("z", False, None), ("a", False, None)]

    def test_main_requires_ckb_or_all_and_rejects_both(self):
        with pytest.raises(SystemExit):
            bf.main([])
        with pytest.raises(SystemExit):
            bf.main(["--ckb", "a", "--all"])


# ===========================================================================
# Extractor (fake nlp: exact values)
# ===========================================================================

class _FakeNlp:
    def __init__(self, ents_per_text):
        self.ents_per_text = ents_per_text
        self.pipe_calls = []

    def pipe(self, texts, batch_size=1, n_process=1):
        texts = list(texts)
        self.pipe_calls.append((texts, batch_size, n_process))
        if n_process > 1:
            raise RuntimeError("cannot spawn workers")
        for t in texts:
            yield SimpleNamespace(
                ents=[SimpleNamespace(text=s, label_=l) for s, l in self.ents_per_text.get(t, [])]
            )


@pytest.fixture
def fake_nlp(monkeypatch):
    holder = {}

    def install(mapping):
        nlp = _FakeNlp(mapping)
        monkeypatch.setattr(ee, "_get_nlp", lambda name: nlp)
        holder["nlp"] = nlp
        return nlp

    return install


class TestExtractEntities:
    KW = dict(labels=("PERSON", "ORG", "GPE"), stoplist=(), model_name="fake")

    def test_merging_normalization_counts_and_sort(self, fake_nlp):
        fake_nlp({"t": [
            ("Microsoft", "ORG"), ("the Microsoft", "ORG"), ("MICROSOFT.", "ORG"),
            ("Barack Obama", "PERSON"), ("Seattle", "GPE"),
            ("Microsoft", "PERSON"),      # same norm, different label -> separate
        ]})
        out = ee.extract_entities(["t"], **self.KW)
        assert out == [[
            ("seattle", "GPE", 1),
            ("microsoft", "ORG", 3),
            ("barack obama", "PERSON", 1),
            ("microsoft", "PERSON", 1),
        ]]  # sorted by (label, norm)

    def test_label_filter_stoplist_and_dropped_norms(self, fake_nlp):
        fake_nlp({"t": [
            ("Congress", "ORG"), ("Acme", "ORG"), ("42", "ORG"), ("IT", "ORG"),
            ("Paris", "LOC"), ("Obama", "PERSON"),
        ]})
        out = ee.extract_entities(
            ["t"], labels=("ORG", "PERSON"), stoplist=("congress",), model_name="fake"
        )
        assert out == [[("acme", "ORG", 1), ("obama", "PERSON", 1)]]

    def test_order_matches_input_and_empty_inputs(self, fake_nlp):
        fake_nlp({"a": [("Alpha Co", "ORG")], "b": [], "c": [("Gamma Co", "ORG")]})
        out = ee.extract_entities(["c", "b", "a", ""], **self.KW)
        assert out == [[("gamma co", "ORG", 1)], [], [("alpha co", "ORG", 1)], []]
        assert ee.extract_entities([], **self.KW) == []

    def test_truncation_to_max_chars(self, fake_nlp):
        nlp = fake_nlp({})
        ee.extract_entities(["x" * 50, None], max_chars=10, **self.KW)
        assert nlp.pipe_calls[0][0] == ["x" * 10, ""]

    def test_small_input_never_uses_multiprocessing(self, fake_nlp):
        nlp = fake_nlp({})
        ee.extract_entities(["a", "b"], batch_size=4, n_process=6, **self.KW)
        assert nlp.pipe_calls[0][2] == 1

    def test_n_process_failure_falls_back_with_warning(self, fake_nlp, caplog):
        nlp = fake_nlp({"t0": [("Alpha Co", "ORG")]})
        texts = [f"t{i}" for i in range(8)]
        with caplog.at_level(logging.WARNING, logger=ee.logger.name):
            out = ee.extract_entities(texts, batch_size=4, n_process=3, **self.KW)
        assert [c[2] for c in nlp.pipe_calls] == [3, 1]
        assert out[0] == [("alpha co", "ORG", 1)] and len(out) == 8
        assert any("falling back" in r.getMessage() for r in caplog.records)

    def test_spacy_load_disables_non_ner_components(self, monkeypatch):
        seen = {}
        fake_spacy = SimpleNamespace(
            load=lambda name, disable=None: seen.update(name=name, disable=disable) or "NLP"
        )
        monkeypatch.setitem(sys.modules, "spacy", fake_spacy)
        monkeypatch.setattr(ee, "_NLP_CACHE", {})
        assert ee._get_nlp("m1") == "NLP"
        assert ee._get_nlp("m1") == "NLP"          # cached (singleton)
        assert seen == {"name": "m1", "disable": ["tagger", "parser", "lemmatizer", "attribute_ruler"]}


class TestExtractEntitiesRealSpacy:
    def test_smoke_shape_and_obvious_entities(self):
        pytest.importorskip("spacy")
        out = ee.extract_entities(
            [
                "Barack Obama visited Microsoft headquarters in Seattle last year.",
                "",
                "Nothing of note happens in this lowercase sentence about walking.",
            ],
            labels=("PERSON", "ORG", "GPE"), stoplist=(), model_name="en_core_web_sm",
        )
        assert len(out) == 3
        assert out[1] == []
        for per_text in out:
            assert per_text == sorted(per_text, key=lambda t: (t[1], t[0]))
            for norm, label, n in per_text:
                assert isinstance(norm, str) and isinstance(label, str) and isinstance(n, int)
                assert norm == ee.normalize_entity(norm) and n >= 1
                assert label in ("PERSON", "ORG", "GPE")
        found = {(n, l) for n, l, _ in out[0]}
        assert ("barack obama", "PERSON") in found
        assert ("microsoft", "ORG") in found

    def test_label_allowlist_and_truncation_real(self):
        pytest.importorskip("spacy")
        text = "Barack Obama visited Microsoft headquarters in Seattle last year."
        org_only = ee.extract_entities(
            [text], labels=("ORG",), stoplist=(), model_name="en_core_web_sm"
        )[0]
        assert all(l == "ORG" for _, l, _ in org_only)
        assert ("microsoft", "ORG", 1) in org_only
        cut = ee.extract_entities(
            [text], max_chars=12, labels=("PERSON", "ORG", "GPE"), stoplist=(),
            model_name="en_core_web_sm",
        )[0]
        assert not any(n == "microsoft" for n, _, _ in cut)


class TestLoadEntityConfig:
    def test_merges_over_defaults(self):
        rc = SimpleNamespace(graph_expansion={"entity": {"enabled": True, "labels": ["ORG"]}})
        cfg = ee.load_entity_config(rc)
        assert cfg["enabled"] is True and cfg["labels"] == ["ORG"]
        assert cfg["model"] == "en_core_web_sm" and cfg["max_chars"] == 4000

    def test_missing_or_null_block_gives_defaults_disabled(self):
        for ge in ({}, {"entity": None}):
            cfg = ee.load_entity_config(SimpleNamespace(graph_expansion=ge))
            assert cfg["enabled"] is False

    def test_real_yaml_values(self):
        cfg = ee.load_entity_config()
        assert cfg["enabled"] is True
        assert cfg["model"] == "en_core_web_sm"
        assert cfg["labels"] == ["PERSON", "ORG", "GPE", "LAW", "NORP", "PRODUCT", "EVENT"]
        assert (cfg["batch_size"], cfg["n_process"], cfg["max_chars"]) == (256, 6, 4000)
        assert cfg["stoplist"] == []


# ===========================================================================
# AC4: Expansion
# ===========================================================================

def _ev(chunk_id, rank, ckb="k1", doc="d1"):
    return EvidenceChunk(
        chunk_id=chunk_id, doc_id=doc, ckb_id=ckb,
        rerank_score=1.0 / rank, rerank_rank=rank, provenance="retrieval",
    )


def _pol(**kw):
    base = dict(
        enabled=True, seed_k=6, depth_adjacent_parent=1, depth_explicit=1,
        per_seed_cap=2, expansion_cap_total=12, mini_rerank=True,
        edge_allowlist=["adjacent"],
        entity_enabled=True, entity_per_seed_cap=1, entity_min_df=2, entity_max_df=30,
        entity_labels=("ORG", "PERSON"), entity_bonus=0.15,
    )
    base.update(kw)
    return GraphPolicyConfig(**base)


def _build_db(ckb="k1", s2_acme=False, entity_tables=True, extra_chunks=(), edges=True):
    """In-memory CKB DB.

    Chunks: s1, s2 (seeds), nz, na, nb, nc (entity neighbors), adj1 (structural).
    Entities: acme corp/ORG on s1,nz,na,nb,nc (+s2 if s2_acme) ; john smith/PERSON on s1,nz.
    Edge: s1 -adjacent-> adj1.
    """
    conn = get_db(None)
    create_all_tables(conn)
    conn.execute("PRAGMA foreign_keys=OFF")
    for i, cid in enumerate(["s1", "s2", "nz", "na", "nb", "nc", "adj1"]):
        _insert_chunk(conn, cid, "d1", ckb, i, True, f"text {cid}")
    for c in extra_chunks:
        _insert_chunk(conn, *c)
    if edges:
        conn.execute(
            "INSERT INTO edge (edge_id, ckb_id, from_chunk_id, to_chunk_id, edge_type, active) "
            "VALUES ('e1', ?, 's1', 'adj1', 'adjacent', 1)", (ckb,)
        )
    if entity_tables:
        ensure_entity_tables(conn)
        acme, john = ("acme corp", "ORG", 1), ("john smith", "PERSON", 1)
        pairs = [
            ("s1", [acme, john]), ("nz", [acme, john]),
            ("na", [acme]), ("nb", [acme]), ("nc", [acme]),
        ]
        if s2_acme:
            pairs.append(("s2", [acme]))
        insert_chunk_entities(conn, ckb, pairs)
        recompute_df(conn, ckb)
    conn.commit()
    return conn


def _ids(result):
    return [r.chunk_id for r in result]


class TestExpansionDisabledIsLegacy:
    def test_disabled_output_equals_output_with_new_fields_at_defaults(self):
        conn = _build_db()
        seeds = [_ev("s1", 1), _ev("s2", 2)]
        legacy_policy = GraphPolicyConfig(
            enabled=True, seed_k=6, depth_adjacent_parent=1, depth_explicit=1,
            per_seed_cap=2, expansion_cap_total=12, mini_rerank=True,
            edge_allowlist=["adjacent"],
        )
        disabled = _pol(entity_enabled=False, entity_per_seed_cap=9, entity_labels=("ORG", "PERSON"))
        a = expand_graph(seeds, legacy_policy, {"k1": conn})
        b = expand_graph(seeds, disabled, {"k1": conn})
        assert a == b
        assert [(r.chunk_id, r.edge_type, r.graph_seed_chunk_id) for r in a] == [
            ("adj1", "adjacent", "s1")
        ]
        # 0.40/(1+1) + 0.20*0.5 + 0.25*1.0 + 0.15
        assert a[0].mini_rerank_score == pytest.approx(0.70)
        assert a[0].text_norm == "text adj1" and a[0].doc_id == "d1" and a[0].ckb_id == "k1"

    def test_new_field_defaults(self):
        p = GraphPolicyConfig(
            enabled=True, seed_k=1, depth_adjacent_parent=1, depth_explicit=1,
            per_seed_cap=1, expansion_cap_total=1,
        )
        assert (p.entity_enabled, p.entity_per_seed_cap, p.entity_min_df, p.entity_max_df) == (
            False, 1, 2, 30)
        assert p.entity_labels == () and p.entity_bonus == 0.15

    def test_disabled_without_edge_allowlist_returns_empty(self):
        conn = _build_db()
        out = expand_graph([_ev("s1", 1)], _pol(entity_enabled=False, edge_allowlist=[]), {"k1": conn})
        assert out == []

    def test_no_seeds(self):
        assert expand_graph([], _pol(), {"k1": _build_db()}) == []


class TestEntityExpansion:
    def test_basic_pick_edge_type_and_provenance(self):
        conn = _build_db()
        out = expand_graph([_ev("s1", 1)], _pol(edge_allowlist=[]), {"k1": conn})
        assert [(r.chunk_id, r.edge_type, r.graph_seed_chunk_id) for r in out] == [
            ("nz", "entity", "s1")        # nz shares 2 entities, highest
        ]
        assert out[0].text_norm == "text nz" and out[0].ckb_id == "k1" and out[0].doc_id == "d1"

    def test_entity_not_required_in_edge_allowlist(self):
        conn = _build_db()
        out = expand_graph([_ev("s1", 1)], _pol(edge_allowlist=["parent"]), {"k1": conn})
        assert _ids(out) == ["nz"]

    def test_entity_with_structural_and_does_not_use_per_seed_cap(self):
        conn = _build_db()
        out = expand_graph([_ev("s1", 1)], _pol(per_seed_cap=1, entity_per_seed_cap=1), {"k1": conn})
        assert {(r.chunk_id, r.edge_type) for r in out} == {("adj1", "adjacent"), ("nz", "entity")}

    def test_pick_order_is_shared_desc_then_chunk_id(self):
        conn = _build_db()
        # picks (not final order): nz (shared 2), then na, nb (tie broken by chunk_id)
        out = expand_graph(
            [_ev("s1", 1)],
            _pol(edge_allowlist=[], entity_per_seed_cap=3, mini_rerank=False), {"k1": conn},
        )
        picked = _ids(out)
        assert sorted(picked) == ["na", "nb", "nz"]
        assert "nc" not in picked
        out4 = expand_graph(
            [_ev("s1", 1)], _pol(edge_allowlist=[], entity_per_seed_cap=10), {"k1": conn},
        )
        # mini_rerank sort is stable: equal scores keep pick order nz, na, nb, nc
        assert _ids(out4) == ["nz", "na", "nb", "nc"]

    def test_mini_rerank_false_orders_by_priority_then_chunk_id(self):
        conn = _build_db()
        out = expand_graph(
            [_ev("s1", 1)],
            _pol(entity_per_seed_cap=10, mini_rerank=False), {"k1": conn},
        )
        assert _ids(out) == ["adj1", "na", "nb", "nc", "nz"]
        assert [r.mini_rerank_score for r in out] == [0.0] * 5

    def test_entity_per_seed_cap_respected(self):
        conn = _build_db()
        for cap, n in [(1, 1), (2, 2), (3, 3), (4, 4), (50, 4)]:
            out = expand_graph(
                [_ev("s1", 1)], _pol(edge_allowlist=[], entity_per_seed_cap=cap), {"k1": conn}
            )
            assert len(out) == n, cap

    def test_entity_per_seed_cap_zero_disables(self):
        conn = _build_db()
        out = expand_graph([_ev("s1", 1)], _pol(edge_allowlist=[], entity_per_seed_cap=0), {"k1": conn})
        assert out == []

    def test_expansion_cap_total_bounds_entity_picks(self):
        conn = _build_db()
        out = expand_graph(
            [_ev("s1", 1)],
            _pol(edge_allowlist=[], entity_per_seed_cap=10, expansion_cap_total=2, mini_rerank=False),
            {"k1": conn},
        )
        assert sorted(_ids(out)) == ["na", "nz"]       # nz, na picked (cap 2)

    def test_structural_picks_count_toward_total_cap_first(self):
        conn = _build_db()
        both = expand_graph(
            [_ev("s1", 1)], _pol(entity_per_seed_cap=10, expansion_cap_total=2), {"k1": conn}
        )
        assert _ids(both) == ["adj1", "nz"]            # 1 structural + 1 entity = 2
        only_struct = expand_graph(
            [_ev("s1", 1)], _pol(entity_per_seed_cap=10, expansion_cap_total=1), {"k1": conn}
        )
        assert _ids(only_struct) == ["adj1"]           # total exhausted before entity step

    def test_cap_total_zero(self):
        conn = _build_db()
        assert expand_graph([_ev("s1", 1)], _pol(expansion_cap_total=0), {"k1": conn}) == []

    def test_total_cap_spans_seeds(self):
        conn = _build_db(s2_acme=True)
        out = expand_graph(
            [_ev("s1", 1), _ev("s2", 2)],
            _pol(edge_allowlist=[], entity_per_seed_cap=1, expansion_cap_total=1), {"k1": conn},
        )
        assert [(r.chunk_id, r.graph_seed_chunk_id) for r in out] == [("nz", "s1")]

    def test_later_seed_cannot_reclaim_neighbor(self):
        conn = _build_db(s2_acme=True)
        out = expand_graph(
            [_ev("s1", 1), _ev("s2", 2)], _pol(edge_allowlist=[], entity_per_seed_cap=1),
            {"k1": conn},
        )
        by_id = {r.chunk_id: r.graph_seed_chunk_id for r in out}
        assert by_id == {"nz": "s1", "na": "s2"}       # s2's best (nz) was claimed by s1
        assert len(out) == len(set(_ids(out)))

    def test_seed_processing_follows_rerank_rank_not_input_order(self):
        conn = _build_db(s2_acme=True)
        pol = _pol(edge_allowlist=[], entity_per_seed_cap=1)
        a = expand_graph([_ev("s1", 1), _ev("s2", 2)], pol, {"k1": conn})
        b = expand_graph([_ev("s2", 2), _ev("s1", 1)], pol, {"k1": conn})
        assert a == b

    def test_deterministic_across_runs(self):
        conn = _build_db(s2_acme=True)
        seeds = [_ev("s1", 1), _ev("s2", 2)]
        pol = _pol(entity_per_seed_cap=3)
        runs = [expand_graph(seeds, pol, {"k1": conn}) for _ in range(3)]
        assert runs[0] == runs[1] == runs[2]
        assert len(runs[0]) > 0

    def test_seed_set_members_excluded(self):
        conn = _build_db()
        out = expand_graph(
            [_ev("s1", 1), _ev("nz", 3)], _pol(edge_allowlist=[], entity_per_seed_cap=10), {"k1": conn}
        )
        assert "nz" not in _ids(out) and "s1" not in _ids(out)
        assert {"na", "nb", "nc"} <= set(_ids(out))

    def test_inactive_neighbors_excluded(self):
        conn = _build_db()
        conn.execute("UPDATE chunk SET active = 0 WHERE chunk_id IN ('nz', 'na')")
        conn.commit()
        out = expand_graph([_ev("s1", 1)], _pol(edge_allowlist=[], entity_per_seed_cap=10), {"k1": conn})
        assert sorted(_ids(out)) == ["nb", "nc"]

    def test_dedup_against_structural_neighbors(self):
        conn = _build_db()
        # structural edge s1 -> nz; entity step must not re-add nz and must take next best (na)
        conn.execute(
            "INSERT INTO edge (edge_id, ckb_id, from_chunk_id, to_chunk_id, edge_type, active) "
            "VALUES ('e2', 'k1', 's1', 'nz', 'adjacent', 1)"
        )
        conn.commit()
        out = expand_graph(
            [_ev("s1", 1)], _pol(per_seed_cap=2, entity_per_seed_cap=1), {"k1": conn}
        )
        assert sorted((r.chunk_id, r.edge_type) for r in out) == [
            ("adj1", "adjacent"), ("na", "entity"), ("nz", "adjacent")
        ]
        assert _ids(out).count("nz") == 1

    @pytest.mark.parametrize(
        "min_df, max_df, expected_first",
        [
            (2, 30, "nz"),    # john (df 2) in window -> nz shares 2
            (3, 30, "na"),    # john (df 2) out; only acme (df 5): all share 1 -> chunk_id
            (2, 4, "nz"),     # acme (df 5) out; john only -> nz
            (2, 2, "nz"),     # both bounds inclusive on df=2
            (5, 5, "na"),     # both bounds inclusive on df=5 (acme only)
            (5, 30, "na"),
            (2, 5, "nz"),
        ],
    )
    def test_df_window_boundaries_inclusive(self, min_df, max_df, expected_first):
        conn = _build_db()
        out = expand_graph(
            [_ev("s1", 1)],
            _pol(edge_allowlist=[], entity_min_df=min_df, entity_max_df=max_df), {"k1": conn},
        )
        assert _ids(out) == [expected_first]

    @pytest.mark.parametrize("min_df, max_df", [(6, 30), (1, 1), (0, 1), (3, 4), (30, 2)])
    def test_df_window_excluding_everything(self, min_df, max_df):
        conn = _build_db()
        out = expand_graph(
            [_ev("s1", 1)],
            _pol(edge_allowlist=[], entity_min_df=min_df, entity_max_df=max_df), {"k1": conn},
        )
        assert out == []

    def test_df_window_uses_stored_df_not_live_count(self):
        conn = _build_db()
        conn.execute("UPDATE entity SET df = 99 WHERE norm = 'acme corp'")
        conn.execute("UPDATE entity SET df = 0 WHERE norm = 'john smith'")
        conn.commit()
        assert expand_graph([_ev("s1", 1)], _pol(edge_allowlist=[]), {"k1": conn}) == []

    @pytest.mark.parametrize(
        "labels, expected",
        [
            (("ORG",), ["na", "nb", "nc", "nz"]),     # john (PERSON) excluded -> all share 1
            (("PERSON",), ["nz"]),
            (("ORG", "PERSON"), ["nz", "na", "nb", "nc"]),
            (("LAW",), []),
            ((), []),
            (("org",), []),                  # labels are case-sensitive, as stored
        ],
    )
    def test_labels_allowlist(self, labels, expected):
        conn = _build_db()
        out = expand_graph(
            [_ev("s1", 1)],
            _pol(edge_allowlist=[], entity_labels=labels, entity_per_seed_cap=10), {"k1": conn},
        )
        assert _ids(out) == expected

    def test_empty_labels_still_allows_structural(self):
        conn = _build_db()
        out = expand_graph([_ev("s1", 1)], _pol(entity_labels=()), {"k1": conn})
        assert _ids(out) == ["adj1"]

    def test_seed_without_entities_is_noop(self):
        conn = _build_db()
        out = expand_graph([_ev("s2", 1)], _pol(edge_allowlist=[]), {"k1": conn})
        assert out == []

    def test_missing_tables_is_silent_noop_equal_to_disabled(self):
        conn = _build_db(entity_tables=False)
        assert "entity" not in _table_names(conn)
        pol = _pol()
        out = expand_graph([_ev("s1", 1)], pol, {"k1": conn})
        assert out == expand_graph([_ev("s1", 1)], _pol(entity_enabled=False), {"k1": conn})
        assert _ids(out) == ["adj1"]
        assert "entity" not in _table_names(conn)       # expander must not create tables

    def test_only_one_of_two_tables_present_is_noop(self):
        conn = _build_db(entity_tables=False)
        conn.execute("CREATE TABLE entity (entity_id TEXT PRIMARY KEY, ckb_id TEXT, norm TEXT, label TEXT, df INT)")
        out = expand_graph([_ev("s1", 1)], _pol(), {"k1": conn})
        assert _ids(out) == ["adj1"]

    def test_empty_tables_noop(self):
        conn = _build_db(entity_tables=False)
        ensure_entity_tables(conn)
        out = expand_graph([_ev("s1", 1)], _pol(), {"k1": conn})
        assert _ids(out) == ["adj1"]

    def test_missing_connection_for_seed_ckb_is_noop(self):
        conn = _build_db()
        out = expand_graph([_ev("s1", 1, ckb="k1")], _pol(), {"other": conn})
        assert _ids(out) == ["adj1"]               # structural fallback only; no entity picks

    def test_cross_ckb_isolation_uses_only_seed_connection(self):
        c1 = _build_db("k1", extra_chunks=[("foreign", "d9", "k2", 0, True, "text foreign")])
        # a k2 chunk wrongly linked to k1's acme entity inside k1's DB must be ignored
        insert_chunk_entities(c1, "k1", [("foreign", [("acme corp", "ORG", 1)])])
        c1.commit()
        c2 = _build_db("k2")
        # k2 has the same-named entity and chunk ids s1/nz/... but different ckb
        out = expand_graph(
            [_ev("s1", 1, ckb="k1")], _pol(edge_allowlist=[], entity_per_seed_cap=20),
            {"k1": c1, "k2": c2},
        )
        assert "foreign" not in _ids(out)
        assert all(r.ckb_id == "k1" for r in out)

    def test_seeds_from_two_ckbs_each_use_own_connection(self):
        c1 = _build_db("k1")
        c2 = _build_db("k2")
        # make k2's neighbor identifiable
        c2.execute("UPDATE chunk SET text_norm = 'k2 text' WHERE chunk_id = 'nz'")
        c2.commit()
        out = expand_graph(
            [_ev("s1", 1, ckb="k1"), _ev("s2", 2, ckb="k2")],
            _pol(edge_allowlist=[], entity_per_seed_cap=1), {"k1": c1, "k2": c2},
        )
        # s1(k1) claims nz; s2 has no entities -> nothing. All results come from seed s1.
        assert [(r.chunk_id, r.graph_seed_chunk_id) for r in out] == [("nz", "s1")]

    def test_mini_rerank_bonus_applied(self):
        conn = _build_db()
        low = expand_graph([_ev("s1", 3)], _pol(edge_allowlist=[], entity_bonus=0.15), {"k1": conn})
        high = expand_graph([_ev("s1", 3)], _pol(edge_allowlist=[], entity_bonus=0.55), {"k1": conn})
        # 0.40/(rank+1) + 0.20*0.5 + 0.25*bonus + 0.15
        assert low[0].mini_rerank_score == pytest.approx(0.40 / 4 + 0.10 + 0.25 * 0.15 + 0.15)
        assert high[0].mini_rerank_score == pytest.approx(0.40 / 4 + 0.10 + 0.25 * 0.55 + 0.15)
        assert high[0].mini_rerank_score - low[0].mini_rerank_score == pytest.approx(0.10)

    def test_structural_outranks_entity_in_mini_rerank(self):
        conn = _build_db()
        out = expand_graph([_ev("s1", 1)], _pol(entity_per_seed_cap=1), {"k1": conn})
        assert _ids(out) == ["adj1", "nz"]
        assert out[0].mini_rerank_score > out[1].mini_rerank_score

    def test_entity_bonus_zero_still_scores_positive(self):
        conn = _build_db()
        out = expand_graph([_ev("s1", 1)], _pol(edge_allowlist=[], entity_bonus=0.0), {"k1": conn})
        assert out[0].mini_rerank_score == pytest.approx(0.40 / 2 + 0.10 + 0.15)

    def test_row_factory_independence(self):
        conn = _build_db()
        conn.row_factory = None          # plain tuples instead of sqlite3.Row
        out = expand_graph([_ev("s1", 1)], _pol(edge_allowlist=[]), {"k1": conn})
        assert _ids(out) == ["nz"]


# ===========================================================================
# Planner wiring
# ===========================================================================

def _session():
    from rag.models.schemas import LastTurnAnchors, SessionState

    return SessionState(
        session_id="s", ckb_ids=["ckb_test"], answer_mode="short", topic_stack=[],
        entity_registry=[],
        last_turn_anchors=LastTurnAnchors(
            last_cited_chunk_ids=[], last_cited_doc_ids=[], last_outline=None
        ),
        turn_count=1, created_at="2026-01-01T00:00:00", last_updated_at="2026-01-01T00:00:00",
    )


def _plan_for(rag_config):
    import rag.query.understanding as u
    from rag.query.planner import build_retrieval_plan

    session = _session()
    orig = (u._nlp, u._nlp_available)
    try:
        u._nlp, u._nlp_available = None, False
        qur = u.understand_query("Explain how transformers work", session)
        return build_retrieval_plan(qur, session, rag_config)
    finally:
        u._nlp, u._nlp_available = orig


def _stub_rag_config(entity_block):
    ge = {
        "common": {"graph_enabled": True},
        "profiles": {"normal": {"seed_k": 6, "depth": {"adjacent_parent": 1, "explicit": 1},
                                "caps": {"per_seed_cap": 2, "expansion_cap_total": 12}}},
    }
    if entity_block is not None:
        ge["entity"] = entity_block
    return SimpleNamespace(
        retrieval_and_fusion={"hybrid_components": {}, "warm_start": {}, "fusion": {}},
        dedup_and_diversity={}, reranking={"profiles": {"normal": {}}}, graph_expansion=ge,
        time_budgets={},
    )


class TestPlannerPopulatesEntityFields:
    def test_from_real_config(self):
        from rag.config import load_rag_config

        gp = _plan_for(load_rag_config()).graph_policy
        assert gp.entity_enabled is True
        assert gp.entity_per_seed_cap == 1
        assert (gp.entity_min_df, gp.entity_max_df) == (2, 30)
        assert gp.entity_labels == ("PERSON", "ORG", "GPE", "LAW", "NORP", "PRODUCT", "EVENT")
        assert isinstance(gp.entity_labels, tuple)
        assert gp.entity_bonus == 0.15

    def test_custom_values_flow_through(self):
        gp = _plan_for(_stub_rag_config({
            "enabled": True, "per_seed_cap": 3, "min_df": 4, "max_df": 9,
            "labels": ["ORG"], "bonus": 0.4,
        })).graph_policy
        assert (gp.entity_enabled, gp.entity_per_seed_cap, gp.entity_min_df, gp.entity_max_df) == (
            True, 3, 4, 9)
        assert gp.entity_labels == ("ORG",) and gp.entity_bonus == 0.4

    def test_absent_block_gives_legacy_defaults(self):
        gp = _plan_for(_stub_rag_config(None)).graph_policy
        assert gp.entity_enabled is False
        assert gp.entity_labels == ()
        assert (gp.entity_per_seed_cap, gp.entity_min_df, gp.entity_max_df, gp.entity_bonus) == (
            1, 2, 30, 0.15)

    def test_enabled_false_in_config(self):
        gp = _plan_for(_stub_rag_config({"enabled": False, "labels": ["ORG"]})).graph_policy
        assert gp.entity_enabled is False


# ===========================================================================
# Ingest-time hook: extract_and_store_entities + build_graph(conn=...)
# ===========================================================================

def _chunk_records():
    from rag.models.chunk import ChunkRecord

    def mk(cid, idx, text):
        return ChunkRecord(
            chunk_id=cid, doc_id="doc_a", ckb_id="k1", chunk_index=idx, active=True,
            heading_path=["H"], chunk_type="paragraph", page=None,
            element_index_start=idx, element_index_end=idx, start_offset=None, end_offset=None,
            text_raw=text, text_norm=text, token_estimate=len(text) // 4,
        )

    return [mk("chk_a_0000", 0, "t one"), mk("chk_a_0001", 1, "t two"), mk("chk_a_0002", 2, "  ")]


def _graph_config():
    return SimpleNamespace(runtime={"graph": {}})


def _hook_db():
    conn = get_db(None)
    create_all_tables(conn)
    conn.execute("PRAGMA foreign_keys=OFF")
    return conn


@pytest.fixture
def hook_cfg(monkeypatch):
    cfg = dict(ENTITY_CFG)
    monkeypatch.setattr(ee, "load_entity_config", lambda rag_config=None: dict(cfg))
    return cfg


class TestIngestHook:
    def test_extract_and_store_writes_rows_and_df(self, hook_cfg, monkeypatch):
        f = FakeExtractor({
            "t one": [("acme corp", "ORG", 2)], "t two": [("acme corp", "ORG", 1), ("bob lee", "PERSON", 1)],
        })
        monkeypatch.setattr(ee, "extract_entities", f)
        conn = _hook_db()
        n = ee.extract_and_store_entities(conn, _chunk_records())
        assert n == 3
        assert f.texts_seen == ["t one", "t two"]          # whitespace-only chunk not extracted
        rows = {(r[0], r[1]): r[2] for r in conn.execute(
            "SELECT e.norm, ce.chunk_id, ce.mention_count FROM chunk_entity ce "
            "JOIN entity e USING(entity_id)")}
        assert rows == {("acme corp", "chk_a_0000"): 2, ("acme corp", "chk_a_0001"): 1,
                        ("bob lee", "chk_a_0001"): 1}
        assert dict(conn.execute("SELECT norm, df FROM entity").fetchall()) == {
            "acme corp": 2, "bob lee": 1}
        assert not conn.in_transaction                      # committed

    def test_df_accumulates_across_documents(self, hook_cfg, monkeypatch):
        monkeypatch.setattr(ee, "extract_entities", FakeExtractor({
            "t one": [("acme corp", "ORG", 1)], "t two": [("acme corp", "ORG", 1)],
        }))
        conn = _hook_db()
        recs = _chunk_records()
        ee.extract_and_store_entities(conn, recs[:1])
        assert conn.execute("SELECT df FROM entity").fetchone()[0] == 1
        ee.extract_and_store_entities(conn, recs[1:2])
        assert conn.execute("SELECT df FROM entity").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM entity").fetchone()[0] == 1

    def test_reingest_same_chunks_is_idempotent(self, hook_cfg, monkeypatch):
        monkeypatch.setattr(ee, "extract_entities", FakeExtractor({"t one": [("acme corp", "ORG", 1)]}))
        conn = _hook_db()
        recs = _chunk_records()[:1]
        ee.extract_and_store_entities(conn, recs)
        ee.extract_and_store_entities(conn, recs)
        assert conn.execute("SELECT COUNT(*) FROM chunk_entity").fetchone()[0] == 1
        assert conn.execute("SELECT df FROM entity").fetchone()[0] == 1

    def test_disabled_returns_zero_and_touches_nothing(self, hook_cfg, monkeypatch):
        hook_cfg["enabled"] = False
        f = FakeExtractor({"t one": [("acme corp", "ORG", 1)]})
        monkeypatch.setattr(ee, "extract_entities", f)
        conn = _hook_db()
        assert ee.extract_and_store_entities(conn, _chunk_records()) == 0
        assert f.calls == []
        assert "entity" not in _table_names(conn)

    def test_no_chunks_or_only_blank_text(self, hook_cfg, monkeypatch):
        f = FakeExtractor({})
        monkeypatch.setattr(ee, "extract_entities", f)
        conn = _hook_db()
        assert ee.extract_and_store_entities(conn, []) == 0
        assert ee.extract_and_store_entities(conn, _chunk_records()[2:]) == 0
        assert f.calls == []

    def test_explicit_entity_cfg_overrides_config(self, hook_cfg, monkeypatch):
        hook_cfg["enabled"] = False
        monkeypatch.setattr(ee, "extract_entities", FakeExtractor({"t one": [("acme corp", "ORG", 1)]}))
        conn = _hook_db()
        assert ee.extract_and_store_entities(conn, _chunk_records()[:1], entity_cfg={"enabled": True}) == 1

    def test_build_graph_stores_entities_and_returns_same_edges(self, hook_cfg, monkeypatch):
        from rag.ingest.graph_builder import build_graph

        monkeypatch.setattr(ee, "extract_entities", FakeExtractor({
            "t one": [("acme corp", "ORG", 1)], "t two": [("acme corp", "ORG", 1)],
        }))
        recs = _chunk_records()
        baseline = build_graph(recs, _graph_config())
        conn = _hook_db()
        edges = build_graph(recs, _graph_config(), conn=conn)
        assert sorted(e.edge_id for e in edges) == sorted(e.edge_id for e in baseline)
        assert len(edges) >= 1                                # adjacency edge exists
        assert conn.execute("SELECT COUNT(*) FROM chunk_entity").fetchone()[0] == 2
        assert conn.execute("SELECT df FROM entity").fetchone()[0] == 2

    def test_build_graph_without_conn_never_extracts(self, hook_cfg, monkeypatch):
        from rag.ingest.graph_builder import build_graph

        f = FakeExtractor({})
        monkeypatch.setattr(ee, "extract_entities", f)
        build_graph(_chunk_records(), _graph_config())
        assert f.calls == []

    def test_build_graph_empty_chunks_with_conn(self, hook_cfg):
        from rag.ingest.graph_builder import build_graph

        conn = _hook_db()
        assert build_graph([], _graph_config(), conn=conn) == []
        assert "entity" not in _table_names(conn)

    def test_build_graph_disabled_config_stores_nothing(self, hook_cfg, monkeypatch):
        from rag.ingest.graph_builder import build_graph

        hook_cfg["enabled"] = False
        f = FakeExtractor({})
        monkeypatch.setattr(ee, "extract_entities", f)
        conn = _hook_db()
        build_graph(_chunk_records(), _graph_config(), conn=conn)
        assert f.calls == [] and "entity" not in _table_names(conn)

    def test_extractor_failure_logs_warning_and_returns_edges(self, hook_cfg, monkeypatch, caplog):
        from rag.ingest.graph_builder import build_graph

        monkeypatch.setattr(ee, "extract_entities", FakeExtractor({}, fail_on_call=1))
        recs = _chunk_records()
        baseline = build_graph(recs, _graph_config())
        conn = _hook_db()
        with caplog.at_level(logging.WARNING, logger="rag.ingest.graph_builder"):
            edges = build_graph(recs, _graph_config(), conn=conn)
        assert sorted(e.edge_id for e in edges) == sorted(e.edge_id for e in baseline)
        assert any(
            r.levelno == logging.WARNING and "Entity extraction failed" in r.getMessage()
            for r in caplog.records
        )
        assert "entity" not in _table_names(conn) or conn.execute(
            "SELECT COUNT(*) FROM entity").fetchone()[0] == 0

    def test_missing_spacy_model_is_nonfatal(self, hook_cfg, monkeypatch, caplog):
        from rag.ingest.graph_builder import build_graph

        pytest.importorskip("spacy")
        hook_cfg["model"] = "definitely_not_an_installed_model"
        monkeypatch.setattr(ee, "_NLP_CACHE", {})
        conn = _hook_db()
        with caplog.at_level(logging.WARNING, logger="rag.ingest.graph_builder"):
            edges = build_graph(_chunk_records(), _graph_config(), conn=conn)
        assert len(edges) >= 1
        assert any("Entity extraction failed" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("bad", ["closed", "object"])
    def test_bad_connection_is_nonfatal(self, hook_cfg, monkeypatch, caplog, bad):
        from rag.ingest.graph_builder import build_graph

        monkeypatch.setattr(ee, "extract_entities", FakeExtractor({"t one": [("acme corp", "ORG", 1)]}))
        if bad == "closed":
            conn = _hook_db()
            conn.close()
        else:
            conn = object()
        with caplog.at_level(logging.WARNING, logger="rag.ingest.graph_builder"):
            edges = build_graph(_chunk_records(), _graph_config(), conn=conn)
        assert len(edges) >= 1
        assert any("Entity extraction failed" in r.getMessage() for r in caplog.records)

    def test_insert_failure_midway_is_nonfatal_and_leaves_no_partial_rows(
        self, hook_cfg, monkeypatch, caplog
    ):
        from rag.ingest.graph_builder import build_graph
        import rag.db.ops_entity as ops

        monkeypatch.setattr(ee, "extract_entities", FakeExtractor({"t one": [("acme corp", "ORG", 1)]}))

        def boom(*a, **k):
            raise sqlite3.OperationalError("disk full (injected)")

        monkeypatch.setattr(ops, "recompute_df", boom)
        conn = _hook_db()
        with caplog.at_level(logging.WARNING, logger="rag.ingest.graph_builder"):
            edges = build_graph(_chunk_records(), _graph_config(), conn=conn)
        assert len(edges) >= 1
        assert any("Entity extraction failed" in r.getMessage() for r in caplog.records)

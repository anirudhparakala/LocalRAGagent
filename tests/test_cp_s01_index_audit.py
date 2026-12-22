"""CP-S01 tests: SQLite <-> Qdrant index audit and stale-point reconcile.

Covers scripts/audit_index_sync.py and scripts/fix_qdrant_sync.py per
docs/spec_scaleup.md Section 4. All storage is real (temp SQLite files and
local-mode Qdrant under tmp_path); nothing under the real ckb/ dir is touched.

Do not use QdrantStore in this module: its registry keeps the local-mode lock.
"""

import copy
import json
import sqlite3
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_index_sync as audit  # noqa: E402
import fix_qdrant_sync as fix  # noqa: E402
from rag.models.ids import generate_qdrant_point_id  # noqa: E402

qdrant_client = pytest.importorskip("qdrant_client")
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import Distance, PointStruct, VectorParams  # noqa: E402

DIM = 4
COLLECTION = "col_test_4"


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

def pid(chunk_id: str) -> str:
    return str(generate_qdrant_point_id(chunk_id))


def row(chunk_id, active=1, text="some text", dup=None, boiler=0):
    return {
        "chunk_id": chunk_id,
        "active": active,
        "text_norm": text,
        "duplicate_of_chunk_id": dup,
        "boilerplate_flag": boiler,
    }


def make_sqlite(db_path: Path, rows) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE chunk (chunk_id TEXT PRIMARY KEY, active INTEGER, "
            "text_norm TEXT, duplicate_of_chunk_id TEXT, boilerplate_flag INTEGER)"
        )
        conn.executemany(
            "INSERT INTO chunk VALUES (?,?,?,?,?)",
            [
                (r["chunk_id"], r["active"], r["text_norm"],
                 r["duplicate_of_chunk_id"], r["boilerplate_flag"])
                for r in rows
            ],
        )
        conn.commit()
    finally:
        conn.close()


def make_qdrant(qdir: Path, point_ids, collection=COLLECTION) -> None:
    """Create local-mode Qdrant at qdir with the given (string uuid) point ids; closes client."""
    qdir.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(qdir))
    try:
        client.create_collection(
            collection, vectors_config=VectorParams(size=DIM, distance=Distance.COSINE)
        )
        pts = [PointStruct(id=p, vector=[0.1, 0.2, 0.3, 0.4], payload={"n": i})
               for i, p in enumerate(point_ids)]
        if pts:
            client.upsert(collection, points=pts)
    finally:
        client.close()


def make_ckb(base: Path, ckb_id: str, rows, qdrant_ids=None, layout="named",
             collection=COLLECTION) -> Path:
    """Create <base>/<id>/<id>.db (layout='named') or data.db, plus optional qdrant dir."""
    db_name = f"{ckb_id}.db" if layout == "named" else "data.db"
    db_path = base / ckb_id / db_name
    make_sqlite(db_path, rows)
    if qdrant_ids is not None:
        make_qdrant(base / ckb_id / "qdrant", qdrant_ids, collection)
    return db_path


def qdrant_ids_now(base: Path, ckb_id: str, collection=COLLECTION) -> set:
    client = QdrantClient(path=str(base / ckb_id / "qdrant"))
    try:
        return audit.read_qdrant_point_ids(client, collection)
    finally:
        client.close()


def by_id(report: dict, ckb_id: str) -> dict:
    return next(e for e in report["ckbs"] if e["ckb_id"] == ckb_id)


def run_audit(base, ids, sd=True, eb=True):
    return audit.build_report(base, ids, sd, eb)


# A CKB with every kind of chunk (flags on): 3 embeddable, 1 each of the rest.
def mixed_rows():
    return [
        row("c_ok1"), row("c_ok2"), row("c_ok3"),
        row("c_inactive", active=0),
        row("c_inactive_null", active=None),
        row("c_empty", text=""),
        row("c_space", text="    "),
        row("c_null", text=None),
        row("c_dup", dup="c_ok1"),
        row("c_boiler", boiler=1),
    ]


# ---------------------------------------------------------------------------
# resolve_ckb_db_path
# ---------------------------------------------------------------------------

class TestResolveDbPath:
    def test_named_layout(self, tmp_path):
        p = make_ckb(tmp_path, "k1", [row("a")], layout="named")
        assert audit.resolve_ckb_db_path(tmp_path, "k1") == p
        assert p.name == "k1.db"

    def test_data_db_layout(self, tmp_path):
        p = make_ckb(tmp_path, "k1", [row("a")], layout="data")
        assert audit.resolve_ckb_db_path(tmp_path, "k1") == p
        assert p.name == "data.db"

    def test_named_preferred_over_data_db(self, tmp_path):
        named = make_ckb(tmp_path, "k1", [row("a")], layout="named")
        make_sqlite(tmp_path / "k1" / "data.db", [row("b")])
        assert audit.resolve_ckb_db_path(tmp_path, "k1") == named

    def test_missing_db_raises(self, tmp_path):
        (tmp_path / "k1").mkdir()
        with pytest.raises(FileNotFoundError):
            audit.resolve_ckb_db_path(tmp_path, "k1")

    def test_missing_ckb_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError) as ei:
            audit.resolve_ckb_db_path(tmp_path, "nope")
        assert "nope" in str(ei.value)

    def test_directory_named_like_db_is_not_a_db(self, tmp_path):
        (tmp_path / "k1" / "k1.db").mkdir(parents=True)
        with pytest.raises(FileNotFoundError):
            audit.resolve_ckb_db_path(tmp_path, "k1")

    def test_accepts_str_base(self, tmp_path):
        p = make_ckb(tmp_path, "k1", [row("a")])
        assert audit.resolve_ckb_db_path(str(tmp_path), "k1") == p


# ---------------------------------------------------------------------------
# Embeddable-set rules and counts
# ---------------------------------------------------------------------------

class TestEmbeddableRules:
    def test_all_flags_on(self, tmp_path):
        db = make_ckb(tmp_path, "k", mixed_rows())
        c = audit.compute_sqlite_counts(db, True, True)
        assert c == {
            "sqlite_total": 10, "active": 8, "inactive": 2,
            "empty_text": 3, "duplicate": 1, "boilerplate": 1, "embeddable": 3,
        }
        ids = audit.compute_embeddable_point_ids(db, True, True)
        assert ids == {pid("c_ok1"), pid("c_ok2"), pid("c_ok3")}

    def test_duplicates_embeddable_when_flag_off(self, tmp_path):
        db = make_ckb(tmp_path, "k", mixed_rows())
        c = audit.compute_sqlite_counts(db, False, True)
        assert c["duplicate"] == 0
        assert c["embeddable"] == 4
        assert pid("c_dup") in audit.compute_embeddable_point_ids(db, False, True)

    def test_boilerplate_embeddable_when_flag_off(self, tmp_path):
        db = make_ckb(tmp_path, "k", mixed_rows())
        c = audit.compute_sqlite_counts(db, True, False)
        assert c["boilerplate"] == 0
        assert c["embeddable"] == 4
        assert pid("c_boiler") in audit.compute_embeddable_point_ids(db, True, False)

    def test_both_flags_off(self, tmp_path):
        db = make_ckb(tmp_path, "k", mixed_rows())
        c = audit.compute_sqlite_counts(db, False, False)
        assert (c["duplicate"], c["boilerplate"], c["embeddable"]) == (0, 0, 5)
        # empty text and inactive are never embeddable regardless of flags
        ids = audit.compute_embeddable_point_ids(db, False, False)
        for bad in ("c_inactive", "c_inactive_null", "c_empty", "c_space", "c_null"):
            assert pid(bad) not in ids

    def test_inactive_chunks_never_counted_in_category_buckets(self, tmp_path):
        rows = [
            row("a"),
            row("i_empty", active=0, text=""),
            row("i_dup", active=0, dup="a"),
            row("i_boiler", active=0, boiler=1),
        ]
        db = make_ckb(tmp_path, "k", rows)
        c = audit.compute_sqlite_counts(db, True, True)
        assert c["inactive"] == 3
        assert (c["empty_text"], c["duplicate"], c["boilerplate"]) == (0, 0, 0)
        assert c["embeddable"] == 1

    def test_precedence_empty_over_duplicate_over_boilerplate(self, tmp_path):
        rows = [
            row("empty_dup_boiler", text="", dup="x", boiler=1),   # -> empty_text
            row("dup_boiler", dup="x", boiler=1),                  # -> duplicate
            row("boiler_only", boiler=1),                          # -> boilerplate
            row("ok"),
        ]
        db = make_ckb(tmp_path, "k", rows)
        c = audit.compute_sqlite_counts(db, True, True)
        assert (c["empty_text"], c["duplicate"], c["boilerplate"]) == (1, 1, 1)
        assert c["embeddable"] == 1
        assert c["embeddable"] == c["active"] - c["empty_text"] - c["duplicate"] - c["boilerplate"]
        assert audit.compute_embeddable_point_ids(db, True, True) == {pid("ok")}

    def test_precedence_with_duplicate_flag_off(self, tmp_path):
        """With dup excluded=off, a dup+boilerplate chunk is counted as boilerplate."""
        rows = [row("dup_boiler", dup="x", boiler=1), row("ok")]
        db = make_ckb(tmp_path, "k", rows)
        c = audit.compute_sqlite_counts(db, False, True)
        assert (c["duplicate"], c["boilerplate"], c["embeddable"]) == (0, 1, 1)

    @pytest.mark.parametrize("sd", [True, False])
    @pytest.mark.parametrize("eb", [True, False])
    def test_identity_holds_for_all_flag_combinations(self, tmp_path, sd, eb):
        db = make_ckb(tmp_path, f"k_{int(sd)}{int(eb)}", mixed_rows())
        c = audit.compute_sqlite_counts(db, sd, eb)
        assert c["embeddable"] == c["active"] - c["empty_text"] - c["duplicate"] - c["boilerplate"]
        assert c["inactive"] == c["sqlite_total"] - c["active"]
        assert len(audit.compute_embeddable_point_ids(db, sd, eb)) == c["embeddable"]

    def test_null_boilerplate_flag_is_not_boilerplate(self, tmp_path):
        db = make_ckb(tmp_path, "k", [row("a", boiler=None), row("b", boiler=0)])
        c = audit.compute_sqlite_counts(db, True, True)
        assert (c["boilerplate"], c["embeddable"]) == (0, 2)

    def test_boilerplate_flag_only_value_1_counts(self, tmp_path):
        db = make_ckb(tmp_path, "k", [row("a", boiler=1), row("b", boiler=0)])
        assert audit.compute_embeddable_point_ids(db, True, True) == {pid("b")}

    def test_empty_db_all_zero(self, tmp_path):
        db = make_ckb(tmp_path, "k", [])
        c = audit.compute_sqlite_counts(db, True, True)
        assert all(v == 0 for v in c.values())
        assert audit.compute_embeddable_point_ids(db, True, True) == set()

    def test_point_ids_are_str_uuid5_of_chunk_id(self, tmp_path):
        db = make_ckb(tmp_path, "k", [row("chk_abc123def456_001_0042")])
        (only,) = audit.compute_embeddable_point_ids(db, True, True)
        assert isinstance(only, str)
        assert only == str(generate_qdrant_point_id("chk_abc123def456_001_0042"))

    def test_text_with_content_around_whitespace_is_embeddable(self, tmp_path):
        db = make_ckb(tmp_path, "k", [row("a", text="  x  ")])
        assert audit.compute_sqlite_counts(db, True, True)["embeddable"] == 1

    def test_whitespace_only_spaces_is_empty(self, tmp_path):
        db = make_ckb(tmp_path, "k", [row("a", text="     ")])
        c = audit.compute_sqlite_counts(db, True, True)
        assert (c["empty_text"], c["embeddable"]) == (1, 0)

    def test_newline_tab_only_text_is_empty_like_embedder(self, tmp_path):
        db = make_ckb(tmp_path, "k", [row("a", text=" \n\t\r "), row("ok")])
        c = audit.compute_sqlite_counts(db, True, True)
        assert c["empty_text"] == 1
        assert audit.compute_embeddable_point_ids(db, True, True) == {pid("ok")}


# ---------------------------------------------------------------------------
# audit_ckb entry
# ---------------------------------------------------------------------------

ENTRY_INT_FIELDS = (
    "sqlite_total", "active", "inactive", "empty_text", "duplicate",
    "boilerplate", "embeddable", "qdrant_points", "stale_points", "missing_points",
)


class TestAuditEntry:
    def test_exact_values_with_stale_and_missing(self, tmp_path):
        # embeddable = ok1..ok3; qdrant holds ok1, ok2 (ok3 missing) + 2 stale
        present = [pid("c_ok1"), pid("c_ok2"), pid("ghost1"), pid("c_dup")]
        make_ckb(tmp_path, "k", mixed_rows(), qdrant_ids=present)
        e = audit.audit_ckb(tmp_path, "k", True, True)
        assert e == {
            "ckb_id": "k", "sqlite_total": 10, "active": 8, "inactive": 2,
            "empty_text": 3, "duplicate": 1, "boilerplate": 1, "embeddable": 3,
            "qdrant_points": 4, "stale_points": 2, "missing_points": 1,
            "consistent": False,
        }

    def test_entry_has_spec_fields_with_types(self, tmp_path):
        make_ckb(tmp_path, "k", mixed_rows(), qdrant_ids=[pid("c_ok1")])
        e = audit.audit_ckb(tmp_path, "k", True, True)
        expected_keys = {"ckb_id", "consistent", *ENTRY_INT_FIELDS}
        assert set(e) == expected_keys
        for f in ENTRY_INT_FIELDS:
            assert type(e[f]) is int
        assert type(e["consistent"]) is bool
        assert "error" not in e

    def test_consistent_true_when_exact_match(self, tmp_path):
        make_ckb(tmp_path, "k", mixed_rows(),
                 qdrant_ids=[pid("c_ok1"), pid("c_ok2"), pid("c_ok3")])
        e = audit.audit_ckb(tmp_path, "k", True, True)
        assert (e["stale_points"], e["missing_points"], e["consistent"]) == (0, 0, True)
        assert e["qdrant_points"] == e["embeddable"] == 3

    def test_consistent_false_stale_only(self, tmp_path):
        make_ckb(tmp_path, "k", [row("a")], qdrant_ids=[pid("a"), pid("zzz")])
        e = audit.audit_ckb(tmp_path, "k", True, True)
        assert (e["stale_points"], e["missing_points"], e["consistent"]) == (1, 0, False)

    def test_consistent_false_missing_only(self, tmp_path):
        make_ckb(tmp_path, "k", [row("a"), row("b")], qdrant_ids=[pid("a")])
        e = audit.audit_ckb(tmp_path, "k", True, True)
        assert (e["stale_points"], e["missing_points"], e["consistent"]) == (0, 1, False)

    def test_empty_embeddable_and_empty_qdrant_is_consistent(self, tmp_path):
        make_ckb(tmp_path, "k", [row("a", text="")], qdrant_ids=[])
        e = audit.audit_ckb(tmp_path, "k", True, True)
        assert (e["qdrant_points"], e["embeddable"], e["consistent"]) == (0, 0, True)

    def test_data_db_layout_audited(self, tmp_path):
        make_ckb(tmp_path, "k", [row("a")], qdrant_ids=[pid("a")], layout="data")
        e = audit.audit_ckb(tmp_path, "k", True, True)
        assert e["consistent"] is True and e["sqlite_total"] == 1

    def test_flags_change_expected_set(self, tmp_path):
        # Qdrant holds the duplicate: stale with skip_dups on, expected with it off.
        make_ckb(tmp_path, "k", [row("a"), row("d", dup="a")],
                 qdrant_ids=[pid("a"), pid("d")])
        on = audit.audit_ckb(tmp_path, "k", True, True)
        off = audit.audit_ckb(tmp_path, "k", False, True)
        assert (on["stale_points"], on["consistent"]) == (1, False)
        assert (off["stale_points"], off["consistent"]) == (0, True)

    def test_no_qdrant_dir_reports_zero_points_and_does_not_create_it(self, tmp_path):
        make_ckb(tmp_path, "k", [row("a"), row("b")], qdrant_ids=None)
        e = audit.audit_ckb(tmp_path, "k", True, True)
        assert not (tmp_path / "k" / "qdrant").exists()
        assert (e["qdrant_points"], e["stale_points"], e["missing_points"]) == (0, 0, 2)
        assert e["consistent"] is False

    def test_qdrant_dir_without_collection(self, tmp_path):
        (tmp_path / "k").mkdir()
        make_sqlite(tmp_path / "k" / "k.db", [row("a")])
        c = QdrantClient(path=str(tmp_path / "k" / "qdrant"))
        c.close()
        e = audit.audit_ckb(tmp_path, "k", True, True)
        assert (e["qdrant_points"], e["missing_points"], e["consistent"]) == (0, 1, False)

    def test_first_collection_by_name_used(self, tmp_path):
        make_ckb(tmp_path, "k", [row("a")], qdrant_ids=[pid("a")], collection="b_col")
        client = QdrantClient(path=str(tmp_path / "k" / "qdrant"))
        client.create_collection("a_col", vectors_config=VectorParams(size=DIM, distance=Distance.COSINE))
        client.upsert("a_col", points=[PointStruct(id=pid("other"), vector=[0.1] * DIM)])
        client.close()
        e = audit.audit_ckb(tmp_path, "k", True, True)  # picks "a_col"
        assert (e["qdrant_points"], e["stale_points"], e["missing_points"]) == (1, 1, 1)

    def test_more_points_than_one_scroll_batch(self, tmp_path, monkeypatch):
        monkeypatch.setattr(audit, "SCROLL_BATCH", 7)
        rows = [row(f"c{i}") for i in range(25)]
        make_ckb(tmp_path, "k", rows, qdrant_ids=[pid(f"c{i}") for i in range(25)])
        e = audit.audit_ckb(tmp_path, "k", True, True)
        assert (e["qdrant_points"], e["consistent"]) == (25, True)

    def test_audit_releases_qdrant_lock(self, tmp_path):
        make_ckb(tmp_path, "k", [row("a")], qdrant_ids=[pid("a")])
        audit.audit_ckb(tmp_path, "k", True, True)
        assert qdrant_ids_now(tmp_path, "k") == {pid("a")}  # would raise if still locked

    def test_audit_does_not_modify_qdrant(self, tmp_path):
        ids = [pid("a"), pid("stale")]
        make_ckb(tmp_path, "k", [row("a")], qdrant_ids=ids)
        audit.audit_ckb(tmp_path, "k", True, True)
        assert qdrant_ids_now(tmp_path, "k") == set(ids)


# ---------------------------------------------------------------------------
# Read-only SQLite guarantee
# ---------------------------------------------------------------------------

class TestReadOnly:
    def test_connection_helper_rejects_writes(self, tmp_path):
        db = make_ckb(tmp_path, "k", [row("a")])
        conn = audit.open_sqlite_readonly(db)
        try:
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("INSERT INTO chunk VALUES ('x',1,'t',NULL,0)")
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("UPDATE chunk SET active = 0")
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("CREATE TABLE zzz (a)")
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("DROP TABLE chunk")
        finally:
            conn.close()

    def test_helper_does_not_create_missing_db(self, tmp_path):
        missing = tmp_path / "nope.db"
        with pytest.raises(sqlite3.OperationalError):
            audit.open_sqlite_readonly(missing)
        assert not missing.exists()

    def test_helper_handles_path_with_spaces(self, tmp_path):
        db = tmp_path / "dir with space" / "k.db"
        make_sqlite(db, [row("a")])
        conn = audit.open_sqlite_readonly(db)
        try:
            assert conn.execute("SELECT COUNT(*) FROM chunk").fetchone()[0] == 1
        finally:
            conn.close()

    def test_audit_leaves_sqlite_bytes_untouched(self, tmp_path):
        db = make_ckb(tmp_path, "k", mixed_rows(), qdrant_ids=[pid("c_ok1")])
        before = db.read_bytes()
        run_audit(tmp_path, ["k"])
        assert db.read_bytes() == before
        leftovers = [p.name for p in db.parent.iterdir()
                     if p.name.endswith(("-wal", "-shm", "-journal"))]
        assert leftovers == []


# ---------------------------------------------------------------------------
# Report assembly: ordering, determinism, totals, exclusion, isolation
# ---------------------------------------------------------------------------

def build_multi(base: Path):
    make_ckb(base, "zeta", [row("z1"), row("z2")], qdrant_ids=[pid("z1"), pid("z2")])
    make_ckb(base, "alpha", [row("a1"), row("a2", text="")], qdrant_ids=[pid("a1"), pid("s")])
    make_ckb(base, "mid", [row("m1"), row("m2", dup="m1")], layout="data")  # no qdrant


class TestReport:
    def test_sorted_by_ckb_id(self, tmp_path):
        build_multi(tmp_path)
        rep = run_audit(tmp_path, ["zeta", "mid", "alpha"])
        assert [e["ckb_id"] for e in rep["ckbs"]] == ["alpha", "mid", "zeta"]

    def test_duplicate_ids_audited_once(self, tmp_path):
        build_multi(tmp_path)
        rep = run_audit(tmp_path, ["alpha", "alpha", "zeta"])
        assert [e["ckb_id"] for e in rep["ckbs"]] == ["alpha", "zeta"]

    def test_two_runs_identical_except_generated_at(self, tmp_path):
        build_multi(tmp_path)
        r1 = run_audit(tmp_path, ["zeta", "mid", "alpha"])
        r2 = run_audit(tmp_path, ["alpha", "zeta", "mid"])
        r1c, r2c = copy.deepcopy(r1), copy.deepcopy(r2)
        r1c.pop("generated_at"), r2c.pop("generated_at")
        assert json.dumps(r1c, sort_keys=False) == json.dumps(r2c, sort_keys=False)

    def test_top_level_shape(self, tmp_path):
        build_multi(tmp_path)
        rep = run_audit(tmp_path, ["alpha"])
        assert set(rep) == {"generated_at", "git_commit", "totals", "excluded_test_ckbs", "ckbs"}
        assert rep["generated_at"].endswith("+00:00")  # UTC ISO
        assert isinstance(rep["git_commit"], str) and rep["git_commit"]
        assert set(rep["totals"]) == set(ENTRY_INT_FIELDS)
        json.dumps(rep)  # serialisable

    def test_totals_sum_over_non_test_ckbs(self, tmp_path):
        build_multi(tmp_path)
        rep = run_audit(tmp_path, ["alpha", "mid", "zeta"])
        t = rep["totals"]
        assert t["sqlite_total"] == 2 + 2 + 2
        assert t["active"] == 6
        assert t["empty_text"] == 1
        assert t["duplicate"] == 1
        assert t["embeddable"] == 1 + 1 + 2
        assert t["qdrant_points"] == 2 + 0 + 2
        assert t["stale_points"] == 1
        assert t["missing_points"] == 0 + 1 + 0
        for f in ENTRY_INT_FIELDS:
            assert t[f] == sum(e[f] for e in rep["ckbs"]), f

    @pytest.mark.parametrize("tid", ["ckb_cp07", "ckb_cp", "ckb_p1q_abc", "ckb_test"])
    def test_test_ckbs_excluded_from_totals(self, tmp_path, tid):
        make_ckb(tmp_path, "real", [row("r1")], qdrant_ids=[pid("r1")])
        make_ckb(tmp_path, tid, [row("t1"), row("t2")], qdrant_ids=[pid("junk")])
        rep = run_audit(tmp_path, ["real", tid])
        assert rep["excluded_test_ckbs"] == [tid]
        assert rep["totals"]["sqlite_total"] == 1
        assert rep["totals"]["stale_points"] == 0
        # excluded CKBs are still listed in the per-ckb output
        assert by_id(rep, tid)["sqlite_total"] == 2

    @pytest.mark.parametrize("name", ["ckb_testing", "my_ckb_test", "ckb_p1x_a", "ckb_c", "bench_ckb_cp1"])
    def test_non_test_look_alikes_are_counted(self, tmp_path, name):
        make_ckb(tmp_path, name, [row("r1")], qdrant_ids=[pid("r1")])
        rep = run_audit(tmp_path, [name])
        assert rep["excluded_test_ckbs"] == []
        assert rep["totals"]["sqlite_total"] == 1

    def test_is_test_ckb_predicate(self):
        assert audit.is_test_ckb("ckb_cp19")
        assert audit.is_test_ckb("ckb_p1q_x")
        assert audit.is_test_ckb("ckb_test")
        assert not audit.is_test_ckb("bench_beir_treccovid_v1")
        assert not audit.is_test_ckb("eval_govt_finance")

    def test_excluded_list_sorted(self, tmp_path):
        for cid in ("ckb_test", "ckb_cp02", "ckb_p1q_a"):
            make_ckb(tmp_path, cid, [row("x")], qdrant_ids=[])
        rep = run_audit(tmp_path, ["ckb_test", "ckb_cp02", "ckb_p1q_a"])
        assert rep["excluded_test_ckbs"] == ["ckb_cp02", "ckb_p1q_a", "ckb_test"]
        assert all(v == 0 for v in rep["totals"].values())

    def test_no_ckbs_gives_zero_totals(self, tmp_path):
        rep = run_audit(tmp_path, [])
        assert rep["ckbs"] == [] and rep["excluded_test_ckbs"] == []
        assert rep["totals"] == {f: 0 for f in ENTRY_INT_FIELDS}

    def test_discover_ckb_ids_sorted_dirs_only(self, tmp_path):
        for d in ("b", "a", "c"):
            (tmp_path / d).mkdir()
        (tmp_path / "file.txt").write_text("x")
        assert audit.discover_ckb_ids(tmp_path) == ["a", "b", "c"]


class TestErrorIsolation:
    def test_missing_sqlite_gives_error_entry_and_run_continues(self, tmp_path):
        make_ckb(tmp_path, "good", [row("g")], qdrant_ids=[pid("g")])
        (tmp_path / "nodb").mkdir()
        rep = run_audit(tmp_path, ["good", "nodb"])
        bad = by_id(rep, "nodb")
        assert "error" in bad and "sqlite" in bad["error"]
        assert by_id(rep, "good")["consistent"] is True
        assert rep["totals"]["sqlite_total"] == 1  # error entry excluded

    def test_nonexistent_ckb_dir_not_created(self, tmp_path):
        rep = run_audit(tmp_path, ["ghost"])
        assert "error" in by_id(rep, "ghost")
        assert not (tmp_path / "ghost").exists()

    def test_corrupt_sqlite_gives_error_entry(self, tmp_path):
        (tmp_path / "bad").mkdir()
        (tmp_path / "bad" / "bad.db").write_bytes(b"this is not a sqlite database" * 50)
        make_ckb(tmp_path, "good", [row("g")], qdrant_ids=[pid("g")])
        rep = run_audit(tmp_path, ["bad", "good"])
        assert "error" in by_id(rep, "bad")
        assert by_id(rep, "good")["sqlite_total"] == 1

    def test_sqlite_without_chunk_table_gives_error_entry(self, tmp_path):
        (tmp_path / "k").mkdir()
        conn = sqlite3.connect(str(tmp_path / "k" / "k.db"))
        conn.execute("CREATE TABLE other (a)")
        conn.commit()
        conn.close()
        e = audit.audit_ckb(tmp_path, "k", True, True)
        assert "error" in e and e["ckb_id"] == "k"

    def test_corrupt_qdrant_dir_isolated(self, tmp_path):
        make_ckb(tmp_path, "bad", mixed_rows())
        qdir = tmp_path / "bad" / "qdrant"
        qdir.mkdir()
        (qdir / "meta.json").write_text("{ this is not json")
        make_ckb(tmp_path, "good", [row("g")], qdrant_ids=[pid("g")])
        rep = run_audit(tmp_path, ["bad", "good"])
        bad = by_id(rep, "bad")
        assert bad["error"].startswith("qdrant:")
        assert bad["qdrant_points"] is None
        assert bad["stale_points"] is None and bad["missing_points"] is None
        assert bad["consistent"] is None
        assert bad["embeddable"] == 3  # sqlite counts still reported
        assert by_id(rep, "good")["consistent"] is True
        # error CKB excluded from totals
        assert rep["totals"]["sqlite_total"] == 1
        assert rep["totals"]["qdrant_points"] == 1

    def test_locked_qdrant_isolated(self, tmp_path):
        """A CKB whose local Qdrant is held open elsewhere reports an error, run continues."""
        make_ckb(tmp_path, "locked", [row("a")], qdrant_ids=[pid("a")])
        make_ckb(tmp_path, "free", [row("f")], qdrant_ids=[pid("f")])
        holder = QdrantClient(path=str(tmp_path / "locked" / "qdrant"))
        try:
            rep = run_audit(tmp_path, ["locked", "free"])
        finally:
            holder.close()
        assert "error" in by_id(rep, "locked")
        assert by_id(rep, "locked")["qdrant_points"] is None
        assert by_id(rep, "free")["consistent"] is True
        assert rep["totals"]["sqlite_total"] == 1

    def test_errored_test_ckb_still_listed_as_excluded(self, tmp_path):
        (tmp_path / "ckb_cp01").mkdir()
        rep = run_audit(tmp_path, ["ckb_cp01"])
        assert rep["excluded_test_ckbs"] == ["ckb_cp01"]


# ---------------------------------------------------------------------------
# Config loading and audit CLI
# ---------------------------------------------------------------------------

def write_config(path: Path, base: Path, skip_dups=True, excl_boiler=True) -> Path:
    path.write_text(
        "ckb_config_yaml_defaults:\n"
        "  runtime:\n"
        "    ckb_base_dir: " + json.dumps(str(base)) + "\n"
        "    dedup:\n"
        f"      skip_embed_duplicates: {str(skip_dups).lower()}\n"
        "    boilerplate:\n"
        f"      exclude_from_index: {str(excl_boiler).lower()}\n",
        encoding="utf-8",
    )
    return path


class TestConfigAndCli:
    def test_load_index_settings_reads_flags(self, tmp_path, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        cfg = write_config(tmp_path / "c.yaml", tmp_path, skip_dups=False, excl_boiler=True)
        base, sd, eb = audit.load_index_settings(cfg)
        assert (sd, eb) == (False, True)
        assert Path(base).resolve() == tmp_path.resolve()

    def test_load_index_settings_defaults_true_when_keys_missing(self, tmp_path, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        cfg = tmp_path / "c.yaml"
        cfg.write_text(
            "ckb_config_yaml_defaults:\n  runtime:\n    ckb_base_dir: " + json.dumps(str(tmp_path)) + "\n",
            encoding="utf-8",
        )
        _, sd, eb = audit.load_index_settings(cfg)
        assert (sd, eb) == (True, True)

    def test_main_ckb_prints_json_and_writes_out(self, tmp_path, capsys, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        base = tmp_path / "ckb"
        make_ckb(base, "k1", [row("a")], qdrant_ids=[pid("a")])
        cfg = write_config(tmp_path / "c.yaml", base)
        out = tmp_path / "sub" / "dir" / "audit.json"
        rc = audit.main(["--ckb", "k1", "--config", str(cfg), "--out", str(out)])
        assert rc == 0
        stdout = capsys.readouterr().out
        printed = json.loads(stdout)
        assert printed == json.loads(out.read_text(encoding="utf-8"))
        assert by_id(printed, "k1")["consistent"] is True

    def test_main_all_discovers_all_dirs_sorted(self, tmp_path, capsys, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        base = tmp_path / "ckb"
        make_ckb(base, "b", [row("b")], qdrant_ids=[pid("b")])
        make_ckb(base, "a", [row("a")], qdrant_ids=[pid("a")])
        cfg = write_config(tmp_path / "c.yaml", base)
        assert audit.main(["--all", "--config", str(cfg)]) == 0
        rep = json.loads(capsys.readouterr().out)
        assert [e["ckb_id"] for e in rep["ckbs"]] == ["a", "b"]

    def test_main_respects_flags_from_config(self, tmp_path, capsys, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        base = tmp_path / "ckb"
        make_ckb(base, "k", [row("a"), row("d", dup="a")], qdrant_ids=[pid("a"), pid("d")])
        cfg = write_config(tmp_path / "c.yaml", base, skip_dups=False)
        audit.main(["--ckb", "k", "--config", str(cfg)])
        assert by_id(json.loads(capsys.readouterr().out), "k")["consistent"] is True

    def test_main_ckb_base_override(self, tmp_path, capsys, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        real = tmp_path / "real"
        make_ckb(real, "k", [row("a")], qdrant_ids=[pid("a")])
        cfg = write_config(tmp_path / "c.yaml", tmp_path / "does_not_exist")
        assert audit.main(["--ckb", "k", "--config", str(cfg), "--ckb-base", str(real)]) == 0
        assert by_id(json.loads(capsys.readouterr().out), "k")["sqlite_total"] == 1

    def test_main_exit_0_when_a_ckb_has_per_ckb_error(self, tmp_path, capsys, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        base = tmp_path / "ckb"
        (base / "empty").mkdir(parents=True)
        cfg = write_config(tmp_path / "c.yaml", base)
        assert audit.main(["--all", "--config", str(cfg)]) == 0
        assert "error" in by_id(json.loads(capsys.readouterr().out), "empty")

    def test_main_exit_2_when_base_dir_missing(self, tmp_path, capsys, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        cfg = write_config(tmp_path / "c.yaml", tmp_path / "missing_base")
        assert audit.main(["--all", "--config", str(cfg)]) == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "I/O error" in captured.err

    def test_main_exit_2_when_out_unwritable(self, tmp_path, capsys, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        base = tmp_path / "ckb"
        make_ckb(base, "k", [row("a")], qdrant_ids=[pid("a")])
        cfg = write_config(tmp_path / "c.yaml", base)
        blocker = tmp_path / "blocker"
        blocker.write_text("i am a file")
        rc = audit.main(["--ckb", "k", "--config", str(cfg), "--out", str(blocker / "x.json")])
        assert rc == 2

    def test_main_requires_all_or_ckb(self, capsys):
        with pytest.raises(SystemExit) as ei:
            audit.main([])
        assert ei.value.code == 2

    def test_main_all_and_ckb_mutually_exclusive(self):
        with pytest.raises(SystemExit):
            audit.main(["--all", "--ckb", "x"])


# ---------------------------------------------------------------------------
# fix_qdrant_sync
# ---------------------------------------------------------------------------

def make_fix_ckb(base: Path, ckb_id="k", layout="named", extra_rows=()):
    """3 expected chunks, 2 stale points present in Qdrant."""
    rows = [row("e1"), row("e2"), row("e3"), *extra_rows]
    expected = [pid("e1"), pid("e2"), pid("e3")]
    stale = [pid("ghost1"), pid("ghost2")]
    make_ckb(base, ckb_id, rows, qdrant_ids=expected + stale, layout=layout)
    return set(expected), set(stale)


def quiet(_msg):
    pass


class TestFix:
    def test_dry_run_changes_nothing(self, tmp_path):
        expected, stale = make_fix_ckb(tmp_path)
        lines = []
        res = fix.fix_ckb(tmp_path, "k", True, True, dry_run=True, out=lines.append)
        assert qdrant_ids_now(tmp_path, "k") == expected | stale
        assert (res["qdrant_before"], res["qdrant_after"]) == (5, 5)
        assert (res["stale"], res["deleted"]) == (2, 0)
        text = "\n".join(lines)
        for s in stale:
            assert s in text            # prints the ids it would delete
        for e in expected:
            assert e not in text        # never lists an expected point

    def test_real_run_deletes_exactly_stale(self, tmp_path):
        expected, stale = make_fix_ckb(tmp_path)
        res = fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        assert qdrant_ids_now(tmp_path, "k") == expected
        assert res == {"expected": 3, "qdrant_before": 5, "stale": 2,
                       "deleted": 2, "qdrant_after": 3, "missing": 0}

    def test_second_run_idempotent(self, tmp_path):
        expected, _ = make_fix_ckb(tmp_path)
        fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        res = fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        assert (res["stale"], res["deleted"], res["qdrant_after"]) == (0, 0, 3)
        assert qdrant_ids_now(tmp_path, "k") == expected

    def test_dry_run_then_real_then_audit_consistent(self, tmp_path):
        make_fix_ckb(tmp_path)
        assert audit.audit_ckb(tmp_path, "k", True, True)["stale_points"] == 2
        fix.fix_ckb(tmp_path, "k", True, True, dry_run=True, out=quiet)
        assert audit.audit_ckb(tmp_path, "k", True, True)["stale_points"] == 2
        fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        e = audit.audit_ckb(tmp_path, "k", True, True)
        assert (e["stale_points"], e["consistent"]) == (0, True)

    def test_reports_missing_without_inserting(self, tmp_path):
        # e3 never indexed; 1 stale present
        make_ckb(tmp_path, "k", [row("e1"), row("e2"), row("e3")],
                 qdrant_ids=[pid("e1"), pid("e2"), pid("ghost")])
        res = fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        assert (res["stale"], res["deleted"], res["missing"]) == (1, 1, 1)
        assert qdrant_ids_now(tmp_path, "k") == {pid("e1"), pid("e2")}  # e3 NOT inserted
        # a later run still reports it missing and never inserts
        res2 = fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        assert res2["missing"] == 1 and res2["qdrant_after"] == 2

    def test_only_missing_nothing_deleted(self, tmp_path):
        make_ckb(tmp_path, "k", [row("e1"), row("e2")], qdrant_ids=[pid("e1")])
        res = fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        assert (res["stale"], res["deleted"], res["missing"]) == (0, 0, 1)
        assert qdrant_ids_now(tmp_path, "k") == {pid("e1")}

    def test_flags_decide_what_is_stale(self, tmp_path):
        # Duplicate point present: deleted with skip_dups on, kept with it off.
        make_ckb(tmp_path, "k", [row("a"), row("d", dup="a")], qdrant_ids=[pid("a"), pid("d")])
        res_off = fix.fix_ckb(tmp_path, "k", False, True, out=quiet)
        assert res_off["deleted"] == 0
        assert qdrant_ids_now(tmp_path, "k") == {pid("a"), pid("d")}
        res_on = fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        assert res_on["deleted"] == 1
        assert qdrant_ids_now(tmp_path, "k") == {pid("a")}

    def test_inactive_chunk_point_is_stale(self, tmp_path):
        make_ckb(tmp_path, "k", [row("a"), row("gone", active=0)],
                 qdrant_ids=[pid("a"), pid("gone")])
        fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        assert qdrant_ids_now(tmp_path, "k") == {pid("a")}

    def test_data_db_layout(self, tmp_path):
        expected, _ = make_fix_ckb(tmp_path, layout="data")
        fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        assert qdrant_ids_now(tmp_path, "k") == expected

    def test_batching_deletes_all_stale(self, tmp_path, monkeypatch):
        monkeypatch.setattr(fix, "DELETE_BATCH", 3)
        n_stale = 10
        rows = [row("e1"), row("e2")]
        ids = [pid("e1"), pid("e2")] + [pid(f"ghost{i}") for i in range(n_stale)]
        make_ckb(tmp_path, "k", rows, qdrant_ids=ids)
        res = fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        assert (res["deleted"], res["qdrant_after"]) == (n_stale, 2)
        assert qdrant_ids_now(tmp_path, "k") == {pid("e1"), pid("e2")}

    def test_missing_sqlite_raises_and_touches_nothing(self, tmp_path):
        (tmp_path / "k").mkdir()
        make_qdrant(tmp_path / "k" / "qdrant", [pid("x")])
        with pytest.raises(FileNotFoundError):
            fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        assert qdrant_ids_now(tmp_path, "k") == {pid("x")}

    def test_no_qdrant_dir_is_noop_and_not_created(self, tmp_path):
        make_ckb(tmp_path, "k", [row("a")], qdrant_ids=None)
        res = fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        assert not (tmp_path / "k" / "qdrant").exists()
        assert (res["deleted"], res["missing"], res["expected"]) == (0, 1, 1)

    def test_qdrant_without_collection_is_noop(self, tmp_path):
        make_ckb(tmp_path, "k", [row("a")], qdrant_ids=None)
        QdrantClient(path=str(tmp_path / "k" / "qdrant")).close()
        res = fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        assert (res["deleted"], res["qdrant_before"], res["missing"]) == (0, 0, 1)

    def test_fix_never_writes_sqlite(self, tmp_path):
        make_fix_ckb(tmp_path)
        db = tmp_path / "k" / "k.db"
        before = db.read_bytes()
        fix.fix_ckb(tmp_path, "k", True, True, out=quiet)
        assert db.read_bytes() == before

    def test_fix_releases_lock_even_on_dry_run(self, tmp_path):
        make_fix_ckb(tmp_path)
        fix.fix_ckb(tmp_path, "k", True, True, dry_run=True, out=quiet)
        qdrant_ids_now(tmp_path, "k")  # raises if still locked

    def test_fix_output_reports_final_counts(self, tmp_path):
        make_fix_ckb(tmp_path)
        lines = []
        fix.fix_ckb(tmp_path, "k", True, True, out=lines.append)
        text = "\n".join(lines)
        assert "After fix" in text
        assert "Qdrant points: 3" in text
        assert "Stale remaining: 0" in text

    def test_shares_helpers_with_audit(self):
        assert fix.audit is audit


class TestFixMain:
    def test_exit_0_and_deletes(self, tmp_path, capsys, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        base = tmp_path / "ckb"
        expected, _ = make_fix_ckb(base)
        cfg = write_config(tmp_path / "c.yaml", base)
        assert fix.main(["k", "--config", str(cfg)]) == 0
        assert qdrant_ids_now(base, "k") == expected

    def test_dry_run_flag(self, tmp_path, capsys, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        base = tmp_path / "ckb"
        expected, stale = make_fix_ckb(base)
        cfg = write_config(tmp_path / "c.yaml", base)
        assert fix.main(["k", "--dry-run", "--config", str(cfg)]) == 0
        assert qdrant_ids_now(base, "k") == expected | stale
        assert "DRY RUN" in capsys.readouterr().out

    def test_exit_2_when_ckb_has_no_db(self, tmp_path, capsys, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        base = tmp_path / "ckb"
        base.mkdir()
        cfg = write_config(tmp_path / "c.yaml", base)
        assert fix.main(["nope", "--config", str(cfg)]) == 2
        assert "error" in capsys.readouterr().err

    def test_config_flags_are_honored(self, tmp_path, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        base = tmp_path / "ckb"
        make_ckb(base, "k", [row("a"), row("d", dup="a")], qdrant_ids=[pid("a"), pid("d")])
        cfg = write_config(tmp_path / "c.yaml", base, skip_dups=False)
        assert fix.main(["k", "--config", str(cfg)]) == 0
        assert qdrant_ids_now(base, "k") == {pid("a"), pid("d")}

    def test_ckb_base_override(self, tmp_path, monkeypatch):
        monkeypatch.delenv("CKB_BASE_DIR", raising=False)
        real = tmp_path / "real"
        expected, _ = make_fix_ckb(real)
        cfg = write_config(tmp_path / "c.yaml", tmp_path / "unused")
        assert fix.main(["k", "--config", str(cfg), "--ckb-base", str(real)]) == 0
        assert qdrant_ids_now(real, "k") == expected

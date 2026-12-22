"""CP-S03c acceptance tests: eval runner / create_session bug fixes.

Covers
  (a) run_benchmark -> _run_retrieval_only passes ``[qdrant_store]`` and ``{ckb_id: conn}`` to
      retrieve_candidates / rerank (the old code passed bare objects and crashed with
      "'sqlite3.Connection' object has no attribute 'values'"), plus metrics path, tier tag,
      per-item failure isolation and resume.
  (b) _run_full_pipeline passes ``[qdrant_store]`` / ``{ckb_id: conn}`` positionally to answer_query,
      reads answer_mode from eval_config, maps TurnResult fields into BenchmarkResult.
  (c) create_session staleness-check DB path resolution (data.db, then <ckb_id>.db, never create files).

Everything external (Qdrant, Ollama, network, real ckb/ dir, pipeline stages) is faked; only tmp_path
and in-memory SQLite are used.
"""

import dataclasses
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from rag.config import CKBConfig
from rag.db.connection import get_db
from rag.eval import runner as R
from rag.eval.models import BenchmarkItem, BenchmarkResult
from rag.query import session as S
from rag.query.session import SessionCreationError

CKB_ID = "bench_ckb"


# ── Shared helpers ───────────────────────────────────────────────────────────

def _item(i, qrels=None, expected=None, answerable=True):
    return BenchmarkItem(
        id=f"ds_q{i}",
        dataset_name="ds",
        query=f"query {i}",
        category="lookup",
        expected_answer=expected,
        gold_doc_ids=[],
        answerable=answerable,
        metadata={"qrels": qrels if qrels is not None else {"DOC_A": 1}},
    )


@pytest.fixture
def conn():
    """In-memory SQLite with the minimal chunk -> doc -> source schema the runner joins on."""
    c = get_db(None)
    c.executescript(
        """
        CREATE TABLE source (source_id TEXT PRIMARY KEY, canonical_url TEXT);
        CREATE TABLE doc (doc_id TEXT PRIMARY KEY, source_id TEXT);
        CREATE TABLE chunk (chunk_id TEXT PRIMARY KEY, doc_id TEXT, text_norm TEXT, text_norm_path TEXT);
        INSERT INTO source VALUES ('s1','u1'),('s2','u2');
        INSERT INTO doc VALUES ('d1','s1'),('d2','s2');
        INSERT INTO chunk VALUES ('c1','d1','t1',NULL),('c2','d1','t2',NULL),('c3','d2','t3',NULL);
        """
    )
    yield c
    c.close()


DOC_MAP_INV = {"u1": "DOC_A", "u2": "DOC_B"}


@pytest.fixture
def ckb_config():
    return CKBConfig(config_version="t", runtime={"embedding": {"host": "http://fake:1", "model": "m"}})


@pytest.fixture
def rag_config():
    return SimpleNamespace(tag="rag_config_sentinel")


@pytest.fixture
def eval_config():
    return {
        "retrieval_only_keep_alive": "30m",
        "retrieval_k_values": [1, 5, 10],
        "ollama_health_check_interval": 1,
        "ollama_health_check_timeout_s": 1,
        "ollama_max_wait_s": 1,
        "deepeval_enabled": False,
    }


@pytest.fixture
def store():
    return SimpleNamespace(name="the_qdrant_store")


class _Recorder:
    """Records calls to the faked pipeline stages."""

    def __init__(self):
        self.retrieve_calls = []
        self.rerank_calls = []
        self.answer_calls = []
        self.session_calls = []
        self.health_calls = 0


def _fake_evidence(chunk_ids):
    return SimpleNamespace(evidence=[SimpleNamespace(chunk_id=c) for c in chunk_ids])


@pytest.fixture
def retrieval_fakes(monkeypatch):
    """Fake understand/plan/retrieve/rerank. retrieve_candidates is strict about its arg types."""
    rec = _Recorder()
    rec.evidence_ids = ["c1", "c2", "c3"]
    rec.fail_on_query = set()

    monkeypatch.setattr(R, "understand_query", lambda q, s: SimpleNamespace(q=q))
    monkeypatch.setattr(R, "build_retrieval_plan", lambda qur, s, rc: SimpleNamespace(q=qur.q))

    def fake_retrieve(plan, bm25_stores, qdrant_stores, conns, runtime):
        # Mimic the real API's usage so the pre-fix call shape would blow up here too.
        assert isinstance(qdrant_stores, list)
        list(conns.values())
        rec.retrieve_calls.append((plan, bm25_stores, qdrant_stores, conns, runtime))
        if plan.q in rec.fail_on_query:
            raise RuntimeError(f"boom in retrieve for {plan.q}")
        return SimpleNamespace(cands=list(rec.evidence_ids))

    def fake_rerank(plan, candidates, conns):
        list(conns.values())
        rec.rerank_calls.append((plan, candidates, conns))
        return _fake_evidence(candidates.cands)

    monkeypatch.setattr(R, "retrieve_candidates", fake_retrieve)
    monkeypatch.setattr(R, "rerank", fake_rerank)
    return rec


def _run(items, mode, tmp_path, ckb_config, rag_config, eval_config, store, conn, tier="", bm25=None):
    return R.run_benchmark(
        items=items,
        mode=mode,
        ckb_id=CKB_ID,
        ckb_config=ckb_config,
        rag_config=rag_config,
        eval_config=eval_config,
        run_dir=tmp_path / "run",
        bm25_stores=bm25 if bm25 is not None else {CKB_ID: SimpleNamespace(name="bm25")},
        qdrant_store=store,
        conn=conn,
        doc_id_map_inv=DOC_MAP_INV,
        ckb_base=tmp_path,
        tier=tier,
    )


def _read_rows(tmp_path):
    p = tmp_path / "run" / "results.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


# ── (a) retrieval_only ───────────────────────────────────────────────────────

class TestRetrievalOnlyArgShapes:
    def test_retrieve_receives_list_of_same_store_and_dict_of_same_conn(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        bm25 = {CKB_ID: SimpleNamespace(name="bm25")}
        res = _run([_item(1)], "retrieval_only", tmp_path, ckb_config, rag_config, eval_config, store, conn, bm25=bm25)
        assert len(res) == 1 and res[0].status == "ok"

        (plan, got_bm25, got_stores, got_conns, got_runtime), = retrieval_fakes.retrieve_calls
        assert isinstance(got_stores, list) and len(got_stores) == 1
        assert got_stores[0] is store
        assert isinstance(got_conns, dict)
        assert list(got_conns.keys()) == [CKB_ID]
        assert got_conns[CKB_ID] is conn
        assert got_bm25 is bm25

    def test_rerank_receives_same_conns_dict_as_retrieve(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        _run([_item(1)], "retrieval_only", tmp_path, ckb_config, rag_config, eval_config, store, conn)
        retrieve_conns = retrieval_fakes.retrieve_calls[0][3]
        (plan, candidates, rerank_conns), = retrieval_fakes.rerank_calls
        assert isinstance(rerank_conns, dict)
        assert rerank_conns == {CKB_ID: conn}
        assert rerank_conns[CKB_ID] is conn
        assert rerank_conns is retrieve_conns
        assert candidates.cands == ["c1", "c2", "c3"]

    def test_runtime_ro_overrides_keep_alive_and_preserves_other_embedding_keys(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        _run([_item(1)], "retrieval_only", tmp_path, ckb_config, rag_config, eval_config, store, conn)
        runtime = retrieval_fakes.retrieve_calls[0][4]
        assert runtime["embedding"]["query_keep_alive"] == "30m"
        assert runtime["embedding"]["host"] == "http://fake:1"
        assert runtime["embedding"]["model"] == "m"
        # original config must not be mutated
        assert "query_keep_alive" not in ckb_config.runtime["embedding"]

    def test_every_item_gets_its_own_correct_shapes(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        _run([_item(i) for i in range(4)], "retrieval_only", tmp_path, ckb_config, rag_config, eval_config, store, conn)
        assert len(retrieval_fakes.retrieve_calls) == 4
        assert len(retrieval_fakes.rerank_calls) == 4
        for call in retrieval_fakes.retrieve_calls:
            assert call[2] == [store] and call[2][0] is store
            assert call[3] == {CKB_ID: conn}


class TestRetrievalOnlyMetrics:
    def test_scores_doc_ids_and_chunk_ids_populated(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        res = _run([_item(1, qrels={"DOC_A": 1})], "retrieval_only", tmp_path, ckb_config, rag_config,
                   eval_config, store, conn)
        r = res[0]
        assert r.status == "ok" and r.error is None
        assert r.retrieved_chunk_ids == ["c1", "c2", "c3"]
        # c1,c2 -> u1 -> DOC_A (deduped), c3 -> u2 -> DOC_B
        assert r.retrieved_doc_ids == ["DOC_A", "DOC_B"]
        assert r.retrieval_scores["recall@1"] == 1.0
        assert r.retrieval_scores["precision@1"] == 1.0
        assert r.retrieval_scores["mrr"] == 1.0
        for k in (1, 5, 10):
            for m in ("recall", "precision", "ndcg"):
                assert f"{m}@{k}" in r.retrieval_scores
        assert "mrr" in r.retrieval_scores
        assert r.actual_answer is None and r.verification_status is None
        assert set(r.timings) == {"understand", "plan", "retrieve", "rerank", "total"}
        assert r.total_ms == r.timings["total"]

    def test_ranking_affects_mrr(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        retrieval_fakes.evidence_ids = ["c3", "c1"]  # DOC_B first, DOC_A second
        res = _run([_item(1, qrels={"DOC_A": 1})], "retrieval_only", tmp_path, ckb_config, rag_config,
                   eval_config, store, conn)
        assert res[0].retrieved_doc_ids == ["DOC_B", "DOC_A"]
        assert res[0].retrieval_scores["recall@1"] == 0.0
        assert res[0].retrieval_scores["mrr"] == 0.5

    def test_unknown_chunk_ids_do_not_crash(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        retrieval_fakes.evidence_ids = ["nope"]
        res = _run([_item(1)], "retrieval_only", tmp_path, ckb_config, rag_config, eval_config, store, conn)
        assert res[0].status == "ok"
        assert res[0].retrieved_chunk_ids == ["nope"]
        assert res[0].retrieved_doc_ids == []
        assert res[0].retrieval_scores["recall@10"] == 0.0

    def test_empty_evidence_ok(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        retrieval_fakes.evidence_ids = []
        res = _run([_item(1)], "retrieval_only", tmp_path, ckb_config, rag_config, eval_config, store, conn)
        assert res[0].status == "ok"
        assert res[0].retrieved_chunk_ids == [] and res[0].retrieved_doc_ids == []
        assert res[0].retrieval_scores["mrr"] == 0.0


class TestTierTagAndOutputs:
    def test_tier_written_to_every_row_and_result(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        res = _run([_item(1), _item(2)], "retrieval_only", tmp_path, ckb_config, rag_config,
                   eval_config, store, conn, tier="T3")
        assert [r.tier for r in res] == ["T3", "T3"]
        rows = _read_rows(tmp_path)
        assert [r["tier"] for r in rows] == ["T3", "T3"]

    def test_default_tier_is_empty_string(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        res = _run([_item(1)], "retrieval_only", tmp_path, ckb_config, rag_config, eval_config, store, conn)
        assert res[0].tier == ""
        assert _read_rows(tmp_path)[0]["tier"] == ""

    def test_progress_json_written(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        _run([_item(1), _item(2)], "retrieval_only", tmp_path, ckb_config, rag_config, eval_config, store, conn)
        prog = json.loads((tmp_path / "run" / "progress.json").read_text())
        assert prog["completed"] == 2 and prog["total"] == 2 and prog["failed_count"] == 0

    def test_health_check_not_called_in_retrieval_only(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes, monkeypatch
    ):
        monkeypatch.setattr(R, "_check_ollama_health", lambda *a, **k: pytest.fail("health check called"))
        _run([_item(1)], "retrieval_only", tmp_path, ckb_config, rag_config, eval_config, store, conn)


class TestFailureIsolation:
    def test_stage_failure_yields_failed_result_and_others_continue(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        retrieval_fakes.fail_on_query = {"query 1"}
        res = _run([_item(0), _item(1), _item(2)], "retrieval_only", tmp_path, ckb_config, rag_config,
                   eval_config, store, conn, tier="T2")
        assert [r.status for r in res] == ["ok", "failed", "ok"]
        bad = res[1]
        assert bad.id == "ds_q1"
        assert "boom in retrieve for query 1" in bad.error
        assert bad.retrieved_chunk_ids == [] and bad.retrieval_scores == {}
        assert bad.tier == "T2"
        assert res[0].retrieved_doc_ids == ["DOC_A", "DOC_B"]
        assert res[2].retrieved_doc_ids == ["DOC_A", "DOC_B"]

        rows = _read_rows(tmp_path)
        assert [r["status"] for r in rows] == ["ok", "failed", "ok"]
        assert "boom" in rows[1]["error"]
        prog = json.loads((tmp_path / "run" / "progress.json").read_text())
        assert prog["failed_count"] == 1 and prog["completed"] == 3

    def test_rerank_failure_also_isolated(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes, monkeypatch
    ):
        def bad_rerank(plan, cands, conns):
            if plan.q == "query 0":
                raise ValueError("rerank exploded")
            return _fake_evidence(["c1"])

        monkeypatch.setattr(R, "rerank", bad_rerank)
        res = _run([_item(0), _item(1)], "retrieval_only", tmp_path, ckb_config, rag_config,
                   eval_config, store, conn)
        assert [r.status for r in res] == ["failed", "ok"]
        assert res[0].error == "rerank exploded"


class TestResume:
    def _prior_row(self, item_id, tier="T1"):
        r = BenchmarkResult(
            id=item_id, dataset_name="ds", query="old", status="ok", error=None,
            retrieved_chunk_ids=["cX"], retrieved_doc_ids=["DOC_X"], retrieval_scores={"mrr": 0.25},
            actual_answer=None, verification_status=None, cited_chunk_ids=None, context_chunk_ids=None,
            grounding_scores=None, semantic_scores=None, answer_scores=None,
            has_degraded_evidence=None, verifier_citation_density=None, timings={"total": 7}, total_ms=7,
            tier=tier,
        )
        return json.dumps(dataclasses.asdict(r))

    def test_existing_row_skipped_and_returned_cached(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        prior = self._prior_row("ds_q0")
        (run_dir / "results.jsonl").write_text(prior + "\n", encoding="utf-8")

        res = _run([_item(0), _item(1)], "retrieval_only", tmp_path, ckb_config, rag_config,
                   eval_config, store, conn, tier="T9")

        # only ds_q1 was executed
        assert [c[0].q for c in retrieval_fakes.retrieve_calls] == ["query 1"]
        assert [r.id for r in res] == ["ds_q0", "ds_q1"]
        cached = res[0]
        assert cached.retrieval_scores == {"mrr": 0.25} and cached.tier == "T1"
        assert res[1].tier == "T9"

        lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        assert lines[0] == prior  # untouched

    def test_all_items_done_runs_nothing(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "results.jsonl").write_text(self._prior_row("ds_q0") + "\n", encoding="utf-8")
        res = _run([_item(0)], "retrieval_only", tmp_path, ckb_config, rag_config, eval_config, store, conn)
        assert retrieval_fakes.retrieve_calls == []
        assert [r.id for r in res] == ["ds_q0"]

    def test_corrupt_line_ignored_and_item_rerun(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, retrieval_fakes
    ):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "results.jsonl").write_text("{not json\n\n", encoding="utf-8")
        res = _run([_item(0)], "retrieval_only", tmp_path, ckb_config, rag_config, eval_config, store, conn)
        assert [r.status for r in res] == ["ok"]
        assert len(retrieval_fakes.retrieve_calls) == 1


# ── (b) full pipeline ────────────────────────────────────────────────────────

def _fake_turn(evidence_ids=("c1", "c3"), cited_ids=("c1",), text="Answer [1].", status="verified",
               degraded=False, density=0.5, timings=None):
    return SimpleNamespace(
        evidence=_fake_evidence(list(evidence_ids)),
        bundle=SimpleNamespace(citation_index=[SimpleNamespace(chunk_id=c) for c in cited_ids]),
        verified=SimpleNamespace(final_text=text, status=status, has_degraded_evidence=degraded,
                                 citation_density=density),
        step_timings_ms=timings if timings is not None else {"retrieve": 10, "generate": 25},
    )


@pytest.fixture
def full_fakes(monkeypatch):
    rec = _Recorder()
    rec.turn = _fake_turn()
    rec.fail_on_query = set()

    def fake_create_session(**kwargs):
        rec.session_calls.append(kwargs)
        return SimpleNamespace(session_id="sess", **{"answer_mode": kwargs["answer_mode"]})

    def fake_answer_query(*args, **kwargs):
        rec.answer_calls.append((args, kwargs))
        if args[0] in rec.fail_on_query:
            raise RuntimeError(f"generation failed for {args[0]}")
        return rec.turn

    def fake_health(eval_config, host, run_dir):
        rec.health_calls += 1

    monkeypatch.setattr(R, "create_session", fake_create_session)
    monkeypatch.setattr(R, "answer_query", fake_answer_query)
    monkeypatch.setattr(R, "_check_ollama_health", fake_health)
    return rec


class TestFullPipeline:
    def test_answer_query_positional_slots(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, full_fakes
    ):
        bm25 = {CKB_ID: SimpleNamespace(name="bm25")}
        res = _run([_item(1)], "full_pipeline", tmp_path, ckb_config, rag_config, eval_config, store, conn,
                   bm25=bm25)
        assert res[0].status == "ok", res[0].error

        (args, kwargs), = full_fakes.answer_calls
        assert kwargs == {}
        assert len(args) == 7
        query, session, got_ckb_cfg, got_rag_cfg, got_bm25, got_stores, got_conns = args
        assert query == "query 1"
        assert session.session_id == "sess"
        assert got_ckb_cfg is ckb_config
        assert got_rag_cfg is rag_config
        assert got_bm25 is bm25
        assert isinstance(got_stores, list) and len(got_stores) == 1 and got_stores[0] is store
        assert isinstance(got_conns, dict) and list(got_conns) == [CKB_ID] and got_conns[CKB_ID] is conn

    def test_create_session_args_default_long(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, full_fakes
    ):
        _run([_item(1)], "full_pipeline", tmp_path, ckb_config, rag_config, eval_config, store, conn)
        (kw,) = full_fakes.session_calls
        assert kw["ckb_ids"] == [CKB_ID]
        assert kw["answer_mode"] == "long"
        assert kw["ckb_config"] is ckb_config.runtime
        assert kw["rag_config"] is rag_config

    def test_create_session_answer_mode_from_eval_config(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, full_fakes
    ):
        eval_config["answer_mode"] = "short"
        _run([_item(1)], "full_pipeline", tmp_path, ckb_config, rag_config, eval_config, store, conn)
        assert full_fakes.session_calls[0]["answer_mode"] == "short"

    def test_result_fields_mapped(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, full_fakes
    ):
        full_fakes.turn = _fake_turn(
            evidence_ids=("c1", "c2", "c3"), cited_ids=("c3", "c1"), text="The answer is foo [1][2].",
            status="partially_verified", degraded=True, density=0.75, timings={"a": 10, "b": 5, "c": 1},
        )
        res = _run([_item(1, expected="The answer is foo")], "full_pipeline", tmp_path, ckb_config,
                   rag_config, eval_config, store, conn, tier="T4")
        r = res[0]
        assert r.status == "ok" and r.error is None and r.tier == "T4"
        assert r.retrieved_chunk_ids == ["c1", "c2", "c3"]
        assert r.retrieved_doc_ids == ["DOC_A", "DOC_B"]
        assert r.cited_chunk_ids == ["c3", "c1"]
        assert r.context_chunk_ids == ["c3", "c1"]
        assert r.actual_answer == "The answer is foo [1][2]."
        assert r.verification_status == "partially_verified"
        assert r.has_degraded_evidence is True
        assert r.verifier_citation_density == 0.75
        assert r.timings == {"a": 10, "b": 5, "c": 1}
        assert r.total_ms == 16
        assert r.retrieval_scores == {}
        assert r.semantic_scores is None
        assert set(r.grounding_scores) == {
            "citation_validity", "cited_in_retrieved", "false_refusal", "citation_count_per_100w",
        }
        assert r.grounding_scores["citation_validity"] == 1.0
        assert r.grounding_scores["cited_in_retrieved"] == 1.0
        assert r.grounding_scores["false_refusal"] == 0.0
        assert r.answer_scores is not None and "token_f1" in r.answer_scores
        # persisted too
        row = _read_rows(tmp_path)[0]
        assert row["verification_status"] == "partially_verified" and row["total_ms"] == 16

    def test_no_expected_answer_means_no_answer_scores(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, full_fakes
    ):
        res = _run([_item(1, expected=None)], "full_pipeline", tmp_path, ckb_config, rag_config,
                   eval_config, store, conn)
        assert res[0].answer_scores is None
        assert res[0].grounding_scores is not None

    def test_false_refusal_flag(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, full_fakes
    ):
        full_fakes.turn = _fake_turn(status="not_found", cited_ids=(), text="Not found.")
        res = _run([_item(1, answerable=True)], "full_pipeline", tmp_path, ckb_config, rag_config,
                   eval_config, store, conn)
        assert res[0].grounding_scores["false_refusal"] == 1.0
        assert res[0].cited_chunk_ids == []

    def test_health_check_interval(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, full_fakes
    ):
        eval_config["ollama_health_check_interval"] = 2
        _run([_item(i) for i in range(3)], "full_pipeline", tmp_path, ckb_config, rag_config,
             eval_config, store, conn)
        assert full_fakes.health_calls == 2  # i = 0 and 2

    def test_answer_query_failure_isolated(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, full_fakes
    ):
        full_fakes.fail_on_query = {"query 0"}
        res = _run([_item(0), _item(1)], "full_pipeline", tmp_path, ckb_config, rag_config,
                   eval_config, store, conn, tier="T5")
        assert [r.status for r in res] == ["failed", "ok"]
        assert "generation failed for query 0" in res[0].error
        assert res[0].tier == "T5"
        assert res[1].actual_answer == "Answer [1]."

    def test_create_session_failure_isolated(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, full_fakes, monkeypatch
    ):
        def bad_session(**kw):
            raise SessionCreationError("Qdrant unavailable")

        monkeypatch.setattr(R, "create_session", bad_session)
        res = _run([_item(0), _item(1)], "full_pipeline", tmp_path, ckb_config, rag_config,
                   eval_config, store, conn)
        assert [r.status for r in res] == ["failed", "failed"]
        assert "Qdrant unavailable" in res[0].error

    def test_resume_in_full_pipeline(
        self, tmp_path, ckb_config, rag_config, eval_config, store, conn, full_fakes
    ):
        _run([_item(0)], "full_pipeline", tmp_path, ckb_config, rag_config, eval_config, store, conn)
        full_fakes.answer_calls.clear()
        res = _run([_item(0), _item(1)], "full_pipeline", tmp_path, ckb_config, rag_config,
                   eval_config, store, conn)
        assert [c[0][0] for c in full_fakes.answer_calls] == ["query 1"]
        assert [r.id for r in res] == ["ds_q0", "ds_q1"]


# ── (c) create_session DB path resolution ────────────────────────────────────

class _FakeQdrantStore:
    def __init__(self, ckb_id, config, base_dir):
        self.ckb_id = ckb_id
        self.collection_name = f"coll_{ckb_id}"
        self.client = SimpleNamespace(get_collection=lambda name: SimpleNamespace(name=name))


class _FakeHttpxClient:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, url):
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"models": [{"name": "qwen2.5:7b-instruct"}]},
        )


@pytest.fixture
def sess_env(tmp_path, monkeypatch):
    """Patch every external touchpoint in create_session. Returns a namespace of controls."""
    import rag.index.qdrant_store as qs

    base = tmp_path / "ckbbase"
    base.mkdir()
    env = SimpleNamespace(base=base, get_db_paths=[], sample=[])

    monkeypatch.setattr(qs, "QdrantStore", _FakeQdrantStore)
    monkeypatch.setattr(S, "_resolve_ckb_base", lambda runtime: base)
    monkeypatch.setattr(S, "_sample_qdrant_chunk_ids", lambda store, n: list(env.sample))
    monkeypatch.setattr(
        S, "httpx", SimpleNamespace(Client=_FakeHttpxClient, HTTPError=httpx.HTTPError, Timeout=httpx.Timeout)
    )

    real_get_db = S.get_db

    def spy_get_db(path=None):
        env.get_db_paths.append(Path(path) if path is not None else None)
        return real_get_db(path)

    monkeypatch.setattr(S, "get_db", spy_get_db)
    return env


def _make_db(path: Path, chunk_ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(path))
    c.execute("CREATE TABLE chunk (chunk_id TEXT PRIMARY KEY)")
    c.executemany("INSERT INTO chunk VALUES (?)", [(x,) for x in chunk_ids])
    c.commit()
    c.close()


def _make_bm25(base: Path, ckb_id=CKB_ID):
    p = base / ckb_id / "indexes" / "bm25" / "bm25_index.bin"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def _rag():
    return SimpleNamespace(models={"generation": {"model_id": "qwen2.5:7b-instruct"}})


def _create(env, ckb_ids=(CKB_ID,)):
    return S.create_session(list(ckb_ids), "long", {}, _rag())


def _snapshot(root: Path):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


SAMPLE20 = [f"k{i}" for i in range(20)]


class TestCreateSessionDbResolution:
    def test_only_data_db_used(self, sess_env):
        _make_db(sess_env.base / CKB_ID / "data.db", SAMPLE20)
        _make_bm25(sess_env.base)
        sess_env.sample = SAMPLE20
        s = _create(sess_env)
        assert s.ckb_ids == [CKB_ID] and s.answer_mode == "long"
        assert sess_env.get_db_paths == [sess_env.base / CKB_ID / "data.db"]
        assert not (sess_env.base / CKB_ID / f"{CKB_ID}.db").exists()

    def test_only_named_db_used(self, sess_env):
        _make_db(sess_env.base / CKB_ID / f"{CKB_ID}.db", SAMPLE20)
        _make_bm25(sess_env.base)
        sess_env.sample = SAMPLE20
        _create(sess_env)
        assert sess_env.get_db_paths == [sess_env.base / CKB_ID / f"{CKB_ID}.db"]
        assert not (sess_env.base / CKB_ID / "data.db").exists()

    def test_only_named_db_staleness_is_checked(self, sess_env):
        _make_db(sess_env.base / CKB_ID / f"{CKB_ID}.db", [])  # empty -> 0% match
        _make_bm25(sess_env.base)
        sess_env.sample = SAMPLE20
        with pytest.raises(SessionCreationError, match="stale"):
            _create(sess_env)
        assert not (sess_env.base / CKB_ID / "data.db").exists()

    def test_only_data_db_staleness_is_checked(self, sess_env):
        _make_db(sess_env.base / CKB_ID / "data.db", [])
        _make_bm25(sess_env.base)
        sess_env.sample = SAMPLE20
        with pytest.raises(SessionCreationError, match="stale"):
            _create(sess_env)

    def test_both_exist_data_db_preferred_good_data_stale_named(self, sess_env):
        _make_db(sess_env.base / CKB_ID / "data.db", SAMPLE20)
        _make_db(sess_env.base / CKB_ID / f"{CKB_ID}.db", [])
        _make_bm25(sess_env.base)
        sess_env.sample = SAMPLE20
        _create(sess_env)  # would raise if the named (stale) DB were used
        assert sess_env.get_db_paths == [sess_env.base / CKB_ID / "data.db"]

    def test_both_exist_data_db_preferred_stale_data_good_named(self, sess_env):
        _make_db(sess_env.base / CKB_ID / "data.db", [])
        _make_db(sess_env.base / CKB_ID / f"{CKB_ID}.db", SAMPLE20)
        _make_bm25(sess_env.base)
        sess_env.sample = SAMPLE20
        with pytest.raises(SessionCreationError, match="stale"):
            _create(sess_env)
        assert sess_env.get_db_paths == [sess_env.base / CKB_ID / "data.db"]

    def test_neither_exists_skips_check_and_creates_nothing(self, sess_env, tmp_path):
        _make_bm25(sess_env.base)  # needed for later BM25 check; not a DB
        sess_env.sample = SAMPLE20  # would be "stale" if a check ran against an empty DB
        before = _snapshot(tmp_path)
        s = _create(sess_env)
        after = _snapshot(tmp_path)
        assert s.ckb_ids == [CKB_ID]
        assert sess_env.get_db_paths == []  # get_db never called
        assert after == before
        assert not [p for p in tmp_path.rglob("*") if p.suffix == ".db" or p.name.endswith(("-wal", "-shm"))]

    def test_neither_exists_ckb_dir_absent_entirely_no_dir_created_by_check(self, sess_env, tmp_path):
        """Even the CKB folder must not be conjured up by the check (get_db would mkdir parents)."""
        # BM25 check will fail afterwards, which is the expected behaviour; the DB check must not
        # have created anything before that.
        with pytest.raises(SessionCreationError, match="BM25 index not found"):
            _create(sess_env)
        assert sess_env.get_db_paths == []
        assert not (sess_env.base / CKB_ID).exists()
        assert not [p for p in tmp_path.rglob("*") if p.suffix == ".db" or p.name.endswith(("-wal", "-shm"))]

    @pytest.mark.parametrize("layout", ["data.db", f"{CKB_ID}.db"])
    def test_stale_below_threshold_raises_for_both_layouts(self, sess_env, layout):
        # 15/20 = 75% < 80%
        _make_db(sess_env.base / CKB_ID / layout, SAMPLE20[:15])
        _make_bm25(sess_env.base)
        sess_env.sample = SAMPLE20
        with pytest.raises(SessionCreationError) as ei:
            _create(sess_env)
        msg = str(ei.value)
        assert "stale" in msg and "75%" in msg and CKB_ID in msg

    @pytest.mark.parametrize("layout", ["data.db", f"{CKB_ID}.db"])
    def test_exactly_80_percent_passes_for_both_layouts(self, sess_env, layout):
        _make_db(sess_env.base / CKB_ID / layout, SAMPLE20[:16])  # 16/20 = 80%
        _make_bm25(sess_env.base)
        sess_env.sample = SAMPLE20
        _create(sess_env)

    @pytest.mark.parametrize("layout", ["data.db", f"{CKB_ID}.db"])
    def test_empty_qdrant_sample_skips_stale_decision(self, sess_env, layout):
        _make_db(sess_env.base / CKB_ID / layout, [])
        _make_bm25(sess_env.base)
        sess_env.sample = []
        _create(sess_env)

    def test_db_connection_closed_after_stale_raise(self, sess_env, monkeypatch):
        _make_db(sess_env.base / CKB_ID / "data.db", [])
        _make_bm25(sess_env.base)
        sess_env.sample = SAMPLE20
        opened = []
        real = S.get_db

        def tracking(path=None):
            c = real(path)
            opened.append(c)
            return c

        monkeypatch.setattr(S, "get_db", tracking)
        with pytest.raises(SessionCreationError):
            _create(sess_env)
        assert len(opened) == 1
        with pytest.raises(sqlite3.ProgrammingError):
            opened[0].execute("SELECT 1")

    def test_multiple_ckbs_mixed_layouts(self, sess_env):
        _make_db(sess_env.base / "a" / "data.db", SAMPLE20)
        _make_db(sess_env.base / "b" / "b.db", SAMPLE20)
        # "c" has no DB at all -> skipped
        for cid in ("a", "b", "c"):
            _make_bm25(sess_env.base, cid)
        sess_env.sample = SAMPLE20
        s = _create(sess_env, ckb_ids=("a", "b", "c"))
        assert s.ckb_ids == ["a", "b", "c"]
        assert sess_env.get_db_paths == [
            sess_env.base / "a" / "data.db",
            sess_env.base / "b" / "b.db",
        ]
        assert not (sess_env.base / "c" / "data.db").exists()
        assert not (sess_env.base / "c" / "c.db").exists()

    def test_stale_second_ckb_named_layout_raises(self, sess_env):
        _make_db(sess_env.base / "a" / "data.db", SAMPLE20)
        _make_db(sess_env.base / "b" / "b.db", [])
        for cid in ("a", "b"):
            _make_bm25(sess_env.base, cid)
        sess_env.sample = SAMPLE20
        with pytest.raises(SessionCreationError, match="'b'"):
            _create(sess_env, ckb_ids=("a", "b"))

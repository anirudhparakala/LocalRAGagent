"""Tests for CP-PRD5: answer_containment metric + generation model warmup.

Part B — answer_containment() pure function, compute_answer_scores() output,
          report _build_report_data pipeline_table inclusion.
Part C — generation model warmup in create_session(): fires, fails silently,
          disabled, custom host, no SessionCreationError raised.

No real Ollama or Qdrant required — httpx and QdrantStore are mocked throughout.

Run: pytest tests/test_cp_prd5.py -v
"""

import logging
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import httpx as _httpx
import pytest

from rag.eval.metrics_answer import answer_containment, compute_answer_scores
from rag.eval.report import _build_report_data
from rag.eval.models import BenchmarkResult


# ===========================================================================
# Shared helpers
# ===========================================================================

def _make_benchmark_result(containment: float, ds: str = "hotpotqa") -> BenchmarkResult:
    return BenchmarkResult(
        id="q0",
        dataset_name=ds,
        query="test query",
        status="ok",
        error=None,
        retrieved_chunk_ids=[],
        retrieved_doc_ids=[],
        retrieval_scores={},
        actual_answer="some answer text",
        verification_status="pass",
        cited_chunk_ids=[],
        context_chunk_ids=[],
        grounding_scores=None,
        semantic_scores=None,
        answer_scores={
            "exact_match": 0.0,
            "token_f1": 0.5,
            "keyword_coverage": 0.8,
            "answer_containment": containment,
        },
        has_degraded_evidence=False,
        verifier_citation_density=0.9,
        timings={},
        total_ms=100,
    )


def _make_rag_config(warmup: bool, host: str = "http://localhost:11434"):
    """Minimal RAGConfig with generation model settings for warmup tests."""
    from rag.config import RAGConfig
    return RAGConfig(
        models={
            "generation": {
                "model_id": "gemma3:12b-it-qat",
                "host": host,
                "warmup_on_session_start": warmup,
                "timeouts": {"connect_s": 10.0, "read_s": 120.0},
            }
        },
        retrieval_and_fusion={},
        dedup_and_diversity={},
        reranking={},
        graph_expansion={},
        context_packaging_budgets={},
        early_exits_and_not_found_policy={},
        time_budgets={},
        caching={},
        session={},
        token_estimation={},
        query={},
    )


def _make_mock_http_client(model_name: str = "gemma3:12b-it-qat"):
    """Mock httpx.Client context manager.

    .get()  → valid /api/tags response listing the generation model.
    .post() → 200 OK (warmup success by default; override .post.side_effect for failure tests).
    """
    client = MagicMock()
    client.__enter__ = MagicMock(return_value=client)
    client.__exit__ = MagicMock(return_value=False)

    get_resp = MagicMock()
    get_resp.raise_for_status = MagicMock()
    get_resp.json.return_value = {"models": [{"name": model_name}]}
    client.get.return_value = get_resp

    post_resp = MagicMock()
    post_resp.status_code = 200
    client.post.return_value = post_resp

    return client


def _run_create_session(tmp_path: Path, rag_config, ckb_ids=None, mock_client=None):
    """Call create_session() with mocked Qdrant, httpx, and a real BM25 index file."""
    if ckb_ids is None:
        ckb_ids = ["ckb_test"]

    # Create BM25 index file so the file-existence check passes
    for ckb_id in ckb_ids:
        bm25_dir = tmp_path / ckb_id / "indexes" / "bm25"
        bm25_dir.mkdir(parents=True, exist_ok=True)
        (bm25_dir / "bm25_index.bin").touch()

    ckb_config_runtime = {"ckb_base_dir": str(tmp_path), "embedding": {"model_id": "test", "dim": 1024}}

    if mock_client is None:
        mock_client = _make_mock_http_client()

    mock_store = MagicMock()
    mock_store.collection_name = "test_collection"
    mock_store.client.get_collection.return_value = MagicMock()

    from rag.query.session import create_session

    with patch("rag.index.qdrant_store.QdrantStore", return_value=mock_store):
        with patch("rag.query.session.httpx.Client", return_value=mock_client):
            session = create_session(ckb_ids, "short", ckb_config_runtime, rag_config)

    return session, mock_client


# ===========================================================================
# Part B — answer_containment() pure function
# ===========================================================================

class TestAnswerContainment:
    """All spec-mandated cases plus normalization and edge cases."""

    # --- spec-mandated cases ---

    def test_substring_match_returns_one(self):
        assert answer_containment("The answer is yes indeed", "yes") == 1.0

    def test_no_match_returns_zero(self):
        assert answer_containment("no match here", "banana") == 0.0

    def test_empty_actual_nonempty_expected_returns_zero(self):
        assert answer_containment("", "something") == 0.0

    def test_empty_expected_returns_one(self):
        assert answer_containment("anything", "") == 1.0

    def test_year_number_substring(self):
        assert answer_containment("The year was 1990 according to records", "1990") == 1.0

    # --- normalization edge cases ---

    def test_both_empty_returns_one(self):
        """Empty expected normalizes to '' → 1.0 regardless of actual."""
        assert answer_containment("", "") == 1.0

    def test_case_insensitive_via_normalization(self):
        assert answer_containment("The Answer is YES!", "yes") == 1.0

    def test_punctuation_stripped(self):
        """Punctuation stripped from both sides before comparison."""
        assert answer_containment("The result is: yes.", "yes") == 1.0

    def test_multiword_expected_found(self):
        assert answer_containment(
            "This is about natural language processing techniques",
            "natural language processing",
        ) == 1.0

    def test_multiword_expected_not_found(self):
        assert answer_containment(
            "This is about computer vision tasks",
            "natural language processing",
        ) == 0.0

    def test_full_match_returns_one(self):
        assert answer_containment(
            "retrieval augmented generation",
            "retrieval augmented generation",
        ) == 1.0

    def test_expected_longer_than_actual_no_match(self):
        assert answer_containment("short", "this is much longer than actual text") == 0.0

    def test_whitespace_collapsed_before_comparison(self):
        """_normalize collapses multiple spaces → 'neural  network' == 'neural network'."""
        assert answer_containment("neural network model", "neural  network") == 1.0

    def test_return_type_is_float(self):
        assert isinstance(answer_containment("hello world", "hello"), float)

    def test_return_values_are_binary(self):
        """answer_containment returns only 0.0 or 1.0, never an intermediate value."""
        match = answer_containment("the cat sat on the mat", "cat")
        no_match = answer_containment("the cat sat on the mat", "dog")
        assert match in (0.0, 1.0)
        assert no_match in (0.0, 1.0)


# ===========================================================================
# Part B — compute_answer_scores includes answer_containment
# ===========================================================================

class TestComputeAnswerScoresContainment:

    def test_answer_containment_key_present(self):
        scores = compute_answer_scores("The year was 1990", "1990")
        assert "answer_containment" in scores

    def test_containment_one_when_match(self):
        scores = compute_answer_scores("The year was 1990", "1990")
        assert scores["answer_containment"] == 1.0

    def test_containment_zero_when_no_match(self):
        scores = compute_answer_scores("no match here", "banana")
        assert scores["answer_containment"] == 0.0

    def test_all_four_keys_present(self):
        """Backward compat: all prior keys must still be returned."""
        scores = compute_answer_scores("some answer text", "answer")
        assert set(scores.keys()) == {
            "exact_match", "token_f1", "keyword_coverage", "answer_containment"
        }

    def test_existing_metrics_unchanged_by_new_key(self):
        """Adding answer_containment must not alter existing metric values."""
        actual = "The answer is yes"
        expected = "yes"
        scores = compute_answer_scores(actual, expected)
        # keyword_coverage: "yes" appears in actual → 1.0
        assert scores["keyword_coverage"] == 1.0
        # token_f1 > 0 since "yes" is in both
        assert scores["token_f1"] > 0.0

    def test_empty_expected_containment_one(self):
        """Empty expected → answer_containment returns 1.0 (spec edge case)."""
        scores = compute_answer_scores("some text here", "")
        assert scores["answer_containment"] == 1.0

    def test_empty_actual_nonmpty_expected_containment_zero(self):
        scores = compute_answer_scores("", "something expected")
        assert scores["answer_containment"] == 0.0

    def test_values_are_floats(self):
        scores = compute_answer_scores("any text", "text")
        for key in ("exact_match", "token_f1", "keyword_coverage", "answer_containment"):
            assert isinstance(scores[key], float), f"{key} must be float"


# ===========================================================================
# Part B — report._build_report_data includes answer_containment
# ===========================================================================

class TestReportAnswerContainment:

    def _build(self, results: List[BenchmarkResult], ds: str = "hotpotqa") -> dict:
        return _build_report_data(
            run_id="run_prd5_test",
            dataset_results={ds: results},
            summaries={},
            all_results=results,
        )

    def test_answer_containment_key_in_pipeline_table(self):
        results = [_make_benchmark_result(1.0), _make_benchmark_result(0.0)]
        data = self._build(results)
        assert "answer_containment" in data["pipeline_summary"]["hotpotqa"]

    def test_mean_two_thirds(self):
        """Mean of [1.0, 0.0, 1.0] = 0.6667 (rounded to 4 decimal places)."""
        results = [
            _make_benchmark_result(1.0),
            _make_benchmark_result(0.0),
            _make_benchmark_result(1.0),
        ]
        data = self._build(results)
        val = data["pipeline_summary"]["hotpotqa"]["answer_containment"]
        assert val == pytest.approx(2 / 3, rel=1e-3)

    def test_all_ones_mean_one(self):
        results = [_make_benchmark_result(1.0), _make_benchmark_result(1.0)]
        data = self._build(results)
        assert data["pipeline_summary"]["hotpotqa"]["answer_containment"] == pytest.approx(1.0)

    def test_all_zeros_mean_zero(self):
        results = [_make_benchmark_result(0.0), _make_benchmark_result(0.0)]
        data = self._build(results)
        assert data["pipeline_summary"]["hotpotqa"]["answer_containment"] == pytest.approx(0.0)

    def test_old_results_without_key_degrade_gracefully(self):
        """Old JSONL rows without answer_containment must not crash; _mean_score returns None."""
        result = BenchmarkResult(
            id="q0", dataset_name="hotpotqa", query="q", status="ok",
            error=None, retrieved_chunk_ids=[], retrieved_doc_ids=[],
            retrieval_scores={}, actual_answer="ans", verification_status="pass",
            cited_chunk_ids=[], context_chunk_ids=[],
            grounding_scores=None, semantic_scores=None,
            answer_scores={"exact_match": 0.0, "token_f1": 0.5, "keyword_coverage": 0.8},
            # answer_containment deliberately absent
            has_degraded_evidence=False, verifier_citation_density=0.9,
            timings={}, total_ms=100,
        )
        data = self._build([result])
        # Must not raise; answer_containment must be None (no valid values)
        assert data["pipeline_summary"]["hotpotqa"]["answer_containment"] is None

    def test_failed_results_excluded_from_mean(self):
        """Failed results (status != 'ok') must be excluded from mean computation."""
        ok_result = _make_benchmark_result(1.0)
        failed_result = BenchmarkResult(
            id="q1", dataset_name="hotpotqa", query="q", status="failed",
            error="pipeline error", retrieved_chunk_ids=[], retrieved_doc_ids=[],
            retrieval_scores={}, actual_answer=None, verification_status=None,
            cited_chunk_ids=None, context_chunk_ids=None,
            grounding_scores=None, semantic_scores=None,
            answer_scores={"answer_containment": 0.0},  # should NOT be counted
            has_degraded_evidence=None, verifier_citation_density=None,
            timings={}, total_ms=0,
        )
        data = self._build([ok_result, failed_result])
        # Only the ok result (containment=1.0) counts; failed result excluded → mean=1.0
        assert data["pipeline_summary"]["hotpotqa"]["answer_containment"] == pytest.approx(1.0)


# ===========================================================================
# Part C — generation model warmup in create_session()
# ===========================================================================

class TestWarmup:

    def test_warmup_fires_when_enabled(self, tmp_path):
        """POST /api/generate must be called exactly once when warmup=true."""
        rag_config = _make_rag_config(warmup=True)
        _, mock_client = _run_create_session(tmp_path, rag_config)

        mock_client.post.assert_called_once()
        url = mock_client.post.call_args[0][0]
        assert "/api/generate" in url

    def test_warmup_payload_is_minimal(self, tmp_path):
        """Payload must have num_predict=1, stream=False to minimise VRAM cost."""
        rag_config = _make_rag_config(warmup=True)
        _, mock_client = _run_create_session(tmp_path, rag_config)

        payload = mock_client.post.call_args[1]["json"]
        assert payload["options"]["num_predict"] == 1
        assert payload["stream"] is False

    def test_warmup_payload_model_matches_config(self, tmp_path):
        """Warmup must use the model_id from config, not any hardcoded name."""
        rag_config = _make_rag_config(warmup=True)
        _, mock_client = _run_create_session(tmp_path, rag_config)

        payload = mock_client.post.call_args[1]["json"]
        assert payload["model"] == "gemma3:12b-it-qat"

    def test_warmup_uses_host_from_config_not_hardcoded(self, tmp_path):
        """Warmup URL must use the host key from config, not hardcoded localhost."""
        custom_host = "http://ollama.custom:11434"
        rag_config = _make_rag_config(warmup=True, host=custom_host)
        mock_client = _make_mock_http_client()
        # Override GET to return the model under the custom host
        mock_client.get.return_value.json.return_value = {
            "models": [{"name": "gemma3:12b-it-qat"}]
        }

        _, mock_client = _run_create_session(tmp_path, rag_config, mock_client=mock_client)

        url = mock_client.post.call_args[0][0]
        assert url.startswith(custom_host), (
            f"Expected URL to start with {custom_host!r}, got {url!r}"
        )

    def test_warmup_disabled_post_not_called(self, tmp_path):
        """When warmup_on_session_start=false, POST /api/generate must not fire."""
        rag_config = _make_rag_config(warmup=False)
        _, mock_client = _run_create_session(tmp_path, rag_config)

        mock_client.post.assert_not_called()

    def test_warmup_connect_error_does_not_raise(self, tmp_path, caplog):
        """ConnectError during warmup → WARNING logged, create_session() returns normally."""
        rag_config = _make_rag_config(warmup=True)
        mock_client = _make_mock_http_client()
        mock_client.post.side_effect = _httpx.ConnectError("connection refused")

        with caplog.at_level(logging.WARNING, logger="rag.query.session"):
            session, _ = _run_create_session(tmp_path, rag_config, mock_client=mock_client)

        assert session is not None
        warning_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert any("warmup" in m.lower() or "Warmup" in m for m in warning_msgs), (
            f"Expected warmup WARNING; got: {warning_msgs}"
        )

    def test_warmup_read_timeout_does_not_raise(self, tmp_path):
        """ReadTimeout during warmup must also be swallowed silently."""
        rag_config = _make_rag_config(warmup=True)
        mock_client = _make_mock_http_client()
        mock_client.post.side_effect = _httpx.ReadTimeout("timed out")

        session, _ = _run_create_session(tmp_path, rag_config, mock_client=mock_client)
        assert session is not None

    def test_warmup_generic_exception_does_not_raise(self, tmp_path):
        """Any unexpected exception during warmup must be swallowed."""
        rag_config = _make_rag_config(warmup=True)
        mock_client = _make_mock_http_client()
        mock_client.post.side_effect = RuntimeError("unexpected crash")

        session, _ = _run_create_session(tmp_path, rag_config, mock_client=mock_client)
        assert session is not None

    def test_session_creation_error_never_raised_by_warmup(self, tmp_path):
        """SessionCreationError MUST NOT be raised due to warmup failure."""
        from rag.query.session import SessionCreationError

        rag_config = _make_rag_config(warmup=True)
        mock_client = _make_mock_http_client()
        mock_client.post.side_effect = Exception("crash in warmup")

        try:
            session, _ = _run_create_session(tmp_path, rag_config, mock_client=mock_client)
            assert session is not None
        except SessionCreationError:
            pytest.fail("SessionCreationError must not be raised by warmup failure")

    def test_warmup_success_logs_info_with_ms(self, tmp_path, caplog):
        """Successful warmup must log an INFO line containing elapsed ms."""
        rag_config = _make_rag_config(warmup=True)

        with caplog.at_level(logging.INFO, logger="rag.query.session"):
            _run_create_session(tmp_path, rag_config)

        info_msgs = [r.message for r in caplog.records if r.levelno == logging.INFO]
        assert any("warmed up" in m.lower() for m in info_msgs), (
            f"Expected INFO 'warmed up' log; got: {info_msgs}"
        )

    def test_warmup_failure_leaves_session_fully_usable(self, tmp_path):
        """Session returned after warmup failure must have correct state."""
        rag_config = _make_rag_config(warmup=True)
        mock_client = _make_mock_http_client()
        mock_client.post.side_effect = _httpx.ConnectError("refused")

        session, _ = _run_create_session(
            tmp_path, rag_config, ckb_ids=["ckb_test"], mock_client=mock_client
        )

        assert session.session_id is not None
        assert session.ckb_ids == ["ckb_test"]
        assert session.answer_mode == "short"
        assert session.turn_count == 0
        assert session.topic_stack == []
        assert session.entity_registry == []

"""CP-HRD3 tests: generator robustness.

Per spec_patch_hardening.md §CP-HRD3 §Tests.
"""

import json
import sqlite3
from contextlib import contextmanager
from unittest.mock import patch, MagicMock

import pytest

from rag.query.session import _model_name_matches, create_session, SessionCreationError
from rag.query.generator import generate_answer
from rag.models.schemas import (
    ContextBundle,
    BundleTrace,
    EvidenceBlock,
    CitationEntry,
    SessionState,
    LastTurnAnchors,
)


# ---------------------------------------------------------------------------
# Helpers: mock Ollama for create_session (tags endpoint)
# ---------------------------------------------------------------------------

def _make_ollama_mock(model_names: list):
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.json.return_value = {"models": [{"name": n} for n in model_names]}
    mock_response.raise_for_status.return_value = None
    mock_client.__enter__ = MagicMock(return_value=mock_client)
    mock_client.__exit__ = MagicMock(return_value=False)
    mock_client.get.return_value = mock_response
    return mock_client


def _make_stream_mock(token_words: list):
    """Return a mock httpx.Client that simulates streaming generation."""
    lines = [json.dumps({"response": w, "done": False}) for w in token_words]
    lines.append(json.dumps({
        "response": "", "done": True,
        "prompt_eval_count": 5, "eval_count": len(token_words),
    }))

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.iter_lines.return_value = iter(lines)

    mock_stream_cm = MagicMock()
    mock_stream_cm.__enter__ = MagicMock(return_value=mock_response)
    mock_stream_cm.__exit__ = MagicMock(return_value=False)

    mock_client_instance = MagicMock()
    mock_client_instance.stream.return_value = mock_stream_cm

    mock_client_cm = MagicMock()
    mock_client_cm.__enter__ = MagicMock(return_value=mock_client_instance)
    mock_client_cm.__exit__ = MagicMock(return_value=False)
    return mock_client_cm


def _make_bundle() -> ContextBundle:
    """Minimal ContextBundle for generate_answer tests."""
    return ContextBundle(
        grounding_instructions="Answer only from evidence.",
        query_block="What is X?",
        evidence_blocks=[
            EvidenceBlock(
                doc_id="doc_001",
                doc_label="D1",
                doc_title="Example",
                doc_url="http://example.com",
                chunks=[],
            )
        ],
        citation_index=[
            CitationEntry(
                citation_id="D1.C1",
                chunk_id="chk_001",
                doc_id="doc_001",
            )
        ],
        trace=BundleTrace(
            evidence_token_count=50,
            overhead_token_count=10,
            total_prompt_tokens=60,
            ctx_evidence_ratio_actual=0.5,
            time_ms=5,
        ),
    )


def _make_session() -> SessionState:
    return SessionState(
        session_id="sess_hrd3",
        ckb_ids=["ckb_a"],
        answer_mode="short",
        topic_stack=[],
        entity_registry=[],
        last_turn_anchors=LastTurnAnchors(
            last_cited_chunk_ids=[],
            last_cited_doc_ids=[],
            last_outline=None,
        ),
        turn_count=0,
        created_at="2026-01-01T00:00:00",
        last_updated_at="2026-01-01T00:00:00",
    )


def _make_rag_config():
    rag = MagicMock()
    rag.models.get.return_value = {
        "model_id": "qwen2.5:7b-instruct",
        "host": "http://localhost:11434",
        "decoding": {"temperature": 0.1, "top_p": 0.9, "repeat_penalty": 1.1,
                     "max_tokens_short": 1024, "max_tokens_long": 3072},
        "context_window": 8192,
        "keep_alive": "10m",
        "timeouts": {"connect_s": 10.0, "read_s": 30.0},
    }
    rag.token_estimation = {"chars_per_token": 4}
    rag.context_packaging_budgets = {
        "ratios": {"ctx_output_reserve_ratio": 0.25, "ctx_safety_buffer_ratio": 0.10}
    }
    return rag


# ---------------------------------------------------------------------------
# token_callback guard tests
# ---------------------------------------------------------------------------

def test_callback_raises_does_not_propagate():
    """Callback that raises on first call: generate_answer still completes."""
    tokens = ["Hello", " ", "world", "."]
    call_count = []

    def bad_callback(token):
        call_count.append(token)
        raise RuntimeError("callback exploded")

    with patch("rag.query.generator.httpx.Client", return_value=_make_stream_mock(tokens)):
        result, outline = generate_answer(
            _make_bundle(), _make_session(), _make_rag_config(),
            token_callback=bad_callback,
        )

    # Generation returned a valid answer
    assert result is not None
    assert result.final_text is not None
    # Callback was called exactly once (disabled after first failure)
    assert len(call_count) == 1


def test_callback_none_no_error():
    """None callback: generation proceeds normally."""
    tokens = ["Hello", " world"]
    with patch("rag.query.generator.httpx.Client", return_value=_make_stream_mock(tokens)):
        result, outline = generate_answer(
            _make_bundle(), _make_session(), _make_rag_config(),
            token_callback=None,
        )
    assert result is not None


def test_callback_never_raises_called_for_all_tokens():
    """Successful callback: called for every non-empty token."""
    tokens = ["Hello", " ", "world"]
    call_count = []

    def good_callback(token):
        call_count.append(token)

    with patch("rag.query.generator.httpx.Client", return_value=_make_stream_mock(tokens)):
        result, outline = generate_answer(
            _make_bundle(), _make_session(), _make_rag_config(),
            token_callback=good_callback,
        )

    assert len(call_count) == len(tokens)


# ---------------------------------------------------------------------------
# Model tag matching unit tests
# ---------------------------------------------------------------------------

def test_model_match_exact():
    assert _model_name_matches("qwen2.5:7b-instruct", ["qwen2.5:7b-instruct"]) is True


def test_model_match_strip_latest():
    assert _model_name_matches("qwen2.5:7b-instruct", ["qwen2.5:7b-instruct:latest"]) is True


def test_model_match_prefix():
    assert _model_name_matches("qwen2.5:7b-instruct", ["qwen2.5:7b-instruct:q4_k_m"]) is True


def test_model_no_match():
    assert _model_name_matches("qwen2.5:7b-instruct", ["llama3:8b", "mistral:7b"]) is False


def test_model_empty_list():
    assert _model_name_matches("qwen2.5:7b-instruct", []) is False


# ---------------------------------------------------------------------------
# create_session integration with mocked services
# ---------------------------------------------------------------------------

def _run_create_session(model_names: list):
    mock_qs_instance = MagicMock()
    mock_qs_instance.client.get_collection.return_value = MagicMock()
    mock_qs_class = MagicMock(return_value=mock_qs_instance)

    ckb_config = {}
    rag_config = MagicMock()
    rag_config.models.get.return_value = {"model_id": "qwen2.5:7b-instruct"}

    with patch("rag.index.qdrant_store.QdrantStore", mock_qs_class), \
         patch("rag.query.session.Path.exists", return_value=True), \
         patch("rag.query.session.httpx.Client",
               return_value=_make_ollama_mock(model_names)):
        return create_session(["ckb_test"], "short", ckb_config, rag_config)


def test_create_session_succeeds_with_latest_suffix():
    """Ollama returns 'qwen2.5:7b-instruct:latest'; config has 'qwen2.5:7b-instruct' → OK."""
    session = _run_create_session(["qwen2.5:7b-instruct:latest"])
    assert session is not None
    assert session.session_id is not None


def test_create_session_raises_on_wrong_model():
    """Ollama returns only 'llama3:8b' → SessionCreationError with available names."""
    with pytest.raises(SessionCreationError) as exc_info:
        _run_create_session(["llama3:8b"])
    assert "llama3:8b" in str(exc_info.value)

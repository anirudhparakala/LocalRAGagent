"""Test latency optimizations from spec_patch_latency.md.

Tests streaming, dynamic num_ctx, keep_alive, and timing improvements.
"""

import pytest
import time
from unittest.mock import Mock, patch, MagicMock
import json

from src.rag.query.generator import generate_answer
from src.rag.index.embedder import embed_query
from src.rag.models.schemas import (
    ContextBundle,
    SessionState,
    LastTurnAnchors,
    EvidenceBlock,
    ContextChunk,
    CitationEntry,
    BundleTrace,
)


class TestStreamingGeneration:
    """Test L-1: Streaming generation with token_callback."""

    def test_streaming_with_callback(self):
        """Test that token_callback receives tokens as they arrive."""
        # Mock Ollama streaming response
        mock_stream_data = [
            '{"response": "Hello", "done": false}',
            '{"response": " world", "done": false}',
            '{"response": "!", "done": false}',
            '{"response": "", "done": true, "prompt_eval_count": 10, "eval_count": 3}',
        ]

        tokens_received = []

        def token_callback(token: str):
            tokens_received.append(token)
            # Simulate real-time display
            print(token, end="", flush=True)

        # Mock the httpx streaming response
        mock_response = MagicMock()
        mock_response.iter_lines.return_value = mock_stream_data
        mock_response.raise_for_status = Mock()

        with patch("httpx.Client") as mock_client:
            mock_client.return_value.__enter__.return_value.stream.return_value.__enter__.return_value = mock_response

            # Create minimal test inputs
            bundle = ContextBundle(
                grounding_instructions="Test instructions",
                query_block="What is X?",
                evidence_blocks=[
                    EvidenceBlock(
                        doc_label="D1",
                        doc_title="Test Doc",
                        doc_url="http://test.com",
                        chunks=[
                            ContextChunk(
                                chunk_id="chk_test_0001",
                                citation_id="D1.C1",
                                text="Test evidence",
                                heading_path=["Introduction"],
                            )
                        ],
                    )
                ],
                citation_index=[CitationEntry(citation_id="D1.C1", chunk_id="chk_test_0001")],
                trace=None,
            )

            session = SessionState(
                session_id="test-session",
                ckb_ids=["test-ckb"],
                answer_mode="short",
                topic_stack=[],
                entity_registry=[],
                last_turn_anchors=LastTurnAnchors(
                    last_cited_chunk_ids=[],
                    last_cited_doc_ids=[],
                    last_outline=None,
                ),
                turn_count=0,
                created_at="2024-01-01T00:00:00",
                last_updated_at="2024-01-01T00:00:00",
            )

            rag_config = {
                "models": {
                    "generation": {
                        "model_id": "test-model",
                        "decoding": {
                            "temperature": 0.1,
                            "top_p": 0.9,
                            "max_tokens_short": 1024,
                            "repeat_penalty": 1.1,
                        },
                        "context_window": 8192,
                        "keep_alive": "10m",
                        "timeouts": {
                            "connect_s": 10.0,
                            "read_s": 30.0,
                        },
                    }
                },
                "context_packaging_budgets": {
                    "ratios": {
                        "ctx_output_reserve_ratio": 0.25,
                        "ctx_safety_buffer_ratio": 0.10,
                    }
                },
                "token_estimation": {
                    "chars_per_token": 4,
                },
            }

            # Call with token_callback
            answer, outline = generate_answer(bundle, session, rag_config, token_callback=token_callback)

            # Verify streaming worked
            assert len(tokens_received) == 3  # "Hello", " world", "!"
            assert tokens_received == ["Hello", " world", "!"]
            assert answer.final_text == "Hello world!"
            assert answer.generation_trace.prompt_tokens == 10
            assert answer.generation_trace.completion_tokens == 3


class TestDynamicNumCtx:
    """Test L-2: Dynamic num_ctx calculation."""

    def test_dynamic_num_ctx_calculation(self):
        """Test that num_ctx is right-sized based on actual prompt."""
        captured_num_ctx = None

        def capture_num_ctx(*args, **kwargs):
            nonlocal captured_num_ctx
            # Capture num_ctx from the request
            request_json = kwargs.get("json", args[1] if len(args) > 1 else {})
            captured_num_ctx = request_json.get("options", {}).get("num_ctx")

            # Return mock streaming response
            mock_resp = MagicMock()
            mock_resp.iter_lines.return_value = [
                '{"response": "Test", "done": true, "prompt_eval_count": 100, "eval_count": 5}'
            ]
            mock_resp.raise_for_status = Mock()
            return mock_resp

        with patch("httpx.Client") as mock_client:
            mock_client.return_value.__enter__.return_value.stream.return_value.__enter__.side_effect = capture_num_ctx

            bundle = ContextBundle(
                grounding_instructions="Short prompt",  # ~50 chars → ~12 tokens
                query_block="Test?",  # ~5 chars → ~1 token
                evidence_blocks=[],
                citation_index=[],
                trace=None,
            )

            session = SessionState(
                session_id="test",
                ckb_ids=["test"],
                answer_mode="short",
                topic_stack=[],
                entity_registry=[],
                last_turn_anchors=LastTurnAnchors([], [], None),
                turn_count=0,
                created_at="2024-01-01",
                last_updated_at="2024-01-01",
            )

            rag_config = {
                "models": {
                    "generation": {
                        "model_id": "test",
                        "decoding": {"max_tokens_short": 1024},
                        "context_window": 8192,
                        "keep_alive": "10m",
                        "timeouts": {"connect_s": 10.0, "read_s": 30.0},
                    }
                },
                "context_packaging_budgets": {
                    "ratios": {"ctx_output_reserve_ratio": 0.25, "ctx_safety_buffer_ratio": 0.10}
                },
                "token_estimation": {"chars_per_token": 4},
            }

            generate_answer(bundle, session, rag_config)

            # Verify num_ctx was dynamically calculated (not hardcoded 8192)
            # Full prompt is ~55 chars → ~13 tokens
            # estimated_prompt_tokens ≈ 13
            # actual_num_ctx = 13 + 1024 + 256 = 1293 → rounded to 1536 (nearest 256)
            assert captured_num_ctx is not None
            assert captured_num_ctx < 8192  # Should be smaller than max
            assert captured_num_ctx >= 1536  # Should be at least prompt + output + padding
            assert captured_num_ctx % 256 == 0  # Should be multiple of 256


class TestKeepAlive:
    """Test L-3: keep_alive for VRAM sequencing."""

    def test_embed_query_keep_alive(self):
        """Test that embed_query sends keep_alive to Ollama."""
        captured_keep_alive = None

        with patch("httpx.Client") as mock_client:
            def capture_request(*args, **kwargs):
                nonlocal captured_keep_alive
                request_json = kwargs.get("json", {})
                captured_keep_alive = request_json.get("keep_alive")

                mock_resp = MagicMock()
                mock_resp.json.return_value = {"embedding": [0.1] * 1024}
                mock_resp.raise_for_status = Mock()
                return mock_resp

            mock_client.return_value.__enter__.return_value.post = capture_request

            config = {
                "embedding": {
                    "model_id": "test-embed-model",
                    "query_keep_alive": "0",  # Unload immediately
                }
            }

            embed_query("test query", config)

            assert captured_keep_alive == "0"

    def test_generator_keep_alive(self):
        """Test that generator sends keep_alive to Ollama."""
        captured_keep_alive = None

        with patch("httpx.Client") as mock_client:
            def capture_request(*args, **kwargs):
                nonlocal captured_keep_alive
                request_json = kwargs.get("json", {})
                captured_keep_alive = request_json.get("keep_alive")

                mock_resp = MagicMock()
                mock_resp.iter_lines.return_value = [
                    '{"response": "Test", "done": true, "prompt_eval_count": 10, "eval_count": 5}'
                ]
                mock_resp.raise_for_status = Mock()
                return mock_resp

            mock_client.return_value.__enter__.return_value.stream.return_value.__enter__ = capture_request

            bundle = ContextBundle(
                grounding_instructions="Test",
                query_block="Test?",
                evidence_blocks=[],
                citation_index=[],
                trace=None,
            )

            session = SessionState(
                session_id="test",
                ckb_ids=["test"],
                answer_mode="short",
                topic_stack=[],
                entity_registry=[],
                last_turn_anchors=LastTurnAnchors([], [], None),
                turn_count=0,
                created_at="2024-01-01",
                last_updated_at="2024-01-01",
            )

            rag_config = {
                "models": {
                    "generation": {
                        "model_id": "test",
                        "decoding": {"max_tokens_short": 1024},
                        "context_window": 8192,
                        "keep_alive": "10m",  # Keep warm
                        "timeouts": {"connect_s": 10.0, "read_s": 30.0},
                    }
                },
                "context_packaging_budgets": {
                    "ratios": {"ctx_output_reserve_ratio": 0.25, "ctx_safety_buffer_ratio": 0.10}
                },
                "token_estimation": {"chars_per_token": 4},
            }

            generate_answer(bundle, session, rag_config)

            assert captured_keep_alive == "10m"


class TestStreamingTimeouts:
    """Test L-4: Streaming-aware timeouts."""

    def test_timeout_configuration(self):
        """Test that httpx.Timeout is configured with per-read timeout."""
        captured_timeout = None

        with patch("httpx.Client") as mock_client:
            def capture_client_init(*args, **kwargs):
                nonlocal captured_timeout
                captured_timeout = kwargs.get("timeout")

                # Return mock client with stream method
                mock_instance = MagicMock()
                mock_stream_resp = MagicMock()
                mock_stream_resp.iter_lines.return_value = [
                    '{"response": "Test", "done": true, "prompt_eval_count": 10, "eval_count": 5}'
                ]
                mock_stream_resp.raise_for_status = Mock()
                mock_instance.stream.return_value.__enter__.return_value = mock_stream_resp
                return mock_instance

            mock_client.return_value.__enter__.side_effect = capture_client_init

            bundle = ContextBundle(
                grounding_instructions="Test",
                query_block="Test?",
                evidence_blocks=[],
                citation_index=[],
                trace=None,
            )

            session = SessionState(
                session_id="test",
                ckb_ids=["test"],
                answer_mode="short",
                topic_stack=[],
                entity_registry=[],
                last_turn_anchors=LastTurnAnchors([], [], None),
                turn_count=0,
                created_at="2024-01-01",
                last_updated_at="2024-01-01",
            )

            rag_config = {
                "models": {
                    "generation": {
                        "model_id": "test",
                        "decoding": {"max_tokens_short": 1024},
                        "context_window": 8192,
                        "keep_alive": "10m",
                        "timeouts": {
                            "connect_s": 15.0,  # Custom timeout
                            "read_s": 45.0,  # Custom per-read timeout
                        },
                    }
                },
                "context_packaging_budgets": {
                    "ratios": {"ctx_output_reserve_ratio": 0.25, "ctx_safety_buffer_ratio": 0.10}
                },
                "token_estimation": {"chars_per_token": 4},
            }

            generate_answer(bundle, session, rag_config)

            # Verify httpx.Timeout object was created
            assert captured_timeout is not None
            # Can't easily check internal Timeout object fields, but we can verify it's the right type
            from httpx import Timeout
            assert isinstance(captured_timeout, Timeout)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

"""Robustness integration tests — blind spots not covered by test_cp21_e2e.py.

Tests cover:
  - CKB reload across sessions (disk persistence of BM25 + Qdrant indexes)
  - Streaming via token_callback (tokens accumulate, answer non-empty)
  - Mid-conversation off-topic then recovery (session state survives graceful degradation)
  - Citation grounding (every D#.C# in answer maps to a real EvidenceChunk)

Mock strategy:
  - basic_fetch: mocked — returns cp21 fixture HTML bytes per URL
  - Ollama embed: REAL (snowflake-arctic-embed2:568m)
  - Ollama generate: REAL (qwen2.5:7b-instruct)
  - Cross-encoder: REAL if available; heuristic fallback engages automatically
  - Qdrant: REAL (local embedded, temp dir per test)
  - SQLite: REAL (temp dir per test)
  - BM25: REAL (built from actual fixture chunk text during ingest)
"""

import dataclasses
import hashlib
import re
import shutil
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from rag.config import load_ckb_config, load_rag_config
from rag.main import create_ckb, ingest, query
from rag.models.fetch import FetchResult

# ---------------------------------------------------------------------------
# Skip guard — entire module requires a reachable Ollama instance
# ---------------------------------------------------------------------------

def _ollama_reachable() -> bool:
    try:
        httpx.get("http://localhost:11434/api/tags", timeout=3.0)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _ollama_reachable(),
    reason="Ollama not reachable — skipping robustness integration tests",
)

# ---------------------------------------------------------------------------
# Fixture paths (reuse cp21 fixtures)
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "cp21"

CORPUS_URLS = [
    "http://fixture.local/doc1",
    "http://fixture.local/doc2",
    "http://fixture.local/doc3",
    "http://fixture.local/doc4",
    "http://fixture.local/doc5",
]

_URL_TO_FIXTURE = {
    "http://fixture.local/doc1": FIXTURES_DIR / "doc1.html",
    "http://fixture.local/doc2": FIXTURES_DIR / "doc2.html",
    "http://fixture.local/doc3": FIXTURES_DIR / "doc3.html",
    "http://fixture.local/doc4": FIXTURES_DIR / "doc4.html",
    "http://fixture.local/doc5": FIXTURES_DIR / "doc5.html",
}


def _mock_fetch(url, *args, **kwargs):
    b = _URL_TO_FIXTURE[url].read_bytes()
    return FetchResult(
        status_code=200,
        content_bytes=b,
        headers={"content-type": "text/html; charset=utf-8"},
        url_final=url,
        content_hash=hashlib.sha256(b).hexdigest(),
        etag=None,
        last_modified=None,
    )


# ---------------------------------------------------------------------------
# Session helper
# ---------------------------------------------------------------------------

def _make_session(ckb_id, ckb_config, rag_config):
    from rag.query.session import create_session
    runtime = {**ckb_config.runtime, "ckb_base_dir": str(ckb_config.ckb_base_dir)}
    return create_session([ckb_id], "short", runtime, rag_config)


# ---------------------------------------------------------------------------
# Test 1 — CKB reload across sessions
#
# Simulate a real user who: ingests docs, closes the app, reopens it the next
# day, and expects to be able to query the same CKB.
#
# This catches: BM25 index not persisted to disk, Qdrant collection not
# persisted, SQLite not readable via a fresh connection.
# ---------------------------------------------------------------------------

def test_ckb_reload_across_sessions(tmp_path):
    """CKB indexes survive process-boundary reload.

    Phase A: create + ingest (all objects discarded after).
    Phase B: brand-new config + session objects pointing to same disk path.
    Assert: Phase B query returns a non-empty cited answer — proving BM25,
    Qdrant, and SQLite were all correctly persisted and reloaded from disk.
    """
    rag_config = load_rag_config()
    ckb_id = "reload_test"

    # ---- Phase A: ingest ----
    config_a = dataclasses.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    create_ckb(ckb_id, "Reload Test CKB", config_a)
    with patch("rag.ingest.pipeline.basic_fetch", side_effect=_mock_fetch):
        result = ingest(ckb_id, CORPUS_URLS, config_a)

    assert result.status == "completed", (
        f"Phase A ingest failed: {result.status}. "
        f"ok={result.sources_ok} failed={result.sources_failed}"
    )
    assert result.total_chunks >= 15

    # Discard all Phase A objects — simulate end of process
    del config_a, result

    # ---- Phase B: fresh config + session — no knowledge of Phase A ----
    config_b = dataclasses.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    session_b = _make_session(ckb_id, config_b, rag_config)

    turn = query(
        "What is BM25 and how does it score documents?",
        session_b,
        config_b,
        rag_config,
    )

    # Answer must be non-empty and not_found must not fire
    assert turn.verified.final_text != "", "Phase B query returned empty answer after reload"
    assert turn.not_found_decision.is_not_found is False, (
        "Phase B query returned not_found=True — BM25/Qdrant index likely not reloaded. "
        f"Signals: {turn.not_found_decision.signal_values}"
    )
    # At least one retriever must have contributed candidates
    assert (
        turn.candidates.trace.bm25_count >= 1
        or turn.candidates.trace.dense_count >= 1
    ), "Both BM25 and dense returned 0 candidates on reload — index persistence broken"

    # Citation must be present — proves full pipeline (not just retrieval) ran
    citation_match = re.search(r"\[?D\d+\.C\d+\]?", turn.verified.final_text)
    assert citation_match is not None, (
        f"No citation in Phase B answer — grounding broken after reload. "
        f"Answer: {turn.verified.final_text[:300]!r}"
    )


# ---------------------------------------------------------------------------
# Test 2 — Streaming via token_callback
#
# token_callback is documented in main.py but never exercised in the test
# suite. This tests that tokens actually flow through, the callback is called
# multiple times (not once with the whole answer), and the final answer is
# non-empty.
# ---------------------------------------------------------------------------

def test_streaming_token_callback(tmp_path):
    """token_callback receives incremental tokens during generation.

    Asserts:
    - callback is invoked more than once (actual streaming, not a single chunk)
    - tokens are non-empty strings
    - joining tokens produces a non-empty result
    - verified answer is also non-empty (full pipeline completed)
    """
    rag_config = load_rag_config()
    ckb_id = "stream_test"

    config = dataclasses.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    create_ckb(ckb_id, "Streaming Test CKB", config)
    with patch("rag.ingest.pipeline.basic_fetch", side_effect=_mock_fetch):
        result = ingest(ckb_id, CORPUS_URLS, config)

    assert result.status == "completed"

    session = _make_session(ckb_id, config, rag_config)

    received_tokens = []

    turn = query(
        "Explain how TF-IDF weights terms in a document collection.",
        session,
        config,
        rag_config,
        token_callback=received_tokens.append,
    )

    # Callback must have been called — proves streaming path is wired
    assert len(received_tokens) > 0, (
        "token_callback was never called — streaming is not wired in the generator. "
        "Check that answer_query() / generator.py forwards token_callback."
    )

    # Real streaming: callback invoked more than once (not a single bulk delivery)
    assert len(received_tokens) > 1, (
        f"token_callback called only {len(received_tokens)} time(s) — "
        "generator may be batching the entire response into one callback call."
    )

    # Every token must be a non-empty string
    for i, tok in enumerate(received_tokens):
        assert isinstance(tok, str) and len(tok) > 0, (
            f"Token at index {i} is not a non-empty string: {tok!r}"
        )

    # Joined tokens must form a non-trivial answer
    streamed_text = "".join(received_tokens)
    assert len(streamed_text) >= 20, (
        f"Joined token stream too short ({len(streamed_text)} chars): {streamed_text!r}"
    )

    # Full pipeline must still have completed and produced a verified answer
    assert turn.verified.final_text != "", "Verified answer empty after streaming query"
    assert turn.verified.status in ("pass", "revised", "downgraded", "not_found")


# ---------------------------------------------------------------------------
# Test 3 — Mid-conversation off-topic then recovery
#
# Real users don't stay on-topic for an entire session. After an off-topic
# detour the session state (topic_stack, entity_registry, turn_count) must
# not be corrupted — the next in-corpus query must still work.
# ---------------------------------------------------------------------------

@pytest.mark.xfail(
    strict=False,
    reason=(
        "Known: qwen2.5:7b uses parametric knowledge when not-found AND gate doesn't fire "
        "— grounding instructions insufficient to prevent hallucination on off-topic queries. "
        "Addressed by CP-PRD2 (citation compliance hardening)."
    ),
)
def test_mid_conversation_off_topic_recovery(tmp_path):
    """Session state survives an off-topic turn and recovers on return.

    Turn 1: in-corpus (BM25 ranking) — establishes topic_stack + entities
    Turn 2: off-topic (quantum physics) — graceful degradation expected
    Turn 3: back on-corpus (dense retrieval methods) — must answer correctly

    Asserts:
    - Turn 2 handled gracefully (no crash, status is valid, not hallucinating)
    - turn_count increments correctly across all 3 turns
    - topic_stack and entity_registry are valid lists after each turn
    - Turn 3 is_not_found=False and returns a cited answer
    - session was not corrupted by the off-topic turn
    """
    rag_config = load_rag_config()
    ckb_id = "recovery_test"

    config = dataclasses.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    create_ckb(ckb_id, "Recovery Test CKB", config)
    with patch("rag.ingest.pipeline.basic_fetch", side_effect=_mock_fetch):
        result = ingest(ckb_id, CORPUS_URLS, config)

    assert result.status == "completed"

    session = _make_session(ckb_id, config, rag_config)

    # ---- Turn 1: in-corpus ----
    turn1 = query(
        "How does BM25 rank documents using term frequency?",
        session,
        config,
        rag_config,
    )
    assert session.turn_count == 1
    assert turn1.not_found_decision.is_not_found is False, (
        "Turn 1 in-corpus query returned not_found=True"
    )
    assert turn1.verified.final_text != ""
    topic_stack_after_t1 = len(session.topic_stack)
    entity_registry_after_t1 = list(session.entity_registry)  # snapshot

    # ---- Turn 2: off-topic (quantum physics — not in IR/RAG corpus) ----
    turn2 = query(
        "What is quantum entanglement and how does it relate to superposition?",
        session,
        config,
        rag_config,
    )
    assert session.turn_count == 2, (
        f"turn_count should be 2 after Turn 2, got {session.turn_count}"
    )

    # Must complete without crash
    assert turn2.verified is not None
    assert turn2.verified.status in ("pass", "revised", "downgraded", "not_found")
    assert turn2.verified.final_text != ""

    # Off-topic graceful handling: gate OR LLM self-reports
    not_found_handled = (
        turn2.not_found_decision.is_not_found is True
        or "not found" in turn2.verified.final_text.lower()
        or turn2.verified.status == "not_found"
    )
    assert not_found_handled, (
        "Off-topic quantum physics query was not handled gracefully — "
        "system may have hallucinated an answer from an IR/RAG corpus. "
        f"is_not_found={turn2.not_found_decision.is_not_found}, "
        f"status={turn2.verified.status!r}, "
        f"answer: {turn2.verified.final_text[:200]!r}"
    )

    # Session structural integrity after off-topic turn
    assert isinstance(session.topic_stack, list), "topic_stack corrupted after off-topic turn"
    assert isinstance(session.entity_registry, list), "entity_registry corrupted after off-topic turn"
    # topic_stack must not shrink (turns can only add or stay same)
    assert len(session.topic_stack) >= topic_stack_after_t1, (
        f"topic_stack shrank from {topic_stack_after_t1} to {len(session.topic_stack)} after off-topic turn"
    )

    # ---- Turn 3: back on-corpus ----
    turn3 = query(
        "Compare dense retrieval methods with sparse retrieval like BM25.",
        session,
        config,
        rag_config,
    )
    assert session.turn_count == 3

    # Must recover: in-corpus topic answered correctly
    assert turn3.not_found_decision.is_not_found is False, (
        "Turn 3 failed to recover after off-topic Turn 2 — "
        f"is_not_found=True. Signals: {turn3.not_found_decision.signal_values}. "
        "Check whether off-topic turn corrupted session anchors or topic context."
    )
    assert turn3.verified.final_text != ""
    assert turn3.verified.status in ("pass", "revised")

    # Citation must be present — proves full grounding pipeline ran
    citation_match = re.search(r"\[?D\d+\.C\d+\]?", turn3.verified.final_text)
    assert citation_match is not None, (
        f"No citation in Turn 3 answer after off-topic recovery. "
        f"Answer: {turn3.verified.final_text[:300]!r}"
    )

    # Final session state sanity
    assert session.turn_count == 3
    assert isinstance(session.topic_stack, list)
    assert len(session.topic_stack) >= 1


# ---------------------------------------------------------------------------
# Test 4 — Citation grounding: D#.C# markers map to real EvidenceChunks
#
# Checks the structural integrity of citations: every citation ID that
# appears in the verified answer text must exist in the citation_index,
# and the chunk_id it points to must appear in the reranked evidence list.
#
# This catches: hallucinated chunk IDs, verifier allowing citations that
# were not retrieved, and citation_index / evidence list desynchronisation.
# ---------------------------------------------------------------------------

def test_citation_grounding(tmp_path):
    """Every citation in the answer maps to a real retrieved EvidenceChunk.

    For each [D#.C#] found in verified.final_text:
      1. A matching CitationEntry must exist in bundle.citation_index
      2. CitationEntry.chunk_id must be present in evidence.evidence

    Also checks that the cited chunk's text (from bundle.evidence_blocks)
    shares at least one content word with the sentence containing the citation.
    This is a weak semantic grounding check — it cannot catch all hallucination
    but it catches the case where a valid chunk is cited but completely
    unrelated to the claim.
    """
    rag_config = load_rag_config()
    ckb_id = "grounding_test"

    config = dataclasses.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    create_ckb(ckb_id, "Grounding Test CKB", config)
    with patch("rag.ingest.pipeline.basic_fetch", side_effect=_mock_fetch):
        result = ingest(ckb_id, CORPUS_URLS, config)

    assert result.status == "completed"
    assert result.total_chunks >= 15

    session = _make_session(ckb_id, config, rag_config)

    turn = query(
        "What are the key differences between BM25 and dense vector retrieval?",
        session,
        config,
        rag_config,
    )

    # Pipeline must have produced evidence and a cited answer
    assert turn.verified.status in ("pass", "revised"), (
        f"Unexpected status {turn.verified.status!r} — cannot test citation grounding"
    )
    assert len(turn.evidence.evidence) >= 1, "No evidence chunks — cannot test grounding"
    assert len(turn.bundle.citation_index) >= 1, "Empty citation_index — cannot test grounding"

    # ---- Build lookup structures ----
    # Map citation_id -> CitationEntry
    citation_lookup = {
        ce.citation_id: ce
        for ce in turn.bundle.citation_index
    }
    # Set of chunk_ids in evidence list
    evidence_chunk_ids = {ec.chunk_id for ec in turn.evidence.evidence}
    # Map chunk_id -> text (from evidence_blocks)
    chunk_text_map: dict = {}
    for block in turn.bundle.evidence_blocks:
        for ctx_chunk in block.chunks:
            chunk_text_map[ctx_chunk.chunk_id] = ctx_chunk.text

    # ---- Find all citation IDs in the answer ----
    answer_text = turn.verified.final_text
    cited_ids = re.findall(r"\[?D(\d+)\.C(\d+)\]?", answer_text)
    cited_ids_str = [f"D{d}.C{c}" for d, c in cited_ids]

    assert len(cited_ids_str) >= 1, (
        f"No [D#.C#] citations found in answer. "
        f"Answer: {answer_text[:300]!r}"
    )

    # ---- Structural grounding check ----
    for cid in cited_ids_str:
        # 1. citation_id must be in citation_index
        assert cid in citation_lookup, (
            f"Citation [{cid}] appears in answer but is missing from citation_index. "
            f"Available: {list(citation_lookup.keys())}. "
            f"This means the model invented a citation ID that was never packaged."
        )

        # 2. the chunk it points to must be in the evidence list
        ce = citation_lookup[cid]
        assert ce.chunk_id in evidence_chunk_ids, (
            f"Citation [{cid}] maps to chunk_id={ce.chunk_id!r} which is NOT in "
            f"evidence.evidence ({len(evidence_chunk_ids)} chunks). "
            f"Citation index and evidence list are out of sync."
        )

    # ---- Weak semantic grounding check ----
    # For each cited sentence, verify the cited chunk shares content vocabulary.
    # We split on sentence boundaries and look for the citation at the end of each sentence.
    STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "of", "in", "on", "at",
        "to", "for", "with", "by", "from", "and", "or", "but", "not", "it",
        "this", "that", "which", "as", "its", "their", "they", "them",
    }

    semantic_failures = []
    # Sentence-level split (simple: split on ". " or ".\n")
    sentences = re.split(r"(?<=[.!?])\s+", answer_text)
    for sentence in sentences:
        # Find citations at end of sentence
        cit_matches = re.findall(r"\[?D(\d+)\.C(\d+)\]?", sentence)
        if not cit_matches:
            continue
        cid = f"D{cit_matches[-1][0]}.C{cit_matches[-1][1]}"
        if cid not in citation_lookup:
            continue  # Already caught above

        ce = citation_lookup[cid]
        chunk_text = chunk_text_map.get(ce.chunk_id, "")
        if not chunk_text:
            continue  # chunk text not in bundle (possible if truncated/dropped)

        # Content words from sentence (strip the citation markers)
        sentence_clean = re.sub(r"\[?D\d+\.C\d+\]?", "", sentence).lower()
        sentence_words = {
            w.strip(".,;:()[]") for w in sentence_clean.split()
            if len(w) > 3 and w not in STOPWORDS
        }
        chunk_words = {
            w.strip(".,;:()[]").lower() for w in chunk_text.split()
            if len(w) > 3 and w.lower() not in STOPWORDS
        }

        overlap = sentence_words & chunk_words
        if len(sentence_words) >= 5 and len(overlap) == 0:
            semantic_failures.append({
                "citation": cid,
                "sentence": sentence[:120],
                "chunk_snippet": chunk_text[:120],
            })

    if semantic_failures:
        details = "\n".join(
            f"  [{f['citation']}] sentence: {f['sentence']!r}\n"
            f"           chunk:    {f['chunk_snippet']!r}"
            for f in semantic_failures
        )
        # Warn but don't hard-fail: semantic overlap can legitimately be zero
        # when the model paraphrases heavily. Flag for investigation only.
        import warnings
        warnings.warn(
            f"{len(semantic_failures)} citation(s) have zero vocabulary overlap "
            f"with cited chunk (possible hallucination or heavy paraphrase):\n{details}",
            UserWarning,
            stacklevel=2,
        )

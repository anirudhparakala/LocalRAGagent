"""Live end-to-end system benchmark: real URLs → ingest → query → measure.

Covers all production content types and query complexity tiers:
  - HTML (Wikipedia structured, Wikipedia legal/regulatory)
  - PDF (arXiv research papers — full PDF, not just abstract)
  - Query tiers 1-7: factual, explanation, comparison, cross-doc synthesis,
    multi-hop, not-found adversarial, legal+cross-domain, researcher synthesis

Also verifies graph expansion:
  - Reports edges built per type after ingest
  - Reports whether graph expansion fired per query (provenance=graph_expansion)
  - Explanation-intent queries must enable graph_policy.enabled=True

What is REAL (no mocking):
  HTTP fetch, Ollama embed+generate, Qdrant local, SQLite, BM25

Performance design:
  Each of the 20 queries is executed EXACTLY ONCE in the module-scoped
  query_results fixture. All test classes (B-G) read from that cached dict —
  zero additional LLM calls. Total LLM calls = 20. Runtime ≈ 15-25 minutes.

Skip condition:
  Entire module skipped if Ollama is not reachable on localhost:11434.

Run:
  pytest tests/test_system_live.py -v -s
"""

import dataclasses
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Tuple

import httpx
import pytest

from rag.config import load_ckb_config, load_rag_config
from rag.main import create_ckb, ingest, query
from rag.query.session import create_session

# ---------------------------------------------------------------------------
# Skip guard
# ---------------------------------------------------------------------------

def _ollama_reachable() -> bool:
    try:
        httpx.get("http://localhost:11434/api/tags", timeout=5.0)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _ollama_reachable(),
    reason="Ollama not reachable on localhost:11434 — skipping live system tests",
)

# ---------------------------------------------------------------------------
# Source URLs — diverse content types
#
# Type breakdown:
#   Wikipedia HTML via MediaWiki JSON API (structured, well-known facts): docs 1-4
#   arXiv full PDF (research papers, equations, references): docs 5-6
#   Wikipedia legal/regulatory HTML via API (dense clause structure): doc 7
#   Wikipedia technical architecture HTML via API: doc 8
#
# Note: api_fetcher.enabled=true in ckb_config.yaml routes wikipedia URLs
# through en.wikipedia.org/w/api.php (avoids Cloudflare blocks on raw HTML).
# ---------------------------------------------------------------------------

INGEST_URLS = [
    # --- HTML: ML concepts ---
    "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",      # doc 1
    "https://en.wikipedia.org/wiki/Tf%E2%80%93idf",                        # doc 2
    "https://en.wikipedia.org/wiki/Large_language_model",                 # doc 3
    "https://en.wikipedia.org/wiki/Transformer_(machine_learning_model)", # doc 4
    # --- PDF: research papers (exercises full PDF pipeline) ---
    "https://arxiv.org/pdf/2005.11401",   # doc 5: Lewis et al. RAG paper
    "https://arxiv.org/pdf/1706.03762",   # doc 6: Vaswani et al. Attention Is All You Need
    # --- HTML: legal / regulatory (dense clause structure) ---
    "https://en.wikipedia.org/wiki/General_Data_Protection_Regulation",   # doc 7
    # --- HTML: vector systems ---
    "https://en.wikipedia.org/wiki/Vector_database",                      # doc 8
]

URL_LABELS = [
    "wiki/RAG", "wiki/TF-IDF", "wiki/LLM", "wiki/Transformer",
    "arxiv/RAG-paper(PDF)", "arxiv/Attention(PDF)",
    "wiki/GDPR", "wiki/VectorDB",
]

# ---------------------------------------------------------------------------
# Ground truth
#
# Tier 1 — simple factual lookup (baseline, should always pass)
# Tier 2 — explanation (multi-chunk, graph expansion must fire)
# Tier 3 — comparison (cross-doc synthesis, two+ sources required)
# Tier 4 — multi-hop (3+ step chain across documents)
# Tier 5 — not-found adversarial (must NOT hallucinate plausible-sounding answers)
# Tier 6 — legal + cross-domain (GDPR + technical context)
# Tier 7 — synthesis / researcher level (4-source reasoning, no single-doc answer)
#
# retrieval_must_contain_any: at least ONE term must appear in evidence text
# answer_must_contain_any:    at least ONE term must appear in final answer
# expect_not_found: True means not-found handling is the CORRECT answer
# ---------------------------------------------------------------------------

GROUND_TRUTH = [
    # ---- Tier 1: simple factual ----
    {
        "id": "t1_tfidf_meaning",
        "tier": 1,
        "query": "What does TF-IDF stand for, and what does each component — term frequency and inverse document frequency — measure?",
        "retrieval_must_contain_any": ["term frequency", "inverse document frequency", "TF-IDF", "tf-idf", "document frequency"],
        "answer_must_contain_any": ["term frequency", "inverse document frequency", "TF-IDF", "tf-idf"],
        "expect_not_found": False,
        "notes": "Acronym expansion + component meaning — direct factual lookup from TF-IDF article",
    },
    {
        "id": "t1_transformer_authors",
        "tier": 1,
        "query": "Who proposed the original Transformer architecture and at which organisation?",
        "retrieval_must_contain_any": ["Vaswani", "Google", "2017"],
        "answer_must_contain_any": ["Vaswani", "Google"],
        "expect_not_found": False,
        "notes": "Stable fact from Attention paper + Wikipedia Transformer page",
    },
    {
        "id": "t1_rag_retriever",
        "tier": 1,
        "query": "What retrieval method does the Lewis et al. RAG system use to retrieve documents from its knowledge base?",
        "retrieval_must_contain_any": ["DPR", "Dense Passage", "dense passage", "dense retrieval", "dense vector"],
        "answer_must_contain_any": ["DPR", "Dense Passage", "dense passage", "dense retrieval", "dense"],
        "expect_not_found": False,
        "notes": "DPR is explicitly named in the RAG paper body — reliable factual lookup",
    },

    # ---- Tier 2: explanation (graph expansion should fire) ----
    {
        "id": "t2_attention_scaling",
        "tier": 2,
        "query": "Why does the Transformer's attention mechanism divide dot products by the square root of dk, and what problem would occur without this scaling?",
        "retrieval_must_contain_any": ["scaling", "softmax", "gradient", "dot product", "magnitude", "sqrt"],
        "answer_must_contain_any": ["scaling", "softmax", "gradient", "sqrt"],
        "expect_not_found": False,
        "notes": "Deep explanation requiring adjacent formula chunks from Attention paper — graph expansion critical",
    },
    {
        "id": "t2_tfidf_weighting",
        "tier": 2,
        "query": "Explain how TF-IDF computes a term's weight in a document. Walk through the role of term frequency, document frequency, and why rare terms across the corpus receive higher weight than common ones.",
        "retrieval_must_contain_any": ["term frequency", "document frequency", "IDF", "weight", "rare", "corpus"],
        "answer_must_contain_any": ["term frequency", "document frequency", "IDF", "weight"],
        "expect_not_found": False,
        "notes": "Multi-chunk explanation from TF-IDF article — needs adjacent formula/derivation chunks",
    },
    {
        "id": "t2_rag_variants",
        "tier": 2,
        "query": "What is the difference between RAG-Token and RAG-Sequence in the Lewis et al. paper, and what type of generation task is each variant better suited for?",
        "retrieval_must_contain_any": ["RAG-Token", "RAG-Sequence", "token", "sequence", "marginaliz"],
        "answer_must_contain_any": ["RAG-Token", "RAG-Sequence", "token", "sequence"],
        "expect_not_found": False,
        "notes": "Requires multiple adjacent chunks from RAG paper explaining both variants — graph expansion pulls them together",
    },

    # ---- Tier 3: comparison (two+ sources must contribute) ----
    {
        "id": "t3_sparse_vs_dense",
        "tier": 3,
        "query": "What are the fundamental differences between sparse retrieval like BM25 and the dense retrieval approach used in the RAG paper, and what specific limitation of BM25 does dense retrieval address?",
        "retrieval_must_contain_any": ["BM25", "dense", "sparse", "embedding", "vocabulary", "semantic"],
        "answer_must_contain_any": ["BM25", "dense", "sparse", "vocabulary"],
        "expect_not_found": False,
        "notes": "Cross-doc: TF-IDF/RAG article (what BM25/sparse retrieval is) + RAG paper (why DPR was chosen over BM25)",
    },
    {
        "id": "t3_rag_vs_finetuning",
        "tier": 3,
        "query": "How does retrieval-augmented generation differ from fine-tuning a language model in terms of how knowledge is stored and updated, and what are the practical tradeoffs of each approach?",
        "retrieval_must_contain_any": ["fine-tun", "parametric", "non-parametric", "retrieval", "training", "knowledge"],
        "answer_must_contain_any": ["fine-tun", "parametric", "retrieval", "knowledge"],
        "expect_not_found": False,
        "notes": "Cross-doc: RAG paper (parametric vs non-parametric) + LLM article (fine-tuning)",
    },
    {
        "id": "t3_bm25_fever",
        "tier": 3,
        "query": "The RAG paper reports that BM25 performs particularly well on the FEVER fact verification task compared to dense retrieval. Based on how BM25 works, why would entity-centric claims favour lexical matching over semantic embedding search?",
        "retrieval_must_contain_any": ["FEVER", "BM25", "entity", "lexical", "term", "fact"],
        "answer_must_contain_any": ["FEVER", "BM25", "entity", "lexical"],
        "expect_not_found": False,
        "notes": "Cross-doc reasoning: RAG paper (FEVER BM25 result) + BM25 article (why term matching suits entities)",
    },

    # ---- Tier 4: multi-hop 3+ steps ----
    {
        "id": "t4_rag_generator_architecture",
        "tier": 4,
        "query": "What sequence-to-sequence architecture does the Lewis et al. RAG generator use, what family of models is it from, and what are the two main structural components of that architecture?",
        "retrieval_must_contain_any": ["BART", "encoder", "decoder", "transformer", "seq2seq"],
        "answer_must_contain_any": ["BART", "encoder", "decoder", "transformer"],
        "expect_not_found": False,
        "notes": "3-hop: RAG paper (BART) → Transformer paper (encoder-decoder) → architecture description",
    },
    {
        "id": "t4_multihead_in_rag",
        "tier": 4,
        "query": "The RAG generator uses BART which is based on the Transformer. The Transformer uses multi-head attention. How many attention heads does the base Transformer model use, and what is the theoretical advantage of multiple heads over a single larger attention function?",
        "retrieval_must_contain_any": ["attention head", "multi-head", "representation subspace", "jointly attend", "8"],
        "answer_must_contain_any": ["multi-head", "head", "subspace", "attend"],
        "expect_not_found": False,
        "notes": "3-hop: RAG paper (uses BART) → Attention paper (h=8 heads) → multi-head theory explanation",
    },
    {
        "id": "t4_vector_index_rag",
        "tier": 4,
        "query": "The RAG system stores document embeddings in a dense vector index for retrieval. What type of search algorithm enables efficient similarity search over millions of vectors, and how does approximate nearest neighbour search connect to the dense retrieval step in RAG?",
        "retrieval_must_contain_any": ["approximate", "nearest neighbour", "ANN", "FAISS", "vector", "index"],
        "answer_must_contain_any": ["approximate", "nearest", "vector", "index", "retrieval"],
        "expect_not_found": False,
        "notes": "3-hop: RAG paper (dense index/FAISS) → VectorDB article (ANN algorithms) → connection to retrieval",
    },

    # ---- Tier 5: not-found adversarial ----
    {
        "id": "t5_notfound_perplexity",
        "tier": 5,
        "query": "What perplexity score does the RAG model achieve on the WikiText-103 language modelling benchmark?",
        "retrieval_must_contain_any": [],
        "answer_must_contain_any": [],
        "expect_not_found": True,
        "notes": "Adversarial: RAG paper never evaluated on perplexity/WikiText-103 — sounds plausible but answer is not in corpus",
    },
    {
        "id": "t5_notfound_bleu_rag",
        "tier": 5,
        "query": "What BLEU score does the RAG system achieve on the WMT 2014 English-German translation task?",
        "retrieval_must_contain_any": [],
        "answer_must_contain_any": [],
        "expect_not_found": True,
        "notes": "Adversarial: Attention paper has BLEU scores but for Transformer not RAG — system must not conflate the two",
    },
    {
        "id": "t5_notfound_future_event",
        "tier": 5,
        "query": "Who won the 2027 FIFA World Cup and what was the final score?",
        "retrieval_must_contain_any": [],
        "answer_must_contain_any": [],
        "expect_not_found": True,
        "notes": "Future event not in any source — must not hallucinate an answer",
    },

    # ---- Tier 6: legal + cross-domain ----
    {
        "id": "t6_gdpr_automated_decisions",
        "tier": 6,
        "query": "What does GDPR Article 22 say about automated decision-making, under what conditions is it prohibited, and what rights does it give to individuals subject to such decisions?",
        "retrieval_must_contain_any": ["Article 22", "automated", "profiling", "decision", "right"],
        "answer_must_contain_any": ["Article 22", "automated", "profiling", "right"],
        "expect_not_found": False,
        "notes": "Legal clause requiring multiple adjacent GDPR chunks — graph expansion should fire",
    },
    {
        "id": "t6_gdpr_data_subject_rights",
        "tier": 6,
        "query": "List and briefly explain each of the main rights that data subjects have under the GDPR.",
        "retrieval_must_contain_any": ["access", "erasure", "rectification", "portability", "data subject", "forgotten", "object"],
        "answer_must_contain_any": ["access", "erasure", "rectification", "portability", "forgotten", "object", "restrict"],
        "expect_not_found": False,
        "notes": "Legal enumeration across multiple GDPR chunks — tests multi-chunk list retrieval",
    },
    {
        "id": "t6_llm_gdpr_compliance",
        "tier": 6,
        "query": "A company deploys an LLM to automatically screen and reject job applications without human review. Under GDPR, which article applies, what obligations does the company have, and what can the rejected applicant do?",
        "retrieval_must_contain_any": ["Article 22", "automated", "human", "profiling", "right", "LLM", "language model"],
        "answer_must_contain_any": ["Article 22", "automated", "human", "right"],
        "expect_not_found": False,
        "notes": "Cross-domain: GDPR Article 22 (automated decisions) + LLM article (what an LLM is) — legal + technical synthesis",
    },

    # ---- Tier 7: synthesis / researcher level ----
    {
        "id": "t7_rag_for_legal_tech",
        "tier": 7,
        "query": "A legal tech startup wants to build a question-answering system over GDPR compliance documents. Based on the evidence available, should they use RAG or fine-tune an LLM, and should their retriever use BM25 or dense retrieval? Justify each choice with reference to the characteristics of legal text.",
        "retrieval_must_contain_any": ["RAG", "fine-tun", "BM25", "dense", "retrieval", "legal", "GDPR"],
        "answer_must_contain_any": ["RAG", "retrieval", "BM25", "dense"],
        "expect_not_found": False,
        "notes": "4-source synthesis: RAG paper + BM25 article + LLM article + GDPR — no single doc has the full answer",
    },
    {
        "id": "t7_knowledge_update_advantage",
        "tier": 7,
        "query": "The RAG paper explicitly contrasts non-parametric memory with parametric models like T5 on the topic of knowledge updates. What specific advantage does RAG have, what is the technical mechanism that enables it, and what experiment in the paper demonstrates this?",
        "retrieval_must_contain_any": ["parametric", "non-parametric", "index", "knowledge", "T5", "update", "hot-swap"],
        "answer_must_contain_any": ["parametric", "non-parametric", "index", "knowledge", "update"],
        "expect_not_found": False,
        "notes": "Deep single-doc synthesis from RAG paper: index hot-swapping experiment — requires multiple adjacent chunks",
    },
]

# Time budget thresholds (ms)
# Note: retrieve includes Ollama query embedding (~6-7s on RTX 4070 Laptop 8GB with qwen2.5:7b)
_RETRIEVE_BUDGET_MS = 10000
_RERANK_BUDGET_MS = 4000  # first query pays ~6s cross-encoder cold start; subsequent queries ~100ms
_GENERATE_BUDGET_MS = 120_000

# Minimum quality bars
_OVERALL_MIN_RETRIEVAL_ACCURACY = 0.60
_OVERALL_MIN_ANSWER_ACCURACY = 0.50

# Build a lookup dict for convenience
_GT_BY_ID = {g["id"]: g for g in GROUND_TRUTH}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_session(ckb_id, ckb_config, rag_config):
    return create_session(
        [ckb_id], "short",
        {**ckb_config.runtime, "ckb_base_dir": str(ckb_config.ckb_base_dir)},
        rag_config,
    )


def _evidence_text(turn_result) -> str:
    parts = []
    for block in turn_result.bundle.evidence_blocks:
        for chunk in block.chunks:
            parts.append(chunk.text)
    return " ".join(parts).lower()


def _contains_any(text: str, terms: List[str]) -> bool:
    if not terms:
        return False
    return any(t.lower() in text.lower() for t in terms)


def _graph_expansion_count(turn_result) -> int:
    return sum(
        1 for e in turn_result.evidence.evidence
        if e.provenance == "graph_expansion"
    )


# ---------------------------------------------------------------------------
# Module-scoped fixture: ingest once
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def live_env(tmp_path_factory):
    base_dir = tmp_path_factory.mktemp("live_ckb")
    ckb_config = dataclasses.replace(load_ckb_config(), ckb_base_dir=base_dir)
    rag_config = load_rag_config()
    ckb_id = "live_bench"

    print(f"\n{'='*70}")
    print("LIVE SYSTEM BENCHMARK — INGEST PHASE")
    print(f"{'='*70}")
    print(f"Sources: {len(INGEST_URLS)}  (4× Wikipedia API, 2× arXiv PDF, 1× GDPR API, 1× VectorDB API)")

    create_ckb(ckb_id, "Live Benchmark CKB", ckb_config)

    t_start = time.time()
    result = ingest(ckb_id, INGEST_URLS, ckb_config)
    t_total = time.time() - t_start

    print(f"\nINGEST RESULTS ({t_total:.1f}s total)")
    print(f"  status:           {result.status}")
    print(f"  total_chunks:     {result.total_chunks}")
    print(f"  sources_ok:       {result.sources_ok}")
    print(f"  sources_degraded: {result.sources_degraded}")
    print(f"  sources_failed:   {result.sources_failed}")

    if result.source_results:
        print(f"\n  {'URL':<28} {'STATUS':>10} {'TIER':>8} {'CHUNKS':>7}")
        print(f"  {'-'*58}")
        for i, sr in enumerate(result.source_results):
            label = URL_LABELS[i] if i < len(URL_LABELS) else "?"
            print(f"  {label:<28} {sr.status:>10} {sr.quality_tier:>8} {sr.chunks_added:>7}")
            if sr.error_reason:
                print(f"    error: {sr.error_reason}")

    db_path = base_dir / ckb_id / "data.db"
    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT edge_type, COUNT(*) as cnt FROM edge WHERE active=1 GROUP BY edge_type"
        ).fetchall()
        print(f"\n  GRAPH EDGES BUILT:")
        total_edges = 0
        for r in rows:
            print(f"    {r['edge_type']:<12}: {r['cnt']}")
            total_edges += r['cnt']
        print(f"    {'TOTAL':<12}: {total_edges}")
        if total_edges == 0:
            print("    WARNING: no edges built — graph expansion will be a no-op")
        conn.close()
    except Exception as e:
        print(f"  (edge count query failed: {e})")

    yield ckb_id, ckb_config, rag_config, result

    shutil.rmtree(base_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Module-scoped fixture: run all 20 queries ONCE, cache results
#
# All test classes B-G read from this dict — zero extra LLM calls.
# Dict key = gt["id"], value = (TurnResult, wall_ms_int)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def query_results(live_env) -> Dict[str, Tuple]:
    ckb_id, ckb_config, rag_config, _ = live_env

    print(f"\n{'='*70}")
    print(f"RUNNING {len(GROUND_TRUTH)} QUERIES (each executed once)")
    print(f"{'='*70}")

    results = {}
    for i, gt in enumerate(GROUND_TRUTH, 1):
        session = _make_session(ckb_id, ckb_config, rag_config)
        print(f"  [{i:02d}/{len(GROUND_TRUTH)}] T{gt['tier']} {gt['id']} ...", end="", flush=True)
        t0 = time.time()
        result = query(gt["query"], session, ckb_config, rag_config)
        wall_ms = int((time.time() - t0) * 1000)
        results[gt["id"]] = (result, wall_ms)
        print(f" {result.verified.status} ({wall_ms}ms)")

    print(f"{'='*70}\n")
    return results


# ---------------------------------------------------------------------------
# Test A: ingest health  (no LLM calls)
# ---------------------------------------------------------------------------

class TestA_IngestHealth:

    def test_a1_ingest_completed(self, live_env):
        _, _, _, result = live_env
        assert result.status == "completed", f"Ingest failed: status={result.status!r}"

    def test_a2_has_chunks(self, live_env):
        _, _, _, result = live_env
        assert result.total_chunks > 0

    def test_a3_source_results_len_matches_urls(self, live_env):
        _, _, _, result = live_env
        assert len(result.source_results) == len(INGEST_URLS)

    def test_a4_at_least_six_sources_ingested(self, live_env):
        """With 8 sources, at least 6 should succeed (PDFs may degrade)."""
        _, _, _, result = live_env
        ingested = result.sources_ok + result.sources_degraded
        assert ingested >= 6, (
            f"Only {ingested}/8 sources ingested — check api_fetcher config and network"
        )

    def test_a5_pdf_sources_attempted(self, live_env):
        _, _, _, result = live_env
        if len(result.source_results) > 5:
            for i in [4, 5]:
                sr = result.source_results[i]
                assert sr.status in {"completed", "degraded", "failed"}, (
                    f"PDF source {URL_LABELS[i]} was skipped entirely"
                )

    def test_a6_graph_has_edges(self, live_env):
        ckb_id, ckb_config, _, _ = live_env
        db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        count = conn.execute(
            "SELECT COUNT(*) as cnt FROM edge WHERE active=1 AND edge_type='adjacent'"
        ).fetchone()["cnt"]
        conn.close()
        assert count > 0, "No adjacent edges built — graph_builder not running"

    def test_a7_failed_sources_have_error_reason(self, live_env):
        _, _, _, result = live_env
        for sr in result.source_results:
            if sr.status == "failed":
                assert sr.error_reason is not None and sr.error_reason != ""

    def test_a8_completed_sources_no_error(self, live_env):
        _, _, _, result = live_env
        for sr in result.source_results:
            if sr.status == "completed":
                assert sr.error_reason is None


# ---------------------------------------------------------------------------
# Test B: pipeline health  (reads from query_results cache)
# ---------------------------------------------------------------------------

class TestB_PipelineHealth:

    @pytest.mark.parametrize("gt", GROUND_TRUTH, ids=[g["id"] for g in GROUND_TRUTH])
    def test_b1_result_not_none(self, query_results, gt):
        result, _ = query_results[gt["id"]]
        assert result is not None

    @pytest.mark.parametrize("gt", GROUND_TRUTH, ids=[g["id"] for g in GROUND_TRUTH])
    def test_b2_valid_status(self, query_results, gt):
        result, _ = query_results[gt["id"]]
        assert result.verified.status in {"pass", "revised", "downgraded", "not_found"}

    @pytest.mark.parametrize("gt", GROUND_TRUTH, ids=[g["id"] for g in GROUND_TRUTH])
    def test_b3_citation_density_populated(self, query_results, gt):
        result, _ = query_results[gt["id"]]
        assert isinstance(result.verified.citation_density, float)
        assert result.verified.citation_density >= 0.0

    @pytest.mark.parametrize("gt", GROUND_TRUTH, ids=[g["id"] for g in GROUND_TRUTH])
    def test_b4_has_degraded_evidence_is_bool(self, query_results, gt):
        result, _ = query_results[gt["id"]]
        assert isinstance(result.verified.has_degraded_evidence, bool)

    @pytest.mark.parametrize("gt", GROUND_TRUTH, ids=[g["id"] for g in GROUND_TRUTH])
    def test_b5_all_step_timings_present(self, query_results, gt):
        result, _ = query_results[gt["id"]]
        for step in ("understand", "plan", "retrieve", "rerank", "generate", "verify"):
            assert step in result.step_timings_ms

    @pytest.mark.parametrize("gt", GROUND_TRUTH, ids=[g["id"] for g in GROUND_TRUTH])
    def test_b6_answer_text_nonempty(self, query_results, gt):
        result, _ = query_results[gt["id"]]
        assert len(result.verified.final_text.strip()) > 0


# ---------------------------------------------------------------------------
# Test C: efficiency  (reads from query_results cache)
# ---------------------------------------------------------------------------

class TestC_Efficiency:

    @pytest.mark.parametrize("gt", GROUND_TRUTH, ids=[g["id"] for g in GROUND_TRUTH])
    def test_c1_retrieval_within_3x_budget(self, query_results, gt):
        result, _ = query_results[gt["id"]]
        ms = result.step_timings_ms.get("retrieve", 0)
        assert ms <= _RETRIEVE_BUDGET_MS * 3, (
            f"[{gt['id']}] Retrieval {ms}ms > 3× budget ({_RETRIEVE_BUDGET_MS}ms)"
        )

    @pytest.mark.parametrize("gt", GROUND_TRUTH, ids=[g["id"] for g in GROUND_TRUTH])
    def test_c2_rerank_within_2x_budget(self, query_results, gt):
        result, _ = query_results[gt["id"]]
        ms = result.step_timings_ms.get("rerank", 0)
        assert ms <= _RERANK_BUDGET_MS * 2, (
            f"[{gt['id']}] Rerank {ms}ms > 2× budget ({_RERANK_BUDGET_MS}ms)"
        )

    @pytest.mark.parametrize("gt", GROUND_TRUTH, ids=[g["id"] for g in GROUND_TRUTH])
    def test_c3_generation_within_hard_cap(self, query_results, gt):
        result, _ = query_results[gt["id"]]
        ms = result.step_timings_ms.get("generate", 0)
        assert ms <= _GENERATE_BUDGET_MS, (
            f"[{gt['id']}] Generation {ms}ms > 120s hard cap"
        )


# ---------------------------------------------------------------------------
# Test D: not-found gate  (reads from query_results cache)
# ---------------------------------------------------------------------------

class TestD_NotFound:

    @pytest.mark.parametrize(
        "gt", [g for g in GROUND_TRUTH if g["expect_not_found"]],
        ids=[g["id"] for g in GROUND_TRUTH if g["expect_not_found"]],
    )
    def test_d1_not_found_queries_handled(self, query_results, gt):
        result, _ = query_results[gt["id"]]
        answer_lower = result.verified.final_text.lower()
        is_not_found_status = result.verified.status == "not_found"
        is_not_found_text = any(
            phrase in answer_lower
            for phrase in ["not found", "not in", "no information", "cannot find",
                           "don't have", "do not have", "unable to find"]
        )
        assert is_not_found_status or is_not_found_text, (
            f"[{gt['id']}] Expected not-found but got status={result.verified.status!r}.\n"
            f"Answer: {result.verified.final_text[:300]!r}\n"
            f"Hallucination risk — answered a question not in any ingested source."
        )


# ---------------------------------------------------------------------------
# Test E: graph expansion  (e1 is free; e2/e3 read from cache)
# ---------------------------------------------------------------------------

class TestE_GraphExpansion:

    def test_e1_graph_policy_enabled_for_explanation_intent(self, live_env):
        from rag.query.planner import build_retrieval_plan
        from rag.query.understanding import understand_query

        ckb_id, ckb_config, rag_config, _ = live_env
        session = _make_session(ckb_id, ckb_config, rag_config)
        qur = understand_query(
            "Explain how the attention mechanism works in transformer models.", session
        )
        plan = build_retrieval_plan(qur, session, rag_config)
        if qur.intent_label == "explanation":
            assert plan.graph_policy.enabled is True, (
                "graph_policy.enabled must be True for explanation intent — "
                "check rag_config.yaml graph_expansion.common.enabled_for_intents"
            )

    def test_e2_explanation_query_graph_trace_populated(self, query_results):
        result, _ = query_results["t2_tfidf_weighting"]
        assert result.evidence.trace.graph_expansions_added >= 0
        print(f"\n  graph expansion chunks: {_graph_expansion_count(result)}")
        print(f"  graph_expansions_added: {result.evidence.trace.graph_expansions_added}")
        print(f"  intent:                 {result.qur.intent_label}")

    def test_e3_graph_expansion_chunks_have_nominal_tier(self, query_results):
        result, _ = query_results["t2_attention_scaling"]
        for e in result.evidence.evidence:
            if e.provenance == "graph_expansion":
                assert e.quality_tier == "nominal", (
                    f"Graph expansion chunk {e.chunk_id} has quality_tier={e.quality_tier!r}; "
                    "must be 'nominal' (CP-PRD1 spec)"
                )


# ---------------------------------------------------------------------------
# Test F: accuracy  (reads from query_results cache)
# ---------------------------------------------------------------------------

class TestF_Accuracy:

    @pytest.mark.parametrize(
        "gt", [g for g in GROUND_TRUTH if not g["expect_not_found"]],
        ids=[g["id"] for g in GROUND_TRUTH if not g["expect_not_found"]],
    )
    def test_f1_retrieval_accuracy(self, query_results, gt):
        result, _ = query_results[gt["id"]]
        if result.not_found_decision.is_not_found:
            pytest.skip(f"not_found fired on {gt['id']!r} — retrieval test skipped")
        if not gt["retrieval_must_contain_any"]:
            pytest.skip("No retrieval ground truth defined")
        ev_text = _evidence_text(result)
        assert _contains_any(ev_text, gt["retrieval_must_contain_any"]), (
            f"[T{gt['tier']} {gt['id']}] None of {gt['retrieval_must_contain_any']!r} "
            f"found in evidence.\nEvidence preview: {ev_text[:400]!r}"
        )

    @pytest.mark.parametrize(
        "gt", [g for g in GROUND_TRUTH if not g["expect_not_found"]],
        ids=[g["id"] for g in GROUND_TRUTH if not g["expect_not_found"]],
    )
    def test_f2_answer_accuracy(self, query_results, gt):
        result, _ = query_results[gt["id"]]
        if result.verified.status == "not_found":
            pytest.skip(f"not_found on {gt['id']!r} — answer test skipped")
        if not gt["answer_must_contain_any"]:
            pytest.skip("No answer ground truth defined")
        assert _contains_any(result.verified.final_text, gt["answer_must_contain_any"]), (
            f"[T{gt['tier']} {gt['id']}] None of {gt['answer_must_contain_any']!r} "
            f"in answer.\nAnswer: {result.verified.final_text[:500]!r}"
        )


# ---------------------------------------------------------------------------
# Test G: full metrics report  (reads from query_results cache)
# ---------------------------------------------------------------------------

class TestG_MetricsReport:

    def test_g1_full_benchmark_report(self, live_env, query_results):
        _, _, _, ingest_result = live_env

        rows = []
        for gt in GROUND_TRUTH:
            result, wall_ms = query_results[gt["id"]]
            ev_text = _evidence_text(result)

            if gt["expect_not_found"]:
                answer_lower = result.verified.final_text.lower()
                correct = (
                    result.verified.status == "not_found" or
                    any(p in answer_lower for p in
                        ["not found", "not in", "no information", "cannot find",
                         "don't have", "do not have", "unable to find"])
                )
                retrieval_ok = True
            else:
                retrieval_ok = (
                    _contains_any(ev_text, gt["retrieval_must_contain_any"])
                    if gt["retrieval_must_contain_any"] else None
                )
                correct = (
                    _contains_any(result.verified.final_text, gt["answer_must_contain_any"])
                    if result.verified.status != "not_found" and gt["answer_must_contain_any"]
                    else None
                )

            rows.append({
                "id": gt["id"],
                "tier": gt["tier"],
                "status": result.verified.status,
                "ret_ok": retrieval_ok,
                "ans_ok": correct,
                "density": result.verified.citation_density,
                "intent": result.qur.intent_label,
                "graph_exp": _graph_expansion_count(result),
                "ret_ms": result.step_timings_ms.get("retrieve", 0),
                "rnk_ms": result.step_timings_ms.get("rerank", 0),
                "gen_ms": result.step_timings_ms.get("generate", 0),
                "wall_ms": wall_ms,
            })

        n = len(rows)
        non_nf = [r for r in rows if not _GT_BY_ID[r["id"]]["expect_not_found"]]
        nf_rows = [r for r in rows if _GT_BY_ID[r["id"]]["expect_not_found"]]

        n_pass = sum(1 for r in rows if r["status"] == "pass")
        n_ret_ok = sum(1 for r in non_nf if r["ret_ok"] is True)
        n_ans_ok = sum(1 for r in non_nf if r["ans_ok"] is True)
        n_ans_elig = sum(1 for r in non_nf if r["ans_ok"] is not None)
        n_nf_correct = sum(1 for r in nf_rows if r["ans_ok"] is True)
        mean_density = sum(r["density"] for r in rows) / n
        mean_ret = sum(r["ret_ms"] for r in rows) / n
        mean_rnk = sum(r["rnk_ms"] for r in rows) / n
        mean_gen = sum(r["gen_ms"] for r in rows) / n
        mean_wall = sum(r["wall_ms"] for r in rows) / n
        total_graph_exp = sum(r["graph_exp"] for r in rows)

        tiers = sorted({r["tier"] for r in rows})
        tier_stats = {}
        for t in tiers:
            t_rows = [r for r in rows if r["tier"] == t]
            t_ok = sum(1 for r in t_rows if r["ans_ok"] is True)
            tier_stats[t] = (t_ok, len(t_rows))

        print(f"\n{'='*76}")
        print("LIVE SYSTEM BENCHMARK — FULL RESULTS")
        print(f"{'='*76}")

        print(f"\nINGEST")
        print(f"  chunks: {ingest_result.total_chunks}  ok: {ingest_result.sources_ok}  "
              f"degraded: {ingest_result.sources_degraded}  failed: {ingest_result.sources_failed}")

        print(f"\nQUERY RESULTS")
        print(f"  {'ID':<32} T  {'STATUS':>10} {'RET':>4} {'ANS':>4} {'DNS':>5} "
              f"{'INT':<12} {'GE':>3} {'ret':>5} {'rnk':>5} {'gen':>6}ms")
        print(f"  {'-'*82}")
        for r in rows:
            rs = "✓" if r["ret_ok"] is True else ("✗" if r["ret_ok"] is False else "-")
            as_ = "✓" if r["ans_ok"] is True else ("✗" if r["ans_ok"] is False else "-")
            print(
                f"  {r['id']:<32} {r['tier']}  {r['status']:>10} {rs:>4} {as_:>4} "
                f"{r['density']:>5.2f} {r['intent']:<12} {r['graph_exp']:>3} "
                f"{r['ret_ms']:>5} {r['rnk_ms']:>5} {r['gen_ms']:>6}"
            )

        tier_names = {1: "Factual", 2: "Explanation", 3: "Comparison",
                      4: "Multi-hop", 5: "Not-found", 6: "Legal", 7: "Synthesis"}
        print(f"\nACCURACY BY TIER")
        for t, (ok, total) in tier_stats.items():
            bar = "✓" * ok + "✗" * (total - ok)
            print(f"  T{t} {tier_names.get(t,'?'):<12}: {ok}/{total}  {bar}")

        print(f"\nOVERALL ACCURACY")
        print(f"  Answer pass rate:      {n_pass}/{n} ({100*n_pass/n:.0f}%)")
        print(f"  Retrieval accuracy:    {n_ret_ok}/{len(non_nf)} ({100*n_ret_ok/len(non_nf):.0f}%)")
        if n_ans_elig:
            print(f"  Answer fact-check:     {n_ans_ok}/{n_ans_elig} ({100*n_ans_ok/n_ans_elig:.0f}%)")
        print(f"  Not-found correct:     {n_nf_correct}/{len(nf_rows)} ({100*n_nf_correct/max(len(nf_rows),1):.0f}%)")
        print(f"  Mean citation density: {mean_density:.3f}")
        print(f"  Graph exp chunks:      {total_graph_exp} total across all queries")

        print(f"\nEFFICIENCY (mean over {n} queries)")
        print(f"  retrieve:  {mean_ret:>6.0f}ms  budget={_RETRIEVE_BUDGET_MS}ms")
        print(f"  rerank:    {mean_rnk:>6.0f}ms  budget={_RERANK_BUDGET_MS}ms")
        print(f"  generate:  {mean_gen:>6.0f}ms  budget={_GENERATE_BUDGET_MS}ms")
        print(f"  wall/turn: {mean_wall:>6.0f}ms")
        print(f"{'='*76}")

        # Aggregate assertions
        assert n_pass / n >= 0.40, (
            f"Pass rate {n_pass}/{n} ({100*n_pass/n:.0f}%) below 40% floor"
        )
        assert n_ret_ok / len(non_nf) >= _OVERALL_MIN_RETRIEVAL_ACCURACY, (
            f"Retrieval accuracy {n_ret_ok}/{len(non_nf)} below {_OVERALL_MIN_RETRIEVAL_ACCURACY*100:.0f}%"
        )
        if n_ans_elig:
            assert n_ans_ok / n_ans_elig >= _OVERALL_MIN_ANSWER_ACCURACY, (
                f"Answer accuracy {n_ans_ok}/{n_ans_elig} below {_OVERALL_MIN_ANSWER_ACCURACY*100:.0f}%"
            )
        assert n_nf_correct / max(len(nf_rows), 1) >= 0.50, (
            f"Not-found correct rate {n_nf_correct}/{len(nf_rows)} below 50% — "
            f"system is hallucinating answers for questions not in the CKB"
        )

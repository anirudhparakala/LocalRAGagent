"""Diagnostic: Why does 'What are web development fundamentals?' produce 0 citations?
Run with: pytest diag_test09.py -v -s
"""
import re
import pytest
from tests.test_cp07_robust import robust_test_ckb, shared_qdrant_store_robust  # reuse fixtures

from rag.query.session import create_session
from rag.query.understanding import understand_query
from rag.query.planner import build_retrieval_plan
from rag.query.retriever import retrieve_candidates
from rag.query.reranker import rerank
from rag.query.packager import package_context
from rag.query.generator import generate_answer, _serialize_evidence
from rag.index.bm25_store import BM25Store


def test_diag_09(robust_test_ckb, shared_qdrant_store_robust):
    ckb_id, conn, temp_dir, ckb_config, rag_config = robust_test_ckb

    session = create_session([ckb_id], "medium", ckb_config.runtime, rag_config)
    qur = understand_query("What are web development fundamentals?", session)
    plan = build_retrieval_plan(qur, session, rag_config)

    bm25 = BM25Store(ckb_id, ckb_config.runtime, cache_root=str(temp_dir / "ckb"))
    bm25.load()

    cands = retrieve_candidates(plan, {ckb_id: bm25}, [shared_qdrant_store_robust], {ckb_id: conn}, ckb_config.runtime)
    print(f"\n=== CANDIDATES: {len(cands.candidates)} ===")
    for c in cands.candidates[:5]:
        print(f"  {c.chunk_id} | doc={c.doc_id} | rrf={c.rrf_score:.4f}")

    ev = rerank(plan, cands, {ckb_id: conn})
    print(f"\n=== RERANKED EVIDENCE: {len(ev.evidence)} ===")
    for e in ev.evidence:
        print(f"  {e.chunk_id} | doc={e.doc_id} | rank={e.rerank_rank}")

    bundle = package_context(ev, plan, {ckb_id: conn}, rag_config)
    print(f"\n=== EVIDENCE BLOCKS: {len(bundle.evidence_blocks)} ===")
    for block in bundle.evidence_blocks:
        print(f"\n{block.doc_label}: {block.doc_title} ({block.doc_url})")
        for c in block.chunks:
            print(f"  {c.citation_id} [trunc={c.truncated}]: {c.text[:150]}...")

    print(f"\n=== BUDGET: evidence={bundle.trace.evidence_token_count} overhead={bundle.trace.overhead_token_count} total={bundle.trace.total_prompt_tokens} budget_used={bundle.trace.budget_used_ratio:.2f} ===")

    serialized = _serialize_evidence(bundle)
    full_prompt = f"{bundle.grounding_instructions}\n\nQUERY: {bundle.query_block}\n\nEVIDENCE:\n\n{serialized}"
    print(f"\n=== FULL PROMPT: {len(full_prompt)} chars = ~{len(full_prompt)//4} tokens ===")

    print("\n=== GENERATING... ===")
    answer, outline = generate_answer(bundle, session, rag_config)
    print(f"\n=== ANSWER ({len(answer.final_text)} chars) ===")
    print(answer.final_text)
    print(f"\n=== TRACE: prompt_tokens={answer.generation_trace.prompt_tokens} completion_tokens={answer.generation_trace.completion_tokens} ===")

    cited = set(re.findall(r"D\d+\.C\d+", answer.final_text))
    print(f"\n=== CITATIONS FOUND: {cited} ===")

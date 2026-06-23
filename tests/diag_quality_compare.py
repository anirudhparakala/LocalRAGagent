"""Quality comparison: run one full pipeline query and print the answer.

Usage (run twice — once per model config):
    python tests/diag_quality_compare.py "your query here"

Steps:
    1. Run with rag_config.yaml models.generation.model_id = "qwen2.5:14b-instruct"
       python tests/diag_quality_compare.py "What is this document about?" > out_14b.txt 2>&1
    2. Change config to "qwen2.5:7b-instruct", pull the model if needed
       python tests/diag_quality_compare.py "What is this document about?" > out_7b.txt 2>&1
    3. Compare: Get-Content out_14b.txt / Get-Content out_7b.txt
"""

import sys
import os
import tempfile
import shutil
from pathlib import Path

# Ensure src/ is on the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

QUERY = sys.argv[1] if len(sys.argv) > 1 else "What is this document about and who is mentioned?"

from rag.config import load_ckb_config, load_rag_config
from rag.db.connection import get_db
from rag.ingest.orchestrator import run_ingest
from rag.models.ids import generate_ckb_id
from rag.index.bm25_store import BM25Store
from rag.index.qdrant_store import QdrantStore
from rag.query.session import create_session
from rag.query.understanding import understand_query
from rag.query.planner import build_retrieval_plan
from rag.query.retriever import retrieve_candidates
from rag.query.reranker import rerank
from rag.query.packager import package_context
from rag.query.generator import generate_answer


def main():
    ckb_config = load_ckb_config()
    rag_config = load_rag_config()
    gen_model = rag_config.models.get("generation", {}).get("model_id", "unknown")

    print(f"{'='*70}")
    print(f"Model: {gen_model}")
    print(f"Query: {QUERY}")
    print(f"{'='*70}\n")

    temp_dir = tempfile.mkdtemp(prefix="diag_quality_")
    original_cwd = Path.cwd()

    try:
        os.chdir(temp_dir)

        ckb_id = generate_ckb_id("DiagQualityCompare")
        test_url = "https://httpbin.org/html"

        print("[setup] Running ingest...", flush=True)
        result = run_ingest(
            ckb_id=ckb_id,
            urls=[test_url],
            config=ckb_config,
            ckb_name="Diag Quality Compare CKB",
        )
        if result.status != "completed" or result.total_chunks == 0:
            print(f"[error] Ingest failed: {result.status}, chunks={result.total_chunks}")
            return

        print(f"[setup] Ingest done: {result.total_chunks} chunks\n", flush=True)

        db_path = Path("ckb") / ckb_id / "data.db"
        conn = get_db(db_path)

        bm25_store = BM25Store(ckb_id, ckb_config.runtime, cache_root=str(Path.cwd() / "ckb"))
        bm25_store.load()
        qdrant_store = QdrantStore(ckb_id, ckb_config.runtime, cache_root=str(Path.cwd() / "ckb"))

        session = create_session([ckb_id], "short", ckb_config.runtime, rag_config)
        qur = understand_query(QUERY, session)
        plan = build_retrieval_plan(qur, session, rag_config)

        print("[pipeline] Retrieving candidates...", flush=True)
        candidates = retrieve_candidates(plan, {ckb_id: bm25_store}, [qdrant_store], {ckb_id: conn}, ckb_config.runtime)
        print(f"[pipeline] {len(candidates.candidates)} candidates", flush=True)

        evidence_list = rerank(plan, candidates, {ckb_id: conn})
        print(f"[pipeline] {len(evidence_list.evidence)} evidence chunks after rerank", flush=True)

        bundle = package_context(evidence_list, plan, {ckb_id: conn}, rag_config)

        print("[pipeline] Generating answer...\n", flush=True)
        print(f"{'-'*70}")

        def on_token(t):
            print(t, end="", flush=True)

        answer, outline = generate_answer(bundle, session, rag_config, token_callback=on_token)
        print(f"\n{'-'*70}\n")

        print(f"Rerank model:      {evidence_list.trace.model_used}")
        print(f"Rerank time ms:    {evidence_list.trace.rerank_time_ms}")
        print(f"Evidence chunks:   {evidence_list.trace.output_count}")
        print(f"Outline units:     {len(outline.units)}")
        print(f"Prompt tokens:     {answer.generation_trace.prompt_tokens}")
        print(f"Completion tokens: {answer.generation_trace.completion_tokens}")
        print(f"Generation ms:     {answer.generation_trace.time_ms}")

        conn.close()

    finally:
        os.chdir(original_cwd)
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

"""
Trace Q11 end-to-end through the RAG pipeline.
Shows: reranked chunks, what makes it into the bundle, and the exact text sent to the model.
"""
import io, sys
sys.path.insert(0, ".")

from src.rag.config import CKBConfig, RAGConfig
from src.rag.db.connection import get_db
from src.rag.index.bm25_store import BM25Store
from src.rag.index.qdrant_store import QdrantStore
from src.rag.query.session import create_session
from src.rag.query.understanding import understand_query
from src.rag.query.planner import build_retrieval_plan
from src.rag.query.retriever import retrieve_candidates
from src.rag.query.reranker import rerank
from src.rag.query.packager import package_context
from src.rag.query.not_found import evaluate_not_found, prefetch_chunk_texts

import yaml
from pathlib import Path

# Load config
ckb_cfg_raw = yaml.safe_load(Path("config/ckb_config.yaml").read_text())
rag_cfg_raw = yaml.safe_load(Path("config/rag_config.yaml").read_text())
ckb_config = CKBConfig.from_dict(ckb_cfg_raw)
rag_config = RAGConfig.from_dict(rag_cfg_raw)

CKB_ID = "stress_science"
QUERY = "In the Hydra CNN, how many neurons do the fully-connected layers Fc6 and Fc7 each contain, and what does the final layer Fc8 output?"

out = io.StringIO()

session = create_session([CKB_ID], "long", ckb_config.runtime, rag_config)

db_path = ckb_config.ckb_base_dir / CKB_ID / "data.db"
conn = get_db(db_path)

bm25_store = BM25Store(CKB_ID, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
try:
    bm25_store.load()
    out.write("BM25 loaded OK\n")
except Exception as e:
    out.write(f"BM25 failed: {e} — dense-only\n")
    bm25_store = None

qdrant_store = QdrantStore(CKB_ID, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
qdrant_store.ensure_collection()

# Step 2: understand
qur = understand_query(QUERY, session)
out.write(f"\nQUR standalone: {qur.standalone_query}\n  intent: {qur.intent_label}\n")

# Step 3: plan
plan = build_retrieval_plan(qur, session, rag_config)
out.write(f"\nPlan: n_dense={plan.budgets.n_dense}  n_bm25={plan.budgets.n_bm25}  k_rerank_in={plan.rerank.k_rerank_in}  k_evidence={plan.rerank.k_evidence}\n")
out.write(f"  dense_query: {plan.query_forms.dense_query}\n")

# Step 4: retrieve
candidates = retrieve_candidates(plan, {CKB_ID: bm25_store}, qdrant_store, conn, ckb_config.runtime)
out.write(f"\nCandidates: {len(candidates.candidates)} total\n")

# Step 5: rerank
evidence = rerank(plan, candidates, conn)
out.write(f"\nReranked evidence ({len(evidence.evidence)} chunks after rerank):\n")
for i, ev in enumerate(evidence.evidence[:10]):
    out.write(f"  [{i+1}] chunk={ev.chunk_id}  score={ev.rerank_score:.3f}  doc={ev.doc_id[:12]}\n")

# Not-found gate
chunk_ids = [e.chunk_id for e in evidence.evidence]
chunk_texts = prefetch_chunk_texts(conn, chunk_ids)
nfd = evaluate_not_found(evidence, qur, rag_config.early_exits_and_not_found_policy, chunk_texts, candidate_count=len(candidates.candidates))
out.write(f"\nNot-found gate: is_not_found={nfd.is_not_found}  fired={nfd.fired_signals}  values={nfd.signal_values}\n")

# Step 6: package
bundle = package_context(evidence, plan, conn, rag_config)
out.write(f"\nBundle trace:\n")
out.write(f"  evidence_tokens={bundle.trace.evidence_token_count}\n")
out.write(f"  overhead_tokens={bundle.trace.overhead_token_count}\n")
out.write(f"  dropped={bundle.trace.dropped_chunk_ids}\n")
out.write(f"  drop_reasons={bundle.trace.drop_reasons}\n")

out.write(f"\nEvidence blocks sent to model:\n")
for block in bundle.evidence_blocks:
    title = (block.doc_title or "")[:60]
    out.write(f"\n  DOC {block.doc_label}: doc_id={block.doc_id[:16]}  title={title}\n")
    for chunk in block.chunks:
        contains_fc6 = "Fc6" in chunk.text or "512 neurons" in chunk.text or "Fc7" in chunk.text
        out.write(f"    [{chunk.citation_id}] chunk={chunk.chunk_id}  truncated={chunk.truncated}  len={len(chunk.text)}  HAS_ANSWER={contains_fc6}\n")
        if contains_fc6:
            # Show the relevant snippet
            idx = chunk.text.find("Fc6")
            if idx == -1:
                idx = chunk.text.find("512")
            snippet = chunk.text[max(0, idx-50):idx+300]
            out.write(f"    ANSWER SNIPPET: ...{snippet}...\n")
        else:
            out.write(f"    first 200 chars: {chunk.text[:200]!r}\n")

qdrant_store.close()
conn.close()

result = out.getvalue()
Path("scripts/trace_q11_result.txt").write_text(result, encoding="utf-8")
print("done — see scripts/trace_q11_result.txt")

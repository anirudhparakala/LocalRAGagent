import sys
sys.path.insert(0, "src")

from rag.query.pipeline import answer_query
print("answer_query OK")

from rag.ingest.orchestrator import run_ingest
print("run_ingest OK")

from rag.index.qdrant_store import QdrantStore
print("QdrantStore OK")

from rag.api.app import create_app
app = create_app()
print(f"FastAPI app OK — routes: {len(app.routes)}")

# spaCy warning is expected if compiled against old numpy — edge extraction just disabled

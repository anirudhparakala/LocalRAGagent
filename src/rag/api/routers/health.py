"""GET /api/health endpoint."""

import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
from fastapi import APIRouter, Request
from qdrant_client import QdrantClient

from ..models import HealthResponse

router = APIRouter()


def _check_qdrant() -> tuple[bool, str]:
    try:
        client = QdrantClient(":memory:")
        client.get_collections()
        return True, "ok"
    except Exception as e:
        return False, str(e)


def _check_ollama_embed(host: str, model: str) -> tuple[bool, str]:
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.post(
                f"{host}/api/embeddings",
                json={"model": model, "prompt": "x"},
            )
            resp.raise_for_status()
            return True, "ok"
    except Exception as e:
        return False, str(e)


def _check_ollama_generate(host: str, model: str) -> tuple[bool, str]:
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(f"{host}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            names = [m.get("name", "") for m in data.get("models", [])]
            found = any(model in name for name in names)
            return found, "ok" if found else f"model {model!r} not found in tags"
    except Exception as e:
        return False, str(e)


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request):
    ckb_config = request.app.state.ckb_config
    rag_config = request.app.state.rag_config

    ollama_host = ckb_config.runtime.get("embedding", {}).get("host", "http://localhost:11434")
    embed_model = ckb_config.runtime.get("embedding", {}).get("model_id", "snowflake-arctic-embed2:568m")
    generate_host = rag_config.models.get("generation", {}).get("host", "http://localhost:11434")
    generate_model = rag_config.models.get("generation", {}).get("model_id", "qwen2.5:14b-instruct")

    results: dict = {}

    def run_qdrant():
        results["qdrant"] = _check_qdrant()

    def run_embed():
        results["embed"] = _check_ollama_embed(ollama_host, embed_model)

    def run_generate():
        results["generate"] = _check_ollama_generate(generate_host, generate_model)

    threads = [
        threading.Thread(target=run_qdrant),
        threading.Thread(target=run_embed),
        threading.Thread(target=run_generate),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    qdrant_ok, qdrant_detail = results.get("qdrant", (False, "not run"))
    embed_ok, embed_detail = results.get("embed", (False, "not run"))
    generate_ok, generate_detail = results.get("generate", (False, "not run"))

    return HealthResponse(
        status="ok" if (qdrant_ok and embed_ok and generate_ok) else "degraded",
        qdrant=qdrant_ok,
        ollama_embed=embed_ok,
        ollama_generate=generate_ok,
        checks={
            "qdrant": qdrant_detail,
            "ollama_embed": embed_detail,
            "ollama_generate": generate_detail,
        },
    )

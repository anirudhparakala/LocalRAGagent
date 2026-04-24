# Deployment & Setup Requirements

## Hardware requirements
- GPU: 8 GB VRAM minimum (tested on RTX 4070 Laptop 8 GB)
- RAM: 16 GB recommended
- Storage: ~15 GB free (models + index data)

## Software prerequisites
- Windows 10/11
- [Ollama](https://ollama.com/download) installed
- Python 3.12 (via conda or venv)
- Node.js 18+

## Ollama models required
```
ollama pull qwen2.5:7b-instruct
ollama pull snowflake-arctic-embed2:568m
```

## Critical: Ollama must allow 2 models in VRAM simultaneously
The RAG pipeline loads both models at once (4.9 GB gen + 0.6 GB embed = 5.5 GB).
Without this, the embed model is evicted on every query, adding ~6 s per query.

**Do NOT set this system-wide** if you use Ollama for other projects.
Instead, use the startup script below which sets it only for this session.

## Python dependencies
```
pip install -r requirements.txt
```

## Startup (development)
Use `start.ps1` in the project root — it sets the Ollama env var for this session only,
then starts all three processes.

```powershell
.\start.ps1
```

Or manually in three terminals:

**Terminal 1 — Ollama (restart with 2-model limit for this project):**
```powershell
Stop-Process -Name "ollama" -ErrorAction SilentlyContinue
$env:OLLAMA_MAX_LOADED_MODELS = "2"
ollama serve
```

**Terminal 2 — Backend:**
```powershell
C:/Users/<user>/miniconda3/envs/rag_py312/python.exe -m uvicorn src.rag.api.app:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 3 — Frontend:**
```powershell
cd frontend
npm run dev
```

## Production build (frontend)
```
cd frontend
npm run build
```
Serve the `frontend/dist/` folder via any static file server or FastAPI's `StaticFiles`.

## Config files
| File | Purpose |
|------|---------|
| `config/rag_config.yaml` | Generation model, retrieval params, timeouts |
| `config/ckb_config.yaml` | Embedding model, chunking, BM25, Qdrant settings |

## Known per-machine config to check
- `config/rag_config.yaml` → `models.generation.model_id`: must be `qwen2.5:7b-instruct`
- `config/ckb_config.yaml` → `embedding.query_keep_alive`: must be `"10m"` (not `0`)
- VRAM: do not switch to any model larger than 7 GB on an 8 GB GPU

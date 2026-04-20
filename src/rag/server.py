"""Entry point: start the RAG HTTP server."""

import uvicorn
from rag.api.app import app

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

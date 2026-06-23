"""FastAPI dependency injectors."""

from fastapi import Request

from ..config import CKBConfig, RAGConfig


def get_ckb_config(request: Request) -> CKBConfig:
    return request.app.state.ckb_config


def get_rag_config(request: Request) -> RAGConfig:
    return request.app.state.rag_config

"""Ollama-backed LLM judge for semantic answer scoring.

Replaces DeepEval with direct Ollama /api/generate calls.
Three metrics: answer_relevance, faithfulness, contextual_precision.

Per BENCHMARK_SPEC.md CP-B08.
"""

import json
import logging
import time
from typing import Dict, List, Optional

import httpx

log = logging.getLogger(__name__)

# Eviction polling constants (duplicated from embedder.py — eval stack is self-contained)
_EVICT_POLL_INTERVAL_S = 0.1
_EVICT_POLL_TIMEOUT_S = 30.0

# Judge generation timeout — faithfulness prompt can be long
_JUDGE_TIMEOUT_S = 180


def _wait_for_generation_eviction(model_id: str, host: str) -> None:
    """Issue keep_alive=0 ping then poll until generation model is evicted from VRAM."""
    try:
        httpx.post(
            f"{host}/api/generate",
            json={"model": model_id, "prompt": "", "keep_alive": "0"},
            timeout=10.0,
        )
    except Exception as e:
        log.debug("Eviction ping failed (non-fatal): %s", e)

    t0 = time.monotonic()
    while (time.monotonic() - t0) < _EVICT_POLL_TIMEOUT_S:
        time.sleep(_EVICT_POLL_INTERVAL_S)
        try:
            resp = httpx.get(f"{host}/api/ps", timeout=5.0)
            if resp.status_code == 200:
                running = resp.json().get("models", [])
                names = [m.get("name", "") for m in running]
                if not any(model_id in n for n in names):
                    log.debug("Generation model %s evicted after %.1fs", model_id, time.monotonic() - t0)
                    return
        except Exception:
            pass

    log.debug("Eviction polling timed out after %.1fs — continuing", _EVICT_POLL_TIMEOUT_S)


def _ollama_generate(model_id: str, host: str, prompt: str) -> str:
    """Single /api/generate call. Returns response text or raises."""
    resp = httpx.post(
        f"{host}/api/generate",
        json={
            "model": model_id,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "10m",
        },
        timeout=_JUDGE_TIMEOUT_S,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def _parse_score(text: str) -> float:
    """Extract a 0.0–1.0 score from model response.

    Looks for a JSON {"score": X} block first, then falls back to
    finding the first float/int in the response.
    """
    # Try JSON block
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(text[start:end])
            val = float(data.get("score", -1))
            if 0.0 <= val <= 1.0:
                return val
    except Exception:
        pass

    # Fallback: first number in response
    import re
    nums = re.findall(r"\b(1\.0|0\.\d+|\d+\.\d+|[01])\b", text)
    for n in nums:
        val = float(n)
        if 0.0 <= val <= 1.0:
            return val

    return -1.0


class OllamaJudge:
    """Ollama-backed LLM judge. Replaces DeepEval dependency."""

    def __init__(self, model_id: str, host: str, timeout_s: int = _JUDGE_TIMEOUT_S) -> None:
        self.model_id = model_id
        self.host = host
        self.timeout_s = timeout_s

    def _score_answer_relevance(self, question: str, answer: str) -> float:
        prompt = f"""You are an evaluation judge. Score how relevant the answer is to the question.

Question: {question}

Answer: {answer}

Instructions:
- Score 1.0 if the answer directly addresses the question
- Score 0.5 if the answer is partially relevant
- Score 0.0 if the answer is irrelevant or refuses to answer

Respond with only a JSON object: {{"score": <value between 0.0 and 1.0>}}"""
        try:
            response = _ollama_generate(self.model_id, self.host, prompt)
            return _parse_score(response)
        except Exception as e:
            log.warning("answer_relevance judge failed: %s", e)
            return -1.0

    def _score_faithfulness(self, answer: str, context: List[str]) -> float:
        context_text = "\n\n".join(f"[Chunk {i+1}]: {c}" for i, c in enumerate(context[:5]))
        prompt = f"""You are an evaluation judge. Score how faithfully the answer is supported by the provided context chunks.

Context:
{context_text}

Answer: {answer}

Instructions:
- Score 1.0 if every factual claim in the answer is directly supported by the context
- Score 0.5 if most claims are supported but some are not
- Score 0.0 if the answer makes claims not found in or contradicted by the context

Respond with only a JSON object: {{"score": <value between 0.0 and 1.0>}}"""
        try:
            response = _ollama_generate(self.model_id, self.host, prompt)
            return _parse_score(response)
        except Exception as e:
            log.warning("faithfulness judge failed: %s", e)
            return -1.0

    def _score_contextual_precision(self, question: str, context: List[str]) -> float:
        context_text = "\n\n".join(f"[Chunk {i+1}]: {c}" for i, c in enumerate(context[:5]))
        prompt = f"""You are an evaluation judge. Score how useful the retrieved context chunks are for answering the question.

Question: {question}

Retrieved Context:
{context_text}

Instructions:
- Score 1.0 if the context chunks contain the information needed to answer the question
- Score 0.5 if the context is partially useful
- Score 0.0 if the context is irrelevant to the question

Respond with only a JSON object: {{"score": <value between 0.0 and 1.0>}}"""
        try:
            response = _ollama_generate(self.model_id, self.host, prompt)
            return _parse_score(response)
        except Exception as e:
            log.warning("contextual_precision judge failed: %s", e)
            return -1.0


def compute_semantic_scores(
    question: str,
    actual_output: str,
    expected_output: Optional[str],
    retrieval_context: List[str],
    judge: OllamaJudge,
) -> Dict[str, float]:
    """Run 3 Ollama judge prompts. Returns scores in [0.0, 1.0]; -1.0 on failure.

    Metrics:
    - answer_relevance: is the answer relevant to the question?
    - faithfulness: is every claim in the answer supported by the retrieved chunks?
    - contextual_precision: are the retrieved chunks useful for the question?

    After all three metrics, evicts the generation model to free VRAM.
    """
    # Filter empty context strings
    context = [c for c in retrieval_context if c.strip()]
    if not context:
        context = ["(no context available)"]

    answer = actual_output or ""

    scores: Dict[str, float] = {}

    # 1. Answer relevance
    scores["answer_relevance"] = judge._score_answer_relevance(question, answer)

    # 2. Faithfulness — the real citation validity check
    scores["faithfulness"] = judge._score_faithfulness(answer, context)

    # 3. Contextual precision
    scores["contextual_precision"] = judge._score_contextual_precision(question, context)

    log.debug(
        "Semantic scores: relevance=%.2f faithfulness=%.2f precision=%.2f",
        scores["answer_relevance"], scores["faithfulness"], scores["contextual_precision"],
    )

    # Free VRAM after all metrics done
    try:
        _wait_for_generation_eviction(judge.model_id, judge.host)
    except Exception:
        pass

    return scores

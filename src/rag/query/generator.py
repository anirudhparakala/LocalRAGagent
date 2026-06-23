"""Answer generation via Ollama with deterministic outline mapping.

Per CP-07, PHASE2_RAG_BUILD_SPEC.md Step 7.
"""

import httpx
import logging
import time
import re
import json
from typing import Tuple, List, Optional, Callable

from ..models.schemas import (
    ContextBundle,
    SessionState,
    GeneratedAnswer,
    AnswerOutlineMap,
    AnswerUnit,
    GenerationTrace,
    NotFoundDecision,
)


logger = logging.getLogger(__name__)

_RETRY_SLEEP_S: float = 1.0  # GAP-09: monkeypatchable sleep between 500 retries


class GenerationError(Exception):
    """Raised when generation fails."""
    pass


def generate_answer(
    bundle: ContextBundle,
    session: SessionState,
    rag_config,
    not_found_decision: Optional[NotFoundDecision] = None,
    token_callback: Optional[Callable[[str], None]] = None,
) -> Tuple[GeneratedAnswer, AnswerOutlineMap]:
    """Generate answer via Ollama with deterministic outline mapping.

    Per CP-07 C4: generator serializes evidence and calls Ollama.
    Per CP-07 P4: AnswerOutlineMap is built via deterministic post-processing.
    Per spec_patch_latency L-1: streaming generation with optional token callback.
    Per CP-15: not_found_decision short-circuits generation when is_not_found=True.

    Args:
        bundle: ContextBundle from packager
        session: SessionState
        rag_config: RAGConfig dict (models.generation)
        not_found_decision: Optional NotFoundDecision; if is_not_found=True, skips Ollama.
        token_callback: Optional callback called with each token fragment as it arrives.
                        If None, streaming is still used internally but tokens are accumulated silently.

    Returns:
        (GeneratedAnswer, AnswerOutlineMap)

    Raises:
        GenerationError: On Ollama API failure
    """
    # CP-15: Short-circuit on not-found decision
    if not_found_decision is not None and not_found_decision.is_not_found:
        empty_outline = AnswerOutlineMap(units=[])
        return (
            GeneratedAnswer(
                final_text="Not found in selected sources",
                outline_map=empty_outline,
                generation_trace=GenerationTrace(
                    model_id="none",
                    prompt_tokens=0,
                    completion_tokens=0,
                    time_ms=0,
                    temperature=0.0,
                ),
            ),
            empty_outline,
        )

    start_time = time.time()

    # 1. Serialize evidence
    serialized_evidence = _serialize_evidence(bundle)

    # 2. Assemble prompt and system prompt separately.
    # grounding_instructions go into the Ollama `system` field so qwen2.5-instruct
    # receives them in the <|im_start|>system position — the position the model was
    # fine-tuned to treat as authoritative.  Mixing them into the user `prompt` field
    # caused the model to deprioritize the citation rules for well-known topics.
    system_prompt = bundle.grounding_instructions
    full_prompt = (
        f"QUERY: {bundle.query_block}\n\n"
        f"EVIDENCE (cite every claim with the [D#.C#] tag shown before each passage):\n\n"
        f"{serialized_evidence}"
    )

    # 3. Get generation config (rag_config is RAGConfig dataclass)
    gen_config = rag_config.models.get("generation", {})
    ollama_host = gen_config.get("host", "http://localhost:11434")
    model_id = gen_config.get("model_id", "qwen2.5:14b-instruct")
    decoding = gen_config.get("decoding", {})
    temperature = decoding.get("temperature", 0.1)
    top_p = decoding.get("top_p", 0.9)
    repeat_penalty = decoding.get("repeat_penalty", 1.1)

    # Determine max_tokens based on answer_mode
    max_tokens = (
        decoding.get("max_tokens_short", 1024)
        if session.answer_mode == "short"
        else decoding.get("max_tokens_long", 3072)
    )

    # 4. Token safety check (defensive)
    chars_per_token = rag_config.token_estimation.get("chars_per_token", 4)
    estimated_prompt_tokens = len(system_prompt + full_prompt) // chars_per_token
    context_window = gen_config.get("context_window", 8192)
    ctx_output_reserve = rag_config.context_packaging_budgets.get("ratios", {}).get("ctx_output_reserve_ratio", 0.25)
    ctx_safety_buffer = rag_config.context_packaging_budgets.get("ratios", {}).get("ctx_safety_buffer_ratio", 0.10)
    max_prompt_tokens = int(context_window * (1 - ctx_output_reserve - ctx_safety_buffer))

    if estimated_prompt_tokens > max_prompt_tokens:
        # Log warning but proceed (packager should have already enforced budget)
        logger.warning(
            "Prompt token estimate %d exceeds budget %d (defensive check)",
            estimated_prompt_tokens,
            max_prompt_tokens,
        )

    # 5. Call Ollama /api/generate with streaming
    # L-2: Dynamic num_ctx (right-size KV cache to actual prompt + output)
    actual_num_ctx = estimated_prompt_tokens + max_tokens + 256  # 256 = safety padding
    actual_num_ctx = min(actual_num_ctx, context_window)  # Clamp to model max
    actual_num_ctx = ((actual_num_ctx + 255) // 256) * 256  # Round up to nearest 256

    # L-4: Streaming-aware timeouts (per-read, not total)
    timeouts_config = gen_config.get("timeouts", {})
    connect_timeout = timeouts_config.get("connect_s", 10.0)
    read_timeout = timeouts_config.get("read_s", 30.0)

    timeout = httpx.Timeout(
        connect=connect_timeout,
        read=read_timeout,
        write=10.0,
        pool=10.0,
    )

    # L-3: keep_alive for VRAM sequencing
    keep_alive = gen_config.get("keep_alive", "10m")

    try:
        # L-1: Streaming generation — httpx.Client kept outside retry loop (GAP-09)
        with httpx.Client(timeout=timeout) as client:
            final_text = None
            prompt_tokens = 0
            completion_tokens = 0

            for attempt in range(2):
                with client.stream(
                    "POST",
                    f"{ollama_host}/api/generate",
                    json={
                        "model": model_id,
                        "system": system_prompt,
                        "prompt": full_prompt,
                        "stream": True,
                        "keep_alive": keep_alive,
                        "options": {
                            "temperature": temperature,
                            "top_p": top_p,
                            "repeat_penalty": repeat_penalty,
                            "num_predict": max_tokens,
                            "num_ctx": actual_num_ctx,
                        },
                    },
                ) as response:
                    # Check status before reading body (GAP-09)
                    if response.status_code == 500:
                        if attempt < 1:
                            logger.warning(
                                "Ollama /api/generate returned 500 (attempt %d); retrying in %.1fs",
                                attempt + 1, _RETRY_SLEEP_S,
                            )
                            time.sleep(_RETRY_SLEEP_S)
                            continue
                        else:
                            raise GenerationError(
                                f"Ollama /api/generate returned 500 after {attempt + 1} attempt(s)"
                            )

                    if response.status_code >= 400:
                        # 4xx — no retry; let httpx raise and convert below
                        response.raise_for_status()

                    # 2xx — read stream
                    fragments = []
                    for line in response.iter_lines():
                        if not line:
                            continue

                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            logger.warning("Skipping malformed JSON line from Ollama stream: %r", line[:120])
                            continue
                        token = chunk.get("response", "")

                        # Call token callback if provided
                        if token and token_callback:
                            try:
                                token_callback(token)
                            except Exception:
                                logger.warning("token_callback raised; disabling for this turn", exc_info=True)
                                token_callback = None  # disable for remainder of this generation

                        fragments.append(token)

                        if chunk.get("done"):
                            prompt_tokens = chunk.get("prompt_eval_count", 0)
                            completion_tokens = chunk.get("eval_count", 0)

                    final_text = "".join(fragments)
                    break  # success

            if final_text is None:
                raise GenerationError("Ollama /api/generate failed after 2 attempt(s)")

    except GenerationError:
        raise
    except httpx.HTTPError as e:
        # Try to extract error details from response body
        error_detail = str(e)
        try:
            if hasattr(e, 'response') and e.response is not None:
                error_body = e.response.text
                if error_body:
                    error_detail = f"{e} - Response: {error_body[:500]}"
        except Exception:
            pass  # Fallback to original error message
        raise GenerationError(f"Ollama /api/generate failed: {error_detail}") from e

    # 6. Build AnswerOutlineMap via deterministic post-processing
    outline_map = _build_outline_map(final_text, session.answer_mode, bundle)

    # 7. Trace
    elapsed_ms = int((time.time() - start_time) * 1000)
    trace = GenerationTrace(
        model_id=model_id,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        time_ms=elapsed_ms,
        temperature=temperature,
    )

    answer = GeneratedAnswer(
        final_text=final_text,
        outline_map=outline_map,
        generation_trace=trace,
    )

    return answer, outline_map


def _serialize_evidence(bundle: ContextBundle) -> str:
    """Serialize evidence blocks to text.

    Per CP-07 C4 evidence serialization format.

    Args:
        bundle: ContextBundle

    Returns:
        Serialized evidence string
    """
    lines = []

    for block in bundle.evidence_blocks:
        # Doc header
        lines.append(f"[{block.doc_label}] {block.doc_title} ({block.doc_url})")

        # Chunks
        for chunk in block.chunks:
            # Heading context if present
            if chunk.heading_path:
                heading_suffix = f" (§{chunk.heading_path[-1]})"
            else:
                heading_suffix = ""

            lines.append(f"  [{chunk.citation_id}]{heading_suffix} {chunk.text}")

        # Blank line between docs
        lines.append("")

    return "\n".join(lines)


def _build_outline_map(
    final_text: str,
    answer_mode: str,
    bundle: ContextBundle,
) -> AnswerOutlineMap:
    """Build AnswerOutlineMap via deterministic post-processing.

    Per CP-07 P4 algorithm:
    1. Split final_text into units (bullets for short, paragraphs for long)
    2. Extract citation_ids per unit (regex D\\d+\\.C\\d+)
    3. Map citation_ids to chunk_ids via bundle.citation_index
    4. Entity extraction deferred to CP-19

    Args:
        final_text: Generated text
        answer_mode: "short" or "long"
        bundle: ContextBundle (for citation_index mapping)

    Returns:
        AnswerOutlineMap
    """
    # Build citation_id -> chunk_id mapping
    citation_to_chunk = {
        entry.citation_id: entry.chunk_id
        for entry in bundle.citation_index
    }

    # 1. Split into units
    if answer_mode == "short":
        # Split by bullet markers
        # Matches "- ", "* ", "1. ", "2. ", etc.
        bullet_pattern = r"^[\s]*[-*\u2022]|\d+\."
        lines = final_text.split("\n")
        units_text = []
        current_unit = []

        for line in lines:
            if re.match(bullet_pattern, line.strip()):
                if current_unit:
                    units_text.append("\n".join(current_unit))
                current_unit = [line]
            else:
                if current_unit:
                    current_unit.append(line)

        if current_unit:
            units_text.append("\n".join(current_unit))

        unit_type = "bullet"

    else:
        # Split by paragraph breaks
        units_text = [p.strip() for p in final_text.split("\n\n") if p.strip()]
        unit_type = "paragraph"

    # 2. Extract citations and build units
    units = []
    for idx, text in enumerate(units_text):
        # Extract citation IDs
        citation_ids = re.findall(r"D\d+\.C\d+", text)

        # Map to chunk_ids
        chunk_ids = []
        for cid in citation_ids:
            chunk_id = citation_to_chunk.get(cid)
            if chunk_id:
                chunk_ids.append(chunk_id)

        # Text snippet (first 200 chars)
        text_snippet = text[:200] if len(text) > 200 else text

        units.append(AnswerUnit(
            unit_index=idx,
            unit_type=unit_type,
            text_snippet=text_snippet,
            citation_ids=citation_ids,
            chunk_ids=chunk_ids,
            entities=[],  # Deferred to CP-19
        ))

    return AnswerOutlineMap(units=units)

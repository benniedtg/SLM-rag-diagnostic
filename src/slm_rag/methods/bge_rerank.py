"""BGE-reranker-v2 baseline — external cross-encoder reranking."""

from __future__ import annotations

from typing import TYPE_CHECKING

from slm_rag.generate import build_prompt, extract_answer, generate

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512)
    return _reranker


def run(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    query: str,
    passages: list[str],
    dataset: str,
    max_new_tokens: int = 100,
) -> dict:
    """Rerank with BGE-reranker-v2-m3, generate on reordered context."""
    scores = _get_reranker().predict([(query, p) for p in passages]).tolist()
    ranked = [p for _, p in sorted(zip(scores, passages), key=lambda x: -x[0])]

    prompt = build_prompt(query, "\n\n".join(p.strip() for p in ranked), dataset)
    raw = generate(model, tokenizer, prompt, max_new_tokens)

    return {
        "method": "bge_rerank",
        "raw_output": raw,
        "answer": extract_answer(raw),
        "tokens_retained": len(ranked),
        "scores": scores,
    }

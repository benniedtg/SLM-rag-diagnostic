"""Vanilla RAG baseline — no reranking, no reshaping."""

from __future__ import annotations

from typing import TYPE_CHECKING

from slm_rag.generate import build_prompt, extract_answer, generate

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


def run(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    query: str,
    context: str,
    dataset: str,
    max_new_tokens: int = 100,
) -> dict:
    """Vanilla RAG: feed context as-is and generate."""
    prompt = build_prompt(query, context, dataset)
    raw = generate(model, tokenizer, prompt, max_new_tokens)
    return {
        "method": "vanilla",
        "raw_output": raw,
        "answer": extract_answer(raw),
        "tokens_retained": None,
    }

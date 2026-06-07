"""RH-ACR method — Pass 1 (score) → reshape → Pass 2 (generate)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from slm_rag.generate import build_prompt, extract_answer, generate
from slm_rag.reshape import adaptive_tau, reshape_context
from slm_rag.scorer import score_passages

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


def run(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    query: str,
    passages: list[str],
    dataset: str,
    retrieval_heads: dict[int, list[int]],
    num_layers: int,
    tau_drop_multiplier: float = 0.5,
    max_k: int = 999,
    max_new_tokens: int = 100,
) -> dict:
    """Full RH-ACR pipeline.

    Pass 1: score passages via retrieval-head attention.
    Reshape: drop low-scoring passages + serpentine reorder survivors.
    Pass 2: greedy generation on rewritten context.

    tau_drop_multiplier swept in {0, 0.25, 0.5, 1.0}; multiplier=0 = reorder-only ablation.
    """
    scores = score_passages(model, tokenizer, query, passages, retrieval_heads, num_layers)

    tau = adaptive_tau(scores, tau_drop_multiplier)
    reordered = reshape_context(passages, scores, tau_drop=tau, max_k=max_k)

    if not reordered:
        # reordered = passages  # fallback: keep all if threshold dropped everything
        top_idx = scores.index(max(scores))
        reordered = [passages[top_idx]]
        
    rewritten_context = "\n\n".join(p.strip() for p in reordered)
    prompt = build_prompt(query, rewritten_context, dataset)
    raw = generate(model, tokenizer, prompt, max_new_tokens)

    return {
        "method": "ours",
        "raw_output": raw,
        "answer": extract_answer(raw),
        "tokens_retained": len(reordered),
        "scores": scores,
        "tau_drop": tau,
        "tau_multiplier": tau_drop_multiplier,
    }

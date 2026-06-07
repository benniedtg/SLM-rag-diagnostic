"""Pass 2: greedy generation for RH-ACR and all baselines (D6, D16)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

# Single zero-shot template per dataset — isolates noise effects from prompt-engineering variance
_PROMPT_TEMPLATES = {
    "hotpotqa": (
        "Answer the question based on the provided context. "
        "If the context does not contain the answer, say 'I cannot answer this question.'\n\n"
        "Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    ),
    "popqa": (
        "Answer the question based on the provided context. "
        "If the context does not contain the answer, say 'I cannot answer this question.'\n\n"
        "Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    ),
    "musique": (
        "Answer the question based on the provided context. "
        "If the context does not contain the answer, say 'I cannot answer this question.'\n\n"
        "Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    ),
}


def build_prompt(query: str, context: str, dataset: str) -> str:
    template = _PROMPT_TEMPLATES.get(dataset, _PROMPT_TEMPLATES["hotpotqa"])
    return template.format(context=context, query=query)


def generate(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    prompt: str,
    max_new_tokens: int = 100,
) -> str:
    """Greedy generation pass (Pass 2) — T=0, max_new_tokens=100 (D16).

    Args:
        model:          Loaded SLM (4-bit NF4, on GPU).
        tokenizer:      Corresponding tokenizer.
        prompt:         Fully-formatted prompt string.
        max_new_tokens: Token budget.

    Returns:
        Decoded new tokens only, stripped.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    return tokenizer.decode(output_ids[0, input_len:], skip_special_tokens=True).strip()


def extract_answer(raw_output: str) -> str:
    """Strip reasoning prefaces and return the terminal answer span.

    Used in post-processing before EM/F1 evaluation.
    """
    raw = raw_output.strip()
    for prefix in (
        "the answer is",
        "based on the context,",
        "according to the context,",
        "the context states that",
        "therefore,",
        "so,",
    ):
        if raw.lower().startswith(prefix):
            raw = raw[len(prefix):].lstrip(",. ").strip()
            break

    for sep in (".", "\n"):
        if sep in raw:
            candidate = raw.split(sep)[0].strip()
            if candidate:
                return candidate

    return raw

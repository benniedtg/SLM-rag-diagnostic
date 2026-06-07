"""Chain-of-Note baseline (Yu et al. 2024) — prompting-only defense.

max_new_tokens is set to 512 (not 100) because CoT generates a per-passage
reading note before the final answer.  At L=8K with ~20 passages, notes alone
consume ~300 tokens; capping at 100 would cut off the output before the answer
is ever printed, creating a strawman baseline.  512 gives comfortable headroom
even at L=32K.  This is documented in the experimental setup.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from slm_rag.generate import extract_answer, generate

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

# CoT zero-shot template: model writes a reading note per passage before answering.
_COT_TEMPLATE = (
    "Read the following context carefully. For each passage, write a brief note "
    "about whether it is relevant to answering the question. "
    "Then provide your final answer on a new line starting with 'Answer:'.\n\n"
    "Context:\n{context}\n\n"
    "Question: {query}\n\n"
    "Notes and Answer:"
)

# CoT needs more output tokens than vanilla/ours to write notes + answer.
_COT_MAX_NEW_TOKENS = 512


def run(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    query: str,
    context: str,
    dataset: str,
    max_new_tokens: int = _COT_MAX_NEW_TOKENS,
) -> dict:
    """Chain-of-Note: same input context as vanilla, reasoning-eliciting prompt."""
    con_budget = max(max_new_tokens, 1024)
    prompt = _COT_TEMPLATE.format(context=context, query=query)
    raw = generate(model, tokenizer, prompt, con_budget)

    return {
        "method": "cot",
        "raw_output": raw,
        "answer": _extract_cot_answer(raw),
        "tokens_retained": None,
    }


def _extract_cot_answer(raw: str) -> str:
    """Extract the final answer from CoT output.

    Looks for 'Answer:' prefix first; falls back to generic extract_answer.
    """
    for line in raw.split("\n"):
        line = line.strip()
        if line.lower().startswith("answer:"):
            candidate = line[len("answer:"):].strip()
            if candidate:
                return candidate
    return extract_answer(raw)

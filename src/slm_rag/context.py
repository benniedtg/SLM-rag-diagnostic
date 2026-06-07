"""(L, rho, pi, tau)-conditioned context assembly for RH-ACR experiments."""

from __future__ import annotations

import random
from typing import Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

Position = Literal["begin", "middle", "end"]
DistractorType = Literal["hard_neg", "random"]


def assemble(
    query: str,
    gold_passages: list[str],
    distractor_pool: list[str],
    target_length: int,
    rho: float,
    pi: Position,
    tau: DistractorType,
    tokenizer: "PreTrainedTokenizerBase",
    *,
    rng: random.Random | None = None,
    tolerance: float = 0.05,
) -> tuple[str, list[str]]:
    """Assemble a context window matching (L, rho, pi, tau) experimental conditions.

    Places gold passage(s) at position pi, fills remaining slots with
    distractors of type tau up to density rho, then truncates to
    target_length + tolerance*target_length tokens.

    Args:
        query:           Query string (not included in the returned context).
        gold_passages:   Gold evidence passages (1 for single-hop, 2 for multi-hop).
        distractor_pool: Candidate distractors (pre-filtered for type tau by caller).
        target_length:   Target context token count L.
        rho:             Distractor density in [0, 1].
        pi:              Gold passage position: "begin", "middle", or "end".
        tau:             Distractor type tag (informational).
        tokenizer:       Model tokenizer for token counting and truncation.
        rng:             Seeded RNG for reproducibility (default: unseeded).
        tolerance:       Acceptable relative deviation from target_length.

    Returns:
        (context_string, ordered_passage_list)
    """
    if rng is None:
        rng = random.Random()

    # Fill distractor token budget to rho * target_length tokens so that
    # large-L cells (32K) actually contain ~32K tokens of content.
    # Passage-count ratio alone (n_distractor = n_gold * rho/(1-rho)) yields
    # only ~2 distractors for HotpotQA regardless of L, capping every cell
    # at ~400 tokens and destroying the length dimension of the factorial.
    n_gold = len(gold_passages)
    if rho > 0:
        shuffled_pool = list(distractor_pool)
        rng.shuffle(shuffled_pool)
        selected: list[str] = []
        dist_tokens = 0
        target_dist_tokens = int(rho * target_length)
        for p in shuffled_pool:
            p_len = len(tokenizer.encode(p, add_special_tokens=False))
            selected.append(p)
            dist_tokens += p_len
            if dist_tokens >= target_dist_tokens:
                break
    else:
        selected = []
    ordered = _place_passages(gold_passages, selected, pi, rng)
    context_str = _join_passages(ordered)
    context_str = _fit_to_length(context_str, target_length, tokenizer, tolerance)

    return context_str, ordered


def _place_passages(
    gold: list[str],
    distractors: list[str],
    pi: Position,
    rng: random.Random,
) -> list[str]:
    shuffled = list(distractors)
    rng.shuffle(shuffled)
    n_d = len(shuffled)

    if n_d == 0:
        return list(gold)
    if pi == "begin":
        return list(gold) + shuffled
    elif pi == "end":
        return shuffled + list(gold)
    else:  # middle
        mid = n_d // 2
        return shuffled[:mid] + list(gold) + shuffled[mid:]


def _join_passages(passages: list[str]) -> str:
    return "\n\n".join(p.strip() for p in passages)


def _fit_to_length(
    text: str,
    target_length: int,
    tokenizer: "PreTrainedTokenizerBase",
    tolerance: float,
) -> str:
    """Truncate text so token count <= target_length * (1 + tolerance).

    Does not pad — padding would introduce uninformative tokens that bias
    attention scores.
    """
    hi = int(target_length * (1.0 + tolerance))
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= hi:
        return text
    return tokenizer.decode(tokens[:hi], skip_special_tokens=True)


def token_count(text: str, tokenizer: "PreTrainedTokenizerBase") -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))

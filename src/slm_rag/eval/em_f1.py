"""EM and token-level F1 (SQuAD-style)."""

from __future__ import annotations

import string
from collections import Counter


def _normalize(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def exact_match(pred: str, gold: str) -> int:
    return int(_normalize(pred) == _normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = _normalize(pred).split()
    gold_tokens = _normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_common = sum(common.values())
    if num_common == 0:
        return 0.0
    precision = num_common / len(pred_tokens)
    recall = num_common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def score_record(pred: str, gold: str) -> tuple[int, float]:
    """Return (exact_match, token_f1) for a single prediction."""
    pred = pred or ""
    gold = gold or ""
    return exact_match(pred, gold), token_f1(pred, gold)

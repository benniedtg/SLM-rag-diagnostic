"""DeBERTa-v3-large NLI faithfulness scorer (D13).

Used on a 20% stratified sub-sample of high-rho / middle-pi cells.

Faithfulness check:
    premise   = raw_output (what the model generated)
    hypothesis = gold answer
    faithful   = NLI label is 'entailment'

Uses the text-classification pipeline with a text pair so the cross-encoder
sees (premise, hypothesis) together — NOT zero-shot-classification, which
would ignore the hypothesis and score against the literal label words.
"""

from __future__ import annotations

_pipeline = None

# cross-encoder/nli-deberta-v3-large label mapping (from model config):
#   LABEL_0 → contradiction, LABEL_1 → entailment, LABEL_2 → neutral
_ENTAILMENT_LABELS = {"entailment", "LABEL_1"}


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from transformers import pipeline
        _pipeline = pipeline(
            "text-classification",
            model="cross-encoder/nli-deberta-v3-large",
            device=0,
            top_k=None,           # return all labels with scores
            truncation=True,
            max_length=512,
        )
    return _pipeline


def score_faithfulness(records: list[dict]) -> dict[str, bool]:
    """Return {config_hash: is_faithful} for each record.

    Faithful = the model's raw output entails the gold answer.
    """
    pipe = _get_pipeline()
    result: dict[str, bool] = {}

    for rec in records:
        premise = (rec.get("raw_output") or "").strip()
        hypothesis = (rec.get("gold") or "").strip()
        if not premise or not hypothesis:
            result[rec["config_hash"]] = False
            continue

        # Pipeline input: sequence pair (premise, hypothesis)
        out = pipe({"text": premise, "text_pair": hypothesis})
        # out is a list of {"label": ..., "score": ...} dicts (top_k=None)
        top = max(out, key=lambda x: x["score"])
        result[rec["config_hash"]] = top["label"] in _ENTAILMENT_LABELS

    return result

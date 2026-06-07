"""Drop + serpentine reorder for context reshaping (RH-ACR action surface)."""

from __future__ import annotations


def reshape_context(
    passages: list[str],
    scores: list[float],
    tau_drop: float,
    max_k: int,
) -> list[str]:
    """Drop low-scoring passages and serpentine-place survivors.

    High-score passages land at both ends (attention-strong positions);
    low-score passages land in the middle.  This directly counteracts the
    'lost-in-the-middle' positional bias (Liu et al. 2024).

    Args:
        passages: Ordered list of passage strings.
        scores:   Corresponding attention scores (same length as passages).
        tau_drop: Minimum score threshold.  Passages with score < tau_drop
                  are dropped entirely.  Use tau_drop=0 for reorder-only ablation.
        max_k:    Maximum number of passages to keep (token-budget cap).

    Returns:
        Reordered passage list, length <= max_k.
    """
    if len(passages) != len(scores):
        raise ValueError("passages and scores must have the same length")

    kept = [(p, s) for p, s in zip(passages, scores) if s >= tau_drop]
    kept.sort(key=lambda x: -x[1])   # descending by score
    kept = kept[:max_k]

    n = len(kept)
    if n == 0:
        return []

    out: list[str | None] = [None] * n
    left, right = 0, n - 1
    for i, (p, _) in enumerate(kept):
        if i % 2 == 0:
            out[left] = p
            left += 1
        else:
            out[right] = p
            right -= 1

    return out  # type: ignore[return-value]


def adaptive_tau(scores: list[float], multiplier: float) -> float:
    """Compute adaptive drop threshold as multiplier x mean(scores).

    Multiplier swept in {0, 0.25, 0.5, 1.0}; multiplier=0 = reorder-only ablation.
    """
    if not scores:
        return 0.0
    return multiplier * (sum(scores) / len(scores))

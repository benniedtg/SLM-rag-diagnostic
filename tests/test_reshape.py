"""Smoke tests for reshape_context (D7: drop + serpentine reorder)."""

import pytest
from slm_rag.reshape import adaptive_tau, reshape_context


def _make_passages(n: int) -> list[str]:
    return [f"passage_{i}" for i in range(n)]


def _make_scores(n: int) -> list[float]:
    """Scores descending: 1.0, ..., 0.0 normalised over n passages."""
    return [(n - 1 - i) / max(n - 1, 1) for i in range(n)]


class TestReshapeContext:
    def test_top1_at_begin_top2_at_end(self):
        passages = _make_passages(10)
        scores = _make_scores(10)
        result = reshape_context(passages, scores, tau_drop=0.0, max_k=10)
        assert result[0] == "passage_0", "highest-score passage must be at position 0"
        assert result[-1] == "passage_1", "second-highest must be at last position"

    def test_low_score_in_middle(self):
        passages = _make_passages(10)
        scores = _make_scores(10)
        result = reshape_context(passages, scores, tau_drop=0.0, max_k=10)
        mid = len(result) // 2
        assert "passage_9" in result[mid - 2 : mid + 2], "lowest-score passage should land near middle"

    def test_drop_below_threshold(self):
        passages = ["keep_A", "keep_B", "drop_C"]
        scores = [0.9, 0.8, 0.1]
        result = reshape_context(passages, scores, tau_drop=0.5, max_k=10)
        assert "drop_C" not in result
        assert len(result) == 2

    def test_max_k_cap(self):
        passages = _make_passages(10)
        scores = _make_scores(10)
        result = reshape_context(passages, scores, tau_drop=0.0, max_k=4)
        assert len(result) == 4

    def test_empty_after_drop(self):
        result = reshape_context(["a", "b"], [0.1, 0.2], tau_drop=1.0, max_k=10)
        assert result == []

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError):
            reshape_context(["a", "b"], [0.5], tau_drop=0.0, max_k=10)

    def test_single_passage(self):
        assert reshape_context(["only"], [0.7], tau_drop=0.0, max_k=5) == ["only"]

    def test_tau_zero_keeps_all(self):
        passages = _make_passages(5)
        scores = [0.0, 0.1, 0.2, 0.3, 0.4]
        result = reshape_context(passages, scores, tau_drop=0.0, max_k=10)
        assert len(result) == 5


class TestAdaptiveTau:
    def test_multiplier_zero_returns_zero(self):
        assert adaptive_tau([0.2, 0.4, 0.6], multiplier=0.0) == 0.0

    def test_multiplier_one_returns_mean(self):
        scores = [0.2, 0.4, 0.6]
        assert abs(adaptive_tau(scores, 1.0) - sum(scores) / len(scores)) < 1e-9

    def test_empty_scores_returns_zero(self):
        assert adaptive_tau([], multiplier=0.5) == 0.0

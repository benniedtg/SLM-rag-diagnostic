"""Smoke tests for context assembly (D2 verification criteria)."""

from __future__ import annotations

import random
from unittest.mock import MagicMock

from slm_rag.context import assemble, token_count


def _mock_tokenizer() -> MagicMock:
    """Tokenizer mock: 1 word = 1 token for easy arithmetic."""
    tok = MagicMock()

    def encode(text, add_special_tokens=False):
        return list(range(len(text.split())))

    def decode(token_ids, skip_special_tokens=True):
        return " ".join(f"w{i}" for i in range(len(token_ids)))

    tok.encode.side_effect = encode
    tok.decode.side_effect = decode
    return tok


def _words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}_{i}" for i in range(n))


def _passages(n: int, words_each: int = 50) -> list[str]:
    return [_words(words_each, prefix=f"p{i}") for i in range(n)]


class TestAssemblePosition:
    def test_gold_at_begin(self):
        gold = ["GOLD"]
        dist = _passages(4)
        _, ordered = assemble("Q", gold, dist, 10000, 0.5, "begin", "hard_neg",
                               _mock_tokenizer(), rng=random.Random(0))
        assert ordered[0] == "GOLD"

    def test_gold_at_end(self):
        gold = ["GOLD"]
        dist = _passages(4)
        _, ordered = assemble("Q", gold, dist, 10000, 0.5, "end", "hard_neg",
                               _mock_tokenizer(), rng=random.Random(0))
        assert ordered[-1] == "GOLD"

    def test_gold_not_at_edges_for_middle(self):
        # rho=0.75: n_distractor = round(1 * 0.75 / 0.25) = 3 → 4 total passages
        gold = ["GOLD"]
        dist = _passages(4)
        _, ordered = assemble("Q", gold, dist, 10000, 0.75, "middle", "hard_neg",
                               _mock_tokenizer(), rng=random.Random(0))
        assert len(ordered) >= 3, "need at least 3 passages for a meaningful middle"
        assert ordered[0] != "GOLD" and ordered[-1] != "GOLD"

    def test_rho_zero_returns_only_gold(self):
        gold = ["GOLD"]
        _, ordered = assemble("Q", gold, _passages(5), 10000, 0.0, "begin", "random",
                               _mock_tokenizer())
        assert ordered == gold, "rho=0 must produce no distractors"

    def test_multihop_gold_at_begin(self):
        gold = ["GOLD_A", "GOLD_B"]
        dist = _passages(6)
        _, ordered = assemble("Q", gold, dist, 10000, 0.5, "begin", "hard_neg",
                               _mock_tokenizer(), rng=random.Random(0))
        assert ordered[0] == "GOLD_A" and ordered[1] == "GOLD_B"


class TestTokenBudget:
    def test_truncation_respects_tolerance(self):
        # 20 passages × 100 words = 2000 tokens before truncation
        gold = [_words(100, "gold")]
        dist = [_words(100, f"d{i}") for i in range(19)]
        target = 500
        context_str, _ = assemble("Q", gold, dist, target, 0.5, "begin", "hard_neg",
                                   _mock_tokenizer(), tolerance=0.05)
        n_tokens = token_count(context_str, _mock_tokenizer())
        assert n_tokens <= int(target * 1.05) + 2

    def test_short_context_not_padded(self):
        gold = [_words(10, "gold")]
        target = 500
        context_str, _ = assemble("Q", gold, [], target, 0.0, "begin", "random",
                                   _mock_tokenizer())
        n_tokens = token_count(context_str, _mock_tokenizer())
        assert n_tokens < target, "short context must not be padded"


class TestDistractorDensity:
    def test_density_approximately_correct(self):
        # Token-budget fill: distractor tokens should ≈ rho * target_length.
        # Pool is large enough (20 × 100 = 2000 tokens) to hit the 500-token budget.
        gold = [_words(100, "gold")]
        dist = _passages(20, words_each=100)
        target = 1000
        rho = 0.5
        tok = _mock_tokenizer()
        _, ordered = assemble("Q", gold, dist, target, rho, "middle", "hard_neg",
                               tok, rng=random.Random(7))
        gold_set = set(gold)
        dist_tokens = sum(token_count(p, tok) for p in ordered if p not in gold_set)
        # Distractor tokens should be within 15% of rho * target_length
        assert abs(dist_tokens / target - rho) < 0.15

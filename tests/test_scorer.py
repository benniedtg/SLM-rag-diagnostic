"""Smoke tests for score_passages and the SDPA capture mechanism (D1).

CPU tests verify the monkey-patch infrastructure.
GPU test (TestScorePassages) loads Phi-4-mini and checks gold passage ranks
highest in 4/5 trials — skipped on CPU-only machines.
"""

from __future__ import annotations

import pytest
import torch


class TestSDPACapture:
    """Verify the monkey-patch captures query-row tensors with the right shape."""

    def test_capture_fires_on_target_layer_only(self):
        import torch.nn.functional as F
        from slm_rag.models import _SDPACapture

        original = F.scaled_dot_product_attention
        cap = _SDPACapture(
            query_positions=[0, 1],
            layer_band=(1, 1),
            retrieval_heads={1: [0]},  # only head 0 on layer 1
        )

        from slm_rag.models import EarlyExitException

        with cap:
            q = torch.randn(1, 2, 16, 8)
            k = torch.randn(1, 2, 16, 8)
            v = torch.randn(1, 2, 16, 8)
            try:
                # Layer 0: should NOT capture
                _ = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                # Layer 1: SHOULD capture, then raises EarlyExitException
                _ = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            except EarlyExitException:
                pass

        assert F.scaled_dot_product_attention is original, "SDPA not restored after exit"
        collected = cap.collected()
        assert len(collected) == 1, f"expected 1 captured layer, got {len(collected)}"
        # [|H_R|=1, |q|=2, L=16]
        assert collected[0].shape == (1, 2, 16), f"shape mismatch: {collected[0].shape}"

    def test_capture_restored_after_exception(self):
        import torch.nn.functional as F
        from slm_rag.models import _SDPACapture

        original = F.scaled_dot_product_attention
        cap = _SDPACapture([0], (0, 0), {0: [0]})
        try:
            with cap:
                raise RuntimeError("deliberate")
        except RuntimeError:
            pass
        assert F.scaled_dot_product_attention is original

    def test_no_capture_outside_band(self):
        import torch.nn.functional as F
        from slm_rag.models import _SDPACapture

        cap = _SDPACapture(
            query_positions=[0],
            layer_band=(5, 10),
            retrieval_heads={7: [0]},
        )
        q = torch.randn(1, 2, 8, 4)
        k, v = torch.randn_like(q), torch.randn_like(q)
        with cap:
            for _ in range(3):  # layers 0, 1, 2 — all outside [5, 10]
                _ = F.scaled_dot_product_attention(q, k, v, is_causal=False)

        assert cap.collected() == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for model smoke test")
class TestScorePassages:
    """Integration smoke: Phi-4-mini on CUDA — gold passage must rank highest."""

    @pytest.fixture(scope="class")
    def model_tok(self):
        from slm_rag.models import load_model
        return load_model("phi4-mini", device="cuda", attn_implementation="sdpa")

    def test_returns_correct_length(self, model_tok):
        from slm_rag.scorer import score_passages
        model, tok = model_tok
        passages = [f"Passage {i}: some text about topic {i}." for i in range(4)]
        scores = score_passages(
            model, tok,
            query="What is the main topic?",
            passages=passages,
            retrieval_heads={},
            num_layers=model.config.num_hidden_layers,
        )
        assert len(scores) == 4

    def test_gold_scores_highest(self, model_tok):
        from slm_rag.scorer import score_passages
        model, tok = model_tok

        query = "Who invented the telephone?"
        gold = "Alexander Graham Bell invented the telephone in 1876."
        distractors = [
            "The sky is blue due to Rayleigh scattering.",
            "Water boils at 100 degrees Celsius.",
            "The Great Wall of China is visible from space.",
        ]

        num_layers = model.config.num_hidden_layers
        lo, hi = num_layers // 3, (2 * num_layers) // 3
        heads = {l: list(range(model.config.num_attention_heads)) for l in range(lo, hi + 1)}

        wins = 0
        for _ in range(5):
            scores = score_passages(model, tok, query, [gold] + distractors, heads, num_layers)
            if scores[0] == max(scores):
                wins += 1

        assert wins >= 4, f"gold ranked highest in only {wins}/5 trials"

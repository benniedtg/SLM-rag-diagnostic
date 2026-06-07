"""Pass 1: score passages using retrieval-head attention (RH-ACR)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from slm_rag.models import sdpa_capture_ctx, EarlyExitException

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase



def load_retrieval_heads(
    model_key: str,
    artefacts_dir: str | Path = "artefacts",
) -> dict[int, list[int]]:
    """Load pre-identified retrieval heads from artefacts/retrieval_heads/{model_key}.json.

    JSON format: {"heads": [[layer_int, head_int], ...]}
    Returns:     {layer_idx: [head_idx, ...]}
    """
    path = Path(artefacts_dir) / "retrieval_heads" / f"{model_key}.json"
    with open(path) as f:
        data = json.load(f)
    heads: dict[int, list[int]] = {}
    for layer, head in data["heads"]:
        heads.setdefault(layer, []).append(head)
    return heads


def score_passages(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    query: str,
    passages: list[str],
    retrieval_heads: dict[int, list[int]],
    num_layers: int,
) -> list[float]:
    """Compute per-passage RH-ACR attention scores (Pass 1).

    Scoring formula (D5):
        s(p) = mean over (H_R ∩ L_mid) of mean_{q in Q} mean_{t in p} alpha_{h,q,t}

    Runs a single no-grad forward pass with use_cache=False; only layers in
    the middle-third band [L/3, 2L/3] are captured via the SDPA monkey-patch.

    Args:
        model:           Loaded SLM (4-bit NF4, on GPU).
        tokenizer:       Corresponding tokenizer.
        query:           Raw query string (special tokens added automatically).
        passages:        Passage strings in assembled context order.
        retrieval_heads: {layer_idx: [head_idx, ...]} from load_retrieval_heads.
        num_layers:      model.config.num_hidden_layers.

    Returns:
        List of float scores, one per passage, same order as input.
        Returns uniform scores if no retrieval heads are available.
    """
    all_tokens: list[int] = []
    passage_spans: list[tuple[int, int]] = []

    # 1. Passages go FIRST. 
    for passage in passages:
        p_tokens = tokenizer.encode(passage, add_special_tokens=False)
        start = len(all_tokens)
        all_tokens.extend(p_tokens)
        passage_spans.append((start, len(all_tokens)))

    # 2. Query goes LAST, so the causal mask allows it to attend to the passages.
    query_tokens = tokenizer.encode(query, add_special_tokens=True)
    query_start = len(all_tokens)
    all_tokens.extend(query_tokens)
    
    # Track the exact index positions of the query tokens
    query_positions = list(range(query_start, len(all_tokens)))

    lo = num_layers // 3
    hi = (2 * num_layers) // 3
    layer_band = (lo, hi)
    heads_in_band = {l: h for l, h in retrieval_heads.items() if lo <= l <= hi}

    input_ids = torch.tensor([all_tokens], dtype=torch.long).to(model.device)

    with sdpa_capture_ctx(query_positions, layer_band, heads_in_band) as cap:
        try:
            with torch.no_grad():
                model(input_ids=input_ids, use_cache=False)
        except EarlyExitException:
            # Expected behavior! We halted compute after layer `hi`.
            pass 

    captured = cap.collected()  # list of [|H_R|, |q|, L] tensors on CPU

    if not captured:
        uniform = 1.0 / max(len(passages), 1)
        return [uniform] * len(passages)

    scores: list[float] = []
    for start, end in passage_spans:
        layer_means = [
            layer_attn[:, :, start:end].mean().item()
            for layer_attn in captured
        ]
        scores.append(sum(layer_means) / len(layer_means))

    return scores

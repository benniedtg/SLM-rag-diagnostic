"""Offline identification of retrieval heads via NIAH-style probing (D5).

Writes artefacts/retrieval_heads/{model_key}.json:
    {"model": str, "num_layers": int, "num_heads": int,
     "n_probes": int, "top_frac": float,
     "heads": [[layer_int, head_int], ...]}
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from slm_rag.models import sdpa_capture_ctx

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

# Generic haystack words to simulate retrieval noise
_COMMON_WORDS = (
    "the of and a to in is it you that he was for on are with as his they "
    "at be this have from or one had by word but not what all were we when "
    "your can said there use an each which she do how their if will up other "
    "about out many then them these so some her would make like into him has "
    "look more write go see number no way could people my than first water "
    "been call who oil sit now find long down day did get come made may part"
).split()


def identify_retrieval_heads(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    model_key: str,
    num_layers: int,
    num_heads: int,
    n_probes: int = 500,
    target_length: int = 4096,
    top_frac: float = 0.05,
    artefacts_dir: str | Path = "artefacts",
    seed: int = 42,
) -> dict[int, list[int]]:
    """Identify retrieval heads by per-head NIAH copy-recall contribution.

    For each of n_probes needle-in-a-haystack examples, records the average
    attention mass from query tokens to needle tokens at every (layer, head).
    Returns the top top_frac fraction of heads globally ranked by this score.

    Persists result to artefacts/retrieval_heads/{model_key}.json.

    Returns:
        {layer_idx: [head_idx, ...]} for the top-ranked heads.
    """
    rng = random.Random(seed)
    head_scores = torch.zeros(num_layers, num_heads, dtype=torch.float32)
    head_counts = torch.zeros(num_layers, num_heads, dtype=torch.float32)

    # Capture all layers for global ranking
    all_heads: dict[int, list[int]] = {l: list(range(num_heads)) for l in range(num_layers)}
    positions = ["begin", "middle", "end"]
    model.eval()

    for probe_idx in range(n_probes):
        needle = f"NEEDLE_{probe_idx:04d}"
        position = positions[probe_idx % 3]
        context, query_tokens_list, needle_positions = _build_probe(
            needle, position, target_length, tokenizer, rng
        )
        if not needle_positions:
            continue

        input_ids = torch.tensor([context], dtype=torch.long).to(model.device)

        with sdpa_capture_ctx(query_tokens_list, (0, num_layers - 1), all_heads) as cap:
            try:
                with torch.no_grad():
                    model(input_ids=input_ids, use_cache=False)
            except Exception:
                pass

        for layer_idx, layer_attn in enumerate(cap.collected()):
            # layer_attn: [num_heads, |q|, L]
            if layer_idx >= num_layers:
                continue
            for h_idx in range(min(layer_attn.shape[0], num_heads)):
                needle_attn = layer_attn[h_idx, :, needle_positions].mean().item()
                head_scores[layer_idx, h_idx] += needle_attn
                head_counts[layer_idx, h_idx] += 1

    # Normalise by count
    mask = head_counts > 0
    head_scores[mask] /= head_counts[mask]

    # Select top top_frac heads globally
    flat = head_scores.flatten()
    k = max(1, int(top_frac * flat.numel()))
    top_indices = torch.topk(flat, k).indices.tolist()

    selected: dict[int, list[int]] = {}
    for flat_idx in top_indices:
        layer = flat_idx // num_heads
        head = flat_idx % num_heads
        selected.setdefault(layer, []).append(head)

    _save(selected, model_key, num_layers, num_heads, n_probes, top_frac, artefacts_dir)
    return selected


def _build_probe(
    needle: str,
    position: str,
    target_length: int,
    tokenizer: "PreTrainedTokenizerBase",
    rng: random.Random,
) -> tuple[list[int], list[int], list[int]]:
    """Build tokenised probe; return (all_token_ids, query_positions, needle_positions)."""
    haystack_words = list(_COMMON_WORDS)
    rng.shuffle(haystack_words)

    needle_toks = tokenizer.encode(needle, add_special_tokens=False)
    question_toks = tokenizer.encode(
        f"What is the special word? Answer: {needle}", add_special_tokens=True
    )

    budget = target_length - len(needle_toks) - len(question_toks) - 10
    hay_toks = tokenizer.encode(" ".join(haystack_words), add_special_tokens=False)[:budget]

    # Place needle in haystack
    if position == "begin":
        insert_at = 0
    elif position == "end":
        insert_at = len(hay_toks)
    else:
        insert_at = len(hay_toks) // 2

    context_toks = hay_toks[:insert_at] + needle_toks + hay_toks[insert_at:]
    all_toks = context_toks + question_toks

    query_positions = list(range(len(context_toks), len(all_toks)))
    needle_positions = _find_subsequence(context_toks, needle_toks)

    return all_toks, query_positions, needle_positions


def _find_subsequence(haystack: list[int], needle: list[int]) -> list[int]:
    n, m = len(haystack), len(needle)
    for i in range(n - m + 1):
        if haystack[i : i + m] == needle:
            return list(range(i, i + m))
    return []


def _save(
    selected: dict[int, list[int]],
    model_key: str,
    num_layers: int,
    num_heads: int,
    n_probes: int,
    top_frac: float,
    artefacts_dir: str | Path,
) -> None:
    out_path = Path(artefacts_dir) / "retrieval_heads" / f"{model_key}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model_key,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "n_probes": n_probes,
        "top_frac": top_frac,
        "heads": [
            [layer, head]
            for layer, heads in sorted(selected.items())
            for head in heads
        ],
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

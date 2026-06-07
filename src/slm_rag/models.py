"""Model loading with 4-bit NF4 quantisation and SDPA hook infrastructure."""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

_NF4_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=False,
)

SUPPORTED_MODELS = {
    "phi4-mini": "microsoft/Phi-4-mini-instruct",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "mistral-nemo-12b": "mistralai/Mistral-Nemo-Instruct-2407",
}

class EarlyExitException(Exception):
    """Raised to halt the forward pass after the middle-band scoring is complete."""
    pass

def load_model(
    model_key: str,
    device: str = "cuda",
    attn_implementation: str = "flash_attention_2",
) -> tuple["PreTrainedModel", "PreTrainedTokenizerBase"]:
    """Load a 4-bit NF4 quantised SLM.

    Args:
        model_key: Short key from SUPPORTED_MODELS or a full HF model id.
        device: Target device string.
        attn_implementation: "flash_attention_2" for generation pass;
            "sdpa" if FA2 is unavailable.
    """
    model_id = SUPPORTED_MODELS.get(model_key, model_key)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=_NF4_CONFIG,
        device_map=device,
        attn_implementation=attn_implementation,
        torch_dtype=torch.float16,
    )
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# SDPA monkey-patch context manager for query-row attention extraction
# ---------------------------------------------------------------------------

class _SDPACapture:
    """Patches F.scaled_dot_product_attention to capture query-row attention.

    Intercepts each SDPA call, identifies the layer by counting calls,
    and for layers in layer_band ∩ retrieval_heads computes only the
    query-position rows of the attention matrix:

        [|H_R|, |q|, L]  (peak ~100 MB at L=32K — negligible vs model VRAM)

    The original SDPA call proceeds unchanged so the residual stream is
    not affected.
    """

    def __init__(
        self,
        query_positions: list[int],
        layer_band: tuple[int, int],
        retrieval_heads: dict[int, list[int]],
    ):
        self.query_positions = query_positions
        self.layer_band = layer_band           # (first_layer, last_layer) inclusive
        self.retrieval_heads = retrieval_heads  # {layer_idx: [head_idx, ...]}
        self._layer_counter = 0
        self._captured: list[torch.Tensor] = []
        self._original_sdpa = F.scaled_dot_product_attention

    def _make_sdpa(self) -> callable:
        cap = self

        def _custom_sdpa(query, key, value, attn_mask=None, dropout_p=0.0,
                         is_causal=False, scale=None, **kwargs):
            layer_idx = cap._layer_counter
            cap._layer_counter += 1

            lo, hi = cap.layer_band
            if lo <= layer_idx <= hi and layer_idx in cap.retrieval_heads:
                head_indices = cap.retrieval_heads[layer_idx]
                with torch.no_grad():
                    head_dim = query.shape[-1]
                    sc = scale if scale is not None else 1.0 / math.sqrt(head_dim)
                    q_slice = query[0, head_indices]               # [|H_R|, L, d]
                    q_q = q_slice[:, cap.query_positions, :]       # [|H_R|, |q|, d]
                    # GQA: key may have fewer heads than query
                    if key.shape[1] < query.shape[1]:
                        n_rep = query.shape[1] // key.shape[1]
                        k_full = key[0].repeat_interleave(n_rep, dim=0)
                    else:
                        k_full = key[0]
                    k_slice = k_full[head_indices]                 # [|H_R|, L, d]
                    attn_q = (q_q @ k_slice.transpose(-2, -1)) * sc  # [|H_R|, |q|, L]
                    attn_q = torch.softmax(attn_q.float(), dim=-1).half()
                    cap._captured.append(attn_q.cpu())             # move off GPU immediately
                    if layer_idx== hi:
                        raise EarlyExitException

            return cap._original_sdpa(
                query, key, value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                **kwargs,
            )

        return _custom_sdpa

    def __enter__(self) -> "_SDPACapture":
        self._layer_counter = 0
        self._captured.clear()
        F.scaled_dot_product_attention = self._make_sdpa()
        return self

    def __exit__(self, *_) -> None:
        F.scaled_dot_product_attention = self._original_sdpa

    def collected(self) -> list[torch.Tensor]:
        """Per-layer query-row attention tensors [|H_R|, |q|, L] on CPU."""
        return list(self._captured)


@contextlib.contextmanager
def sdpa_capture_ctx(
    query_positions: list[int],
    layer_band: tuple[int, int],
    retrieval_heads: dict[int, list[int]],
):
    """Context manager that patches SDPA for query-row extraction.

    Usage::

        with sdpa_capture_ctx(query_pos, layer_band, heads) as cap:
            with torch.no_grad():
                model(input_ids=tokens, use_cache=False)
        per_layer_attn = cap.collected()
    """
    cap = _SDPACapture(query_positions, layer_band, retrieval_heads)
    with cap:
        yield cap

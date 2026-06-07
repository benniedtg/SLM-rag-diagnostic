"""Hash-resumable sweep orchestrator (D15).

Cells are grouped by model key before execution so each model is loaded
exactly once — avoiding the 15-30 second quantisation overhead that would
occur if cells alternated between models.

Appends one JSONL line per run to artefacts/runs/sweep.jsonl.
On restart, reads existing config_hashes and skips completed runs.

Record schema (one JSON object per line):
  cell_id, config_hash, query_id, method, gold, answer, raw_output,
  tokens_retained, git_sha, model_id, torch_version,
  transformers_version, timestamp_utc
"""

from __future__ import annotations

import hashlib
import json
import signal
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, TYPE_CHECKING

import torch
import transformers
from tqdm import tqdm

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

import gc, torch
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Hash / resume helpers
# ---------------------------------------------------------------------------

def _run_hash(cell_id: str, method: str, model_key: str, query_id: int) -> str:
    key = f"{cell_id}|{method}|{model_key}|{query_id}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _load_completed(sweep_path: Path) -> set[str]:
    completed: set[str] = set()
    if not sweep_path.exists():
        return completed
    with open(sweep_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                completed.add(json.loads(line)["config_hash"])
            except (json.JSONDecodeError, KeyError):
                pass
    return completed


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _provenance(model_id: str) -> dict:
    return {
        "git_sha": _git_sha(),
        "model_id": model_id,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Per-cell runner (model already loaded by caller)
# ---------------------------------------------------------------------------

def run_cell(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    model_key: str,
    model_id: str,
    retrieval_heads: dict[int, list[int]],
    cell: dict,
    queries: list[dict],
    methods: list[str],
    sweep_path: Path,
    completed: set[str],
    tau_drop_multiplier: float = 0.5,
) -> int:
    """Run all (query, method) pairs for one cell; skip already-done hashes.

    Returns number of new lines written.

    cell dict keys: cell_id, dataset, L, rho, pi, tau, model
    query dict keys: id, question, answer, gold_passages, distractors
    """
    import random

    from slm_rag.context import assemble
    from slm_rag.methods import bge_rerank, cot, ours, vanilla

    cell_id = cell["cell_id"]
    dataset = cell["dataset"]
    L = cell["L"]
    rho = cell["rho"]
    pi = cell["pi"]
    tau_type = cell["tau"]
    num_layers = model.config.num_hidden_layers
    max_k = max(1, int(L / 100))

    prov = _provenance(model_id)
    written = 0

    for q in queries:
        query_id = q["id"]
        query_text = q["question"]
        gold_answer = q["answer"]
        gold_passages = q["gold_passages"]
        # Select pre-typed distractor pool; context.py expects it pre-filtered by tau
        if tau_type == "none" or tau_type is None:
            distractor_pool = []
        elif tau_type == "hard_neg":
            distractor_pool = q.get("distractors_hard_neg", q.get("distractors", []))
        else:  # "random"
            distractor_pool = q.get("distractors_random", q.get("distractors", []))

        rng = random.Random(query_id)
        context_str, ordered_passages = assemble(
            query=query_text,
            gold_passages=gold_passages,
            distractor_pool=distractor_pool,
            target_length=L,
            rho=rho,
            pi=pi,
            tau=tau_type,
            tokenizer=tokenizer,
            rng=rng,
        )

        for method_name in methods:
            run_id = _run_hash(cell_id, method_name, model_key, query_id)
            if run_id in completed:
                continue

            if method_name == "vanilla":
                result = vanilla.run(model, tokenizer, query_text, context_str, dataset)
            elif method_name == "ours":
                result = ours.run(
                    model, tokenizer, query_text, ordered_passages, dataset,
                    retrieval_heads, num_layers,
                    tau_drop_multiplier=tau_drop_multiplier,
                    max_k=max_k,
                )
            elif method_name == "bge_rerank":
                result = bge_rerank.run(model, tokenizer, query_text, ordered_passages, dataset)
            elif method_name == "cot":
                result = cot.run(model, tokenizer, query_text, context_str, dataset)
            else:
                raise ValueError(f"Unknown method: {method_name}")

            record = {
                "cell_id": cell_id,
                "dataset": dataset,
                "L": L,
                "rho": rho,
                "pi": pi,
                "tau": tau_type,
                "config_hash": run_id,
                "query_id": query_id,
                "method": method_name,
                "gold": gold_answer,
                **{k: v for k, v in result.items() if k != "scores"},
                **prov,
            }

            with open(sweep_path, "a") as f:
                f.write(json.dumps(record) + "\n")

            completed.add(run_id)
            written += 1

    return written


# ---------------------------------------------------------------------------
# Top-level sweep — cells grouped by model to load each model exactly once
# ---------------------------------------------------------------------------

def run_sweep(
    cells: list[dict],
    queries_by_cell: dict[str, list[dict]],
    model_loader: Callable,
    methods: list[str],
    sweep_path: Path,
    tau_drop_multiplier: float = 0.5,
) -> None:
    """Run the full sweep, resuming from sweep_path if it already exists.

    Cells are grouped by model_key before execution so each quantised model
    is loaded from disk exactly once.  With two models (Phi-4-mini and
    Llama-3.1-8B) this means two GPU loads regardless of cell ordering in the
    config file.

    model_loader(model_key) -> (model, tokenizer, model_key, model_id, retrieval_heads)
    """
    sweep_path.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_completed(sweep_path)
    print(f"Resuming sweep: {len(completed)} runs already completed.", file=sys.stderr)

    # Group cells by model — one load per unique model key
    cells_by_model: dict[str, list[dict]] = defaultdict(list)
    for cell in cells:
        cells_by_model[cell["model"]].append(cell)

    _stop = False

    def _handler(sig, frame):
        nonlocal _stop
        print("\nSIGINT — finishing current run then stopping.", file=sys.stderr)
        _stop = True

    signal.signal(signal.SIGINT, _handler)

    total = sum(
        len(queries_by_cell.get(c["cell_id"], [])) * len(methods)
        for c in cells
    )
    pbar = tqdm(total=total, initial=len(completed), unit="run", file=sys.stderr)

    for model_key, model_cells in cells_by_model.items():
        if _stop:
            break

        # Load this model once for all its cells
        model, tokenizer, mk, model_id, retrieval_heads = model_loader(model_key)
        print(f"\nLoaded {model_id} — running {len(model_cells)} cells.", file=sys.stderr)

        for cell in model_cells:
            if _stop:
                break
            queries = queries_by_cell.get(cell["cell_id"], [])
            written = run_cell(
                model, tokenizer, mk, model_id, retrieval_heads,
                cell, queries, methods, sweep_path, completed, tau_drop_multiplier,
            )
            pbar.update(written)
            # Compact the caching allocator between cells to prevent
            # CUDACachingAllocator fragmentation accumulating across mixed-L
            # NF4 dequant cycles (root cause of the 94%-of-sweep
            # free_block INTERNAL ASSERT crash).
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()

        # Explicit GPU memory release between models
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pbar.close()
    print(f"\nSweep complete. Total records: {len(completed)}", file=sys.stderr)

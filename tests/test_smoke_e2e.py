"""Tier 2 end-to-end smoke test — gate for Day-3 sweep launch (plan §Verification).

Protocol (from plan):
  10 queries × 4 methods × 2 cells × 1 model = 80 generations.

Checks:
  1. 80 unique config_hash lines written to sweep.jsonl.
  2. Every answer is non-empty.
  3. Resume idempotency: second run over the same file writes 0 new lines.
  4. EM/F1 evaluator runs without error on the output.

Skips automatically when CUDA is unavailable — run this on the compute box
before launching the full sweep.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

CUDA_REQUIRED = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Tier-2 smoke requires CUDA — run on the compute box",
)

METHODS = ["vanilla", "ours", "bge_rerank", "cot"]

# Two cells: one noise-free baseline, one with hard-negative distractors.
# Both use L=2K (fastest to assemble and generate).
SMOKE_CELLS = [
    {
        "cell_id": "smoke_phi4mini_2K_rho0_begin_none",
        "model": "phi4-mini",
        "dataset": "hotpotqa",
        "L": 2048,
        "rho": 0.0,
        "pi": "begin",
        "tau": "none",
    },
    {
        "cell_id": "smoke_phi4mini_2K_rho05_begin_hardneg",
        "model": "phi4-mini",
        "dataset": "hotpotqa",
        "L": 2048,
        "rho": 0.5,
        "pi": "begin",
        "tau": "hard_neg",
    },
]

N_QUERIES = 10
EXPECTED_RUNS = len(SMOKE_CELLS) * N_QUERIES * len(METHODS)  # 80


def _make_queries(n: int) -> list[dict]:
    """Synthetic queries with distractor pools large enough to fill L=2K at rho=0.5.

    target_dist_tokens = 0.5 * 2048 = 1024.
    30 passages × ~40 tokens each ≈ 1200 tokens — comfortably above budget.
    """
    def _passage(tag: str, idx: int) -> str:
        return (
            f"Document {tag}-{idx} discusses the following topic in detail. "
            f"The subject involves several key aspects related to index {idx}. "
            f"Researchers have noted important findings about {tag} item {idx}. "
        ) * 3  # ~40 tokens per repeat × 3 ≈ 120 tokens total

    return [
        {
            "id": i,
            "question": f"Who is Entity_{i}?",
            "answer": f"Entity_{i}",
            "gold_passages": [_passage("gold", i)],
            "distractors_hard_neg": [_passage("hn", j) for j in range(30)],
            "distractors_random": [_passage("rnd", j + 100) for j in range(30)],
        }
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Module-scoped model fixture — load phi4-mini once for all smoke tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def phi4_bundle():
    from slm_rag.models import load_model
    from slm_rag.scorer import load_retrieval_heads

    model, tokenizer = load_model("phi4-mini")
    retrieval_heads = load_retrieval_heads("phi4-mini", Path("artefacts"))
    model_id = model.config._name_or_path

    yield model, tokenizer, retrieval_heads, model_id

    del model
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Test 1 — 80 unique hashes, non-empty answers
# ---------------------------------------------------------------------------

@CUDA_REQUIRED
def test_80_generations(phi4_bundle, tmp_path):
    from slm_rag.sweep import run_cell

    model, tokenizer, retrieval_heads, model_id = phi4_bundle
    sweep_path = tmp_path / "smoke.jsonl"
    completed: set[str] = set()
    queries = _make_queries(N_QUERIES)

    for cell in SMOKE_CELLS:
        run_cell(
            model, tokenizer, "phi4-mini", model_id,
            retrieval_heads, cell, queries, METHODS,
            sweep_path, completed,
        )

    lines = sweep_path.read_text().strip().splitlines()
    assert len(lines) == EXPECTED_RUNS, (
        f"Expected {EXPECTED_RUNS} lines in sweep.jsonl, got {len(lines)}"
    )

    hashes = [json.loads(l)["config_hash"] for l in lines]
    assert len(set(hashes)) == EXPECTED_RUNS, (
        "Duplicate config_hash entries — hash function collision or incorrect deduplication"
    )

    empty_answers = [
        json.loads(l)["answer"]
        for l in lines
        if not (json.loads(l)["answer"] or "").strip()
    ]
    assert len(empty_answers) == 0, (
        f"{len(empty_answers)} runs produced empty answers"
    )


# ---------------------------------------------------------------------------
# Test 2 — Resume idempotency
# ---------------------------------------------------------------------------

@CUDA_REQUIRED
def test_resume_idempotent(phi4_bundle, tmp_path):
    from slm_rag.sweep import _load_completed, run_cell

    model, tokenizer, retrieval_heads, model_id = phi4_bundle
    sweep_path = tmp_path / "smoke_resume.jsonl"
    queries = _make_queries(N_QUERIES)

    # First run — writes 80 lines
    completed: set[str] = set()
    for cell in SMOKE_CELLS:
        run_cell(
            model, tokenizer, "phi4-mini", model_id,
            retrieval_heads, cell, queries, METHODS,
            sweep_path, completed,
        )

    assert len(completed) == EXPECTED_RUNS
    size_after_first = sweep_path.stat().st_size

    # Second run — reload from file, should write nothing new
    completed2 = _load_completed(sweep_path)
    assert len(completed2) == EXPECTED_RUNS, (
        f"_load_completed returned {len(completed2)} hashes, expected {EXPECTED_RUNS}"
    )

    for cell in SMOKE_CELLS:
        new_writes = run_cell(
            model, tokenizer, "phi4-mini", model_id,
            retrieval_heads, cell, queries, METHODS,
            sweep_path, completed2,
        )
        assert new_writes == 0, (
            f"Resume wrote {new_writes} unexpected lines for cell {cell['cell_id']}"
        )

    assert sweep_path.stat().st_size == size_after_first, (
        "sweep.jsonl grew on second run — resume is not idempotent"
    )


# ---------------------------------------------------------------------------
# Test 3 — EM/F1 evaluator runs cleanly on smoke output
# ---------------------------------------------------------------------------

@CUDA_REQUIRED
def test_em_f1_runs(phi4_bundle, tmp_path):
    from slm_rag.eval.em_f1 import score_record
    from slm_rag.sweep import run_cell

    model, tokenizer, retrieval_heads, model_id = phi4_bundle
    sweep_path = tmp_path / "smoke_eval.jsonl"
    completed: set[str] = set()
    queries = _make_queries(N_QUERIES)

    for cell in SMOKE_CELLS:
        run_cell(
            model, tokenizer, "phi4-mini", model_id,
            retrieval_heads, cell, queries, METHODS,
            sweep_path, completed,
        )

    errors: list[str] = []
    for line in sweep_path.read_text().strip().splitlines():
        rec = json.loads(line)
        try:
            em, f1 = score_record(rec["answer"], rec["gold"])
            assert 0 <= em <= 1
            assert 0.0 <= f1 <= 1.0
        except Exception as exc:
            errors.append(f"hash={rec['config_hash']}: {exc}")

    assert len(errors) == 0, "\n".join(errors)

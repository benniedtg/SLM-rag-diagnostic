#!/usr/bin/env bash
# Day-3 sweep launch sequence (plan §5-Day Calendar, D3 AM).
#
# Run from the repo root on the compute box (NVIDIA L4, 24 GB):
#   bash scripts/launch_sweep.sh
#
# Steps:
#   1. Build PopQA BGE FAISS index        (data/popqa_bge.index)
#   2. Prepare query files                (data/queries.json)
#   3. Identify retrieval heads           (artefacts/retrieval_heads/*.json)
#   4. Tier-2 smoke test (gate)           80 generations, resume, EM/F1
#   5. Launch full sweep                  artefacts/runs/sweep.jsonl
#
# The script is idempotent: each step checks whether its artefact already
# exists and skips if so — safe to re-run after interruption.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== RH-ACR Sweep Launch ==="
echo "Repo: $REPO_ROOT"
echo "Date: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo ""

# ---------------------------------------------------------------------------
# 1. PopQA FAISS index (D10)
# ---------------------------------------------------------------------------
if [ ! -f data/popqa_bge.index ]; then
    echo "[1/5] Building PopQA BGE FAISS index (~30-60 min) ..."
    uv run python tools/build_popqa_bge_index.py
else
    echo "[1/5] PopQA FAISS index exists — skipping."
fi

# ---------------------------------------------------------------------------
# 2. Prepare queries (D10)
# ---------------------------------------------------------------------------
if [ ! -f data/queries.json ]; then
    echo "[2/5] Preparing query files ..."
    uv run python tools/prepare_queries.py
else
    echo "[2/5] data/queries.json exists — skipping."
fi

# ---------------------------------------------------------------------------
# 3. Identify retrieval heads (D5) — one pass per model, ~30-60 min each
# ---------------------------------------------------------------------------
echo "[3/5] Identifying retrieval heads ..."
mkdir -p artefacts/retrieval_heads

for MODEL_KEY in phi4-mini llama-3.1-8b; do
    HEAD_FILE="artefacts/retrieval_heads/${MODEL_KEY}.json"
    if [ ! -f "$HEAD_FILE" ]; then
        echo "  Identifying heads for $MODEL_KEY ..."
        uv run slm-rag identify-heads \
            --model-key "$MODEL_KEY" \
            --n-probes 500 \
            --top-frac 0.05 \
            --artefacts-dir artefacts
    else
        echo "  Heads for $MODEL_KEY already exist — skipping."
    fi
done

# ---------------------------------------------------------------------------
# 4. Tier-2 smoke test (must pass before full sweep)
# ---------------------------------------------------------------------------
echo ""
echo "[4/5] Running Tier-2 smoke test (gate) ..."
uv run pytest tests/test_smoke_e2e.py -v --tb=short

echo ""
echo "Tier-2 smoke PASSED. Proceeding to full sweep."

# ---------------------------------------------------------------------------
# 5. Full sweep (~36 GPU-hrs, hash-resumable)
# ---------------------------------------------------------------------------
echo ""
echo "[5/5] Launching full sweep ..."
echo "  Config:     configs/sweep_focused.yaml"
echo "  Output:     artefacts/runs/sweep.jsonl"
echo "  Expected:   43,200 runs (108 cells x 100 queries x 4 methods)"
echo ""

uv run slm-rag sweep \
    --config configs/sweep_focused.yaml \
    --sweep-path artefacts/runs/sweep.jsonl \
    --tau-drop-multiplier 0.5 \
    --artefacts-dir artefacts

echo ""
echo "=== Sweep complete ==="
echo "Records written: $(wc -l < artefacts/runs/sweep.jsonl)"
echo "Next: run 'uv run slm-rag evaluate' on the L4 for Stage-2 NLI eval (D11)."

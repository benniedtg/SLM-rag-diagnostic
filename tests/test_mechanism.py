"""Unit tests for slm_rag.analysis.mechanism helpers."""
from __future__ import annotations

import numpy as np


def test_bootstrap_ci_brackets_known_mean():
    """Bootstrap percentile CI on a 1000-sample N(0.5, 0.1) should bracket 0.5 tightly."""
    from slm_rag.analysis.mechanism import bootstrap_ci
    rng = np.random.default_rng(42)
    values = rng.normal(loc=0.5, scale=0.1, size=1000)
    lo, hi = bootstrap_ci(values, stat=np.mean, n=1000, alpha=0.05)
    assert lo < 0.5 < hi, f"CI [{lo:.4f}, {hi:.4f}] does not bracket 0.5"
    assert (hi - lo) < 0.05, f"CI width {hi - lo:.4f} too wide for n=1000"


def test_bootstrap_ci_empty_returns_nan():
    """Too-small or all-NaN inputs return (NaN, NaN), not raise."""
    from slm_rag.analysis.mechanism import bootstrap_ci
    lo, hi = bootstrap_ci([])
    assert np.isnan(lo) and np.isnan(hi)
    lo, hi = bootstrap_ci([0.5])  # only 1 value
    assert np.isnan(lo) and np.isnan(hi)
    lo, hi = bootstrap_ci([float("nan"), float("nan")])
    assert np.isnan(lo) and np.isnan(hi)


def test_load_records_attaches_metrics(tmp_path):
    """load_records reads JSONL and attaches em, f1, refused, nrs columns."""
    import json
    from slm_rag.analysis.mechanism import load_records
    jsonl = tmp_path / "tiny_sweep.jsonl"
    rows = [
        {"cell_id": "c1", "method": "vanilla", "answer": "Paris", "gold": "Paris",
         "L": 2048, "rho": 0.0, "pi": "begin", "tau": "none",
         "dataset": "popqa", "model_id": "phi", "query_id": 0,
         "tokens_retained": None},
        {"cell_id": "c2", "method": "vanilla", "answer": "Lyon", "gold": "Paris",
         "L": 2048, "rho": 0.5, "pi": "begin", "tau": "hard_neg",
         "dataset": "popqa", "model_id": "phi", "query_id": 0,
         "tokens_retained": None},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    df = load_records(jsonl)
    assert {"em", "f1", "refused", "nrs"}.issubset(df.columns)
    assert int(df.iloc[0]["em"]) == 1
    assert int(df.iloc[1]["em"]) == 0
    assert bool(df.iloc[0]["refused"]) is False


def test_load_records_refusal_pattern(tmp_path):
    """Refusal regex catches 'I don't know.' (matches pattern 0)."""
    import json
    from slm_rag.analysis.mechanism import load_records
    jsonl = tmp_path / "refusal.jsonl"
    rows = [
        {"cell_id": "c1", "method": "vanilla",
         "answer": "I don't know.", "gold": "Paris",
         "L": 2048, "rho": 0.0, "pi": "begin", "tau": "none",
         "dataset": "popqa", "model_id": "phi", "query_id": 0,
         "tokens_retained": None},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    df = load_records(jsonl)
    assert bool(df.iloc[0]["refused"]) is True


def test_fit_mixedlm_subset_returns_required_keys():
    """fit_mixedlm_subset returns dict with coefs, ses, pvals, fallback, note."""
    import pandas as pd
    from slm_rag.analysis.mechanism import fit_mixedlm_subset
    rng = np.random.default_rng(42)
    n = 1000
    df = pd.DataFrame({
        "f1": rng.uniform(0, 1, n),
        "L": rng.choice([2048, 8192, 32768], n),
        "rho": rng.choice([0.0, 0.5], n),
        "pi": rng.choice(["begin", "middle", "end"], n),
        "method": rng.choice(["vanilla", "bge_rerank", "cot", "ours"], n),
        "model_id": rng.choice(["phi", "llama"], n),
        "dataset": rng.choice(["hot", "pop"], n),
    })
    result = fit_mixedlm_subset(df)
    assert {"coefs", "ses", "pvals", "fallback", "note"}.issubset(result.keys())
    assert "C(method)[T.ours]" in result["coefs"].index
    assert "rho:C(method)[T.ours]" in result["coefs"].index


def test_fit_mixedlm_subset_handles_singular_with_fallback():
    """When mixedlm fails (singular subset), function returns OLS fallback."""
    import pandas as pd
    from slm_rag.analysis.mechanism import fit_mixedlm_subset
    # All rows identical -> singular fit -> falls back to OLS.
    df = pd.DataFrame({
        "f1": [0.5] * 20,
        "L": [2048] * 20,
        "rho": [0.0] * 20,
        "pi": ["begin"] * 20,
        "method": ["vanilla"] * 10 + ["ours"] * 10,
        "model_id": ["phi"] * 20,
        "dataset": ["pop"] * 20,
    })
    result = fit_mixedlm_subset(df)
    assert "coefs" in result
    assert result["fallback"] is True
    assert "OLS fallback" in result["note"]

"""Noise-Robustness Score (NRS

Formula (per proposal):
    NRS(L, rho, pi, tau, M, D) = EM(L, rho, pi, tau, M, D)
                                 / EM(L, rho=0, pi, M, D)

The denominator is the mean EM over all queries in the baseline cell
(same L, pi, model, dataset) at rho=0.  tau is excluded from the
denominator because at rho=0 there are no distractors.

NRS = 1  → fully robust to noise.
NRS < 1  → degradation attributable to noise, not length or position.
"""

from __future__ import annotations

from collections import defaultdict


def compute_nrs(records: list[dict]) -> list[dict]:
    """Add 'nrs' field to each record in-place.

    Records missing a rho=0 baseline (e.g., dataset × L × pi not covered)
    receive nrs=None.
    """
    # Accumulate EM values for baseline cells (rho == 0).
    # Baseline key: (model_id, dataset, method, L, pi)
    baseline_vals: dict[tuple, list[float]] = defaultdict(list)
    for rec in records:
        if rec.get("rho", -1) == 0:
            key = (
                rec.get("model_id", ""),
                rec.get("dataset", ""),
                rec["method"],
                rec.get("L", ""),
                rec.get("pi", ""),
            )
            baseline_vals[key].append(float(rec.get("em", 0)))

    # Mean EM per baseline cell
    baseline_mean: dict[tuple, float] = {
        k: sum(v) / len(v) for k, v in baseline_vals.items() if v
    }

    for rec in records:
        key = (
            rec.get("model_id", ""),
            rec.get("dataset", ""),
            rec["method"],
            rec.get("L", ""),
            rec.get("pi", ""),
        )
        denom = baseline_mean.get(key)
        if denom and denom > 0:
            rec["nrs"] = float(rec.get("em", 0)) / denom
        else:
            rec["nrs"] = None

    return records

"""Shared analysis helpers for the mechanism-analysis notebook and make_figures.py.

Extracted from the original scripts/make_figures.py so both consumers
share one implementation.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap_ci(
    values,
    stat: Callable = np.mean,
    n: int = 1000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Bootstrap percentile CI for a scalar statistic over a 1-D array.

    Args:
        values: 1-D array-like (NaN values are dropped).
        stat: callable taking an axis=1 array, returning a scalar (default: np.mean).
        n: number of bootstrap resamples.
        alpha: significance level (0.05 -> 95% CI).
        rng: numpy Generator. Default `None` draws fresh system entropy on every
            call, so each CI sees independent resample indices. Pass an explicit
            seeded Generator (`np.random.default_rng(seed)`) for reproducibility.

    Returns:
        (lo, hi) tuple of floats. (NaN, NaN) if input has fewer than 2 valid values.
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return (float("nan"), float("nan"))
    if rng is None:
        rng = np.random.default_rng()
    idx = rng.integers(0, len(values), size=(n, len(values)))
    boot = stat(values[idx], axis=1)
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return lo, hi


def load_records(path) -> "pd.DataFrame":
    """Read sweep.jsonl, score per-row EM/F1, attach refusal flag and NRS.

    Args:
        path: pathlib.Path or str to sweep.jsonl.

    Returns:
        pandas DataFrame with one row per JSONL line plus columns
        em, f1, refused, nrs added.
    """
    import json
    import pandas as pd
    from slm_rag.eval.em_f1 import score_record
    from slm_rag.eval.nrs import compute_nrs
    from slm_rag.eval.refusal import is_refusal

    recs: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    for r in recs:
        em, f1 = score_record(r.get("answer", ""), r.get("gold", ""))
        r["em"], r["f1"] = em, f1
        r["refused"] = is_refusal(r.get("answer", "") or "")
    compute_nrs(recs)
    return pd.DataFrame(recs)


def fit_mixedlm_subset(
    work,
    formula: str | None = None,
    group_col: str = "grp",
) -> dict:
    """Fit a mixed-effects regression on a (sub)set of sweep data.

    The default formula matches §6 of the paper and includes a three-way
    `L_log:rho:C(pi)` term. §6's LR test did NOT support that three-way
    interaction (χ²=1.14, p=0.567) on the full sweep, and on smaller subsets
    (per-tau, per-quartile, per-dataset) it burns degrees of freedom and may
    not converge. Pass a 2-way `formula=` for subset fits if desired.

    p-values are computed via the survival function (`scipy.stats.norm.sf`)
    so very-significant coefficients (|z| > 8) do not collapse to 0.

    Args:
        work: pandas DataFrame with columns f1, L, rho, pi, method, model_id, dataset.
        formula: regression formula (default: paper §6 three-way form).
        group_col: random-intercept grouping column (default: 'grp' = model_id:dataset).

    Returns:
        Dict with keys 'coefs', 'ses', 'pvals' (pandas Series), 'fallback' (bool),
        'note' (str describing fit path taken).
    """
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from scipy.stats import norm

    if formula is None:
        formula = (
            "f1 ~ L_log + rho + C(pi) + C(method)"
            " + L_log:rho + L_log:C(pi) + rho:C(pi) + rho:C(method)"
            " + L_log:rho:C(pi)"
        )
    work = work.dropna(subset=["f1"]).copy()
    work["L_log"] = np.log(work["L"].astype(float))
    work["pi"] = pd.Categorical(work["pi"], categories=["begin", "middle", "end"])
    work["method"] = pd.Categorical(
        work["method"], categories=["vanilla", "bge_rerank", "cot", "ours"]
    )
    if group_col == "grp":
        work["grp"] = work["model_id"].astype(str) + ":" + work["dataset"].astype(str)

    try:
        fit = smf.mixedlm(formula, data=work, groups=work[group_col]).fit(reml=True)
        coefs = fit.params
        ses = fit.bse
        zvals = coefs / ses
        pvals = pd.Series(
            2 * norm.sf(np.abs(zvals.values)), index=coefs.index
        )
        return {
            "coefs": coefs, "ses": ses, "pvals": pvals,
            "fallback": False, "note": "mixedlm REML",
        }
    except (np.linalg.LinAlgError, ValueError, RuntimeError) as exc:
        Y = work["f1"]
        X = pd.get_dummies(
            work[["L_log", "rho", "pi", "method", group_col]],
            columns=["pi", "method", group_col], drop_first=True,
        ).astype(float)
        X = sm.add_constant(X)
        ols = sm.OLS(Y, X).fit()
        return {
            "coefs": ols.params, "ses": ols.bse, "pvals": ols.pvalues,
            "fallback": True,
            "note": f"OLS fallback ({type(exc).__name__}: {exc})",
        }

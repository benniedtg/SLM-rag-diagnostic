"""Generate §6 publication figures and tables from sweep.jsonl.

Usage (from hd-sit330-rag/):
    python -m scripts.make_figures \\
        --sweep ../artefacts/runs/sweep.jsonl \\
        --out-fig ../latex/figures \\
        --out-tab ../latex/tables

Produces:
    out-fig/fig_failure_modes.pdf
    out-tab/tab_mixed_effects.tex
    out-tab/tab_wilcoxon.tex
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slm_rag.analysis.mechanism import bootstrap_ci, load_records

# Wong / Okabe–Ito colorblind-safe palette
METHOD_COLOURS = {
    "vanilla":    "#0072B2",  # blue
    "ours":       "#D55E00",  # vermillion
    "bge_rerank": "#009E73",  # green
    "cot":        "#E69F00",  # orange
}
METHOD_LABELS = {
    "vanilla":    "Vanilla",
    "ours":       "RH-ACR",
    "bge_rerank": "BGE-rerank",
    "cot":        "CoT",
}
METHOD_ORDER = ["vanilla", "bge_rerank", "cot", "ours"]


def print_coverage(df: pd.DataFrame) -> None:
    print(f"\nLoaded {len(df):,} rows.\n")
    cov = (df.groupby(["model_id", "dataset", "method"])
             .size().reset_index(name="rows"))
    print("Coverage by (model, dataset, method):")
    for _, r in cov.iterrows():
        model = r["model_id"].split("/")[-1]
        print(f"  {model:30s}  {r['dataset']:10s}  {r['method']:12s}  {r['rows']:5d}")
    print()


# ---------------------------------------------------------------------------
# Figure 1 — Failure-mode panel
# ---------------------------------------------------------------------------

def _agg(df_slice: pd.DataFrame, x_col, metric: str):
    out: dict[str, list] = defaultdict(list)
    raw_vals = sorted(df_slice[x_col].unique(),
                       key=lambda v: ["begin", "middle", "end"].index(v)
                                     if isinstance(v, str) else float(v))
    for method in METHOD_ORDER:
        sub = df_slice[df_slice["method"] == method]
        for xv in raw_vals:
            vals = sub[sub[x_col] == xv][metric].values
            if len(vals) == 0:
                out[method].append({"mean": np.nan, "lo": np.nan, "hi": np.nan})
            else:
                lo, hi = bootstrap_ci(vals)
                out[method].append({"mean": float(np.mean(vals)),
                                     "lo": lo, "hi": hi})
    return out, raw_vals


def _plot_lines(ax, xs_plot, ys_per_method):
    for method in METHOD_ORDER:
        if method not in ys_per_method:
            continue
        ys = ys_per_method[method]
        means = [y["mean"] for y in ys]
        los   = [y["lo"]   for y in ys]
        his   = [y["hi"]   for y in ys]
        ax.plot(xs_plot, means, "-o", color=METHOD_COLOURS[method],
                label=METHOD_LABELS[method], linewidth=1.8, markersize=5)
        ax.fill_between(xs_plot, los, his,
                        color=METHOD_COLOURS[method], alpha=0.15)


def make_failure_mode_panel(df: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5,
                         "legend.fontsize": 8})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8),
                              gridspec_kw=dict(hspace=0.65, wspace=0.32))

    # (a) Semantic capture: F1 vs rho at L=32K, pi=middle, tau=hard_neg
    ax = axes[0, 0]
    slc = df[(df.L == 32768) & (df.pi == "middle") &
              ((df.tau == "hard_neg") | (df.rho == 0))]
    ys, xs = _agg(slc, "rho", "f1")
    _plot_lines(ax, xs, ys)
    ax.set_title("(a) F1 — Semantic capture\n$L{=}32$K, $\\pi{=}$middle, $\\tau{=}$hard-neg")
    ax.set_xlabel("Distractor density $\\rho$")
    ax.set_ylabel("token F1")
    ax.set_ylim(0, 1)
    ax.set_xticks(xs)

    # (b) Positional collapse: F1 vs pi at L=32K, rho=0.5, tau=hard_neg
    ax = axes[0, 1]
    slc = df[(df.L == 32768) & (df.rho == 0.5) & (df.tau == "hard_neg")]
    ys, xs = _agg(slc, "pi", "f1")
    _plot_lines(ax, list(range(len(xs))), ys)
    ax.set_title("(b) F2 — Positional collapse\n$L{=}32$K, $\\rho{=}0.5$, $\\tau{=}$hard-neg")
    ax.set_xlabel("Gold position $\\pi$")
    ax.set_ylabel("token F1")
    ax.set_xticks(list(range(len(xs))))
    ax.set_xticklabels(xs)
    ax.set_ylim(0, 1)

    # (c) Instruction drift: F1 - EM gap vs L at clean rho=0, pi=begin
    ax = axes[1, 0]
    slc = df[(df.pi == "begin") & (df.rho == 0.0)].copy()
    slc["f1_em_gap"] = slc["f1"] - slc["em"]
    ys, xs = _agg(slc, "L", "f1_em_gap")
    _plot_lines(ax, xs, ys)
    ax.set_title("(c) F3 — Instruction drift\nF1 − EM gap at $\\rho{=}0$, $\\pi{=}$begin")
    ax.set_xlabel("Context length $L$ (tokens)")
    ax.set_ylabel("F1 − EM (mean per row)")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x // 1024}K" for x in xs])

    # (d) Confident-wrong rate vs rho at L=32K, pi=middle, tau=hard_neg
    ax = axes[1, 1]
    slc = df[(df.L == 32768) & (df.pi == "middle") &
              ((df.tau == "hard_neg") | (df.rho == 0))].copy()
    slc["hallucinated"] = ((~slc["refused"]) & (slc["em"] == 0)).astype(float)
    ys, xs = _agg(slc, "rho", "hallucinated")
    _plot_lines(ax, xs, ys)
    ax.set_title("(d) F4 — Confident-wrong rate\n(abstention-failure proxy)")
    ax.set_xlabel("Distractor density $\\rho$")
    ax.set_ylabel("Pr(wrong $\\wedge$ not refused)")
    ax.set_ylim(0, 1)
    ax.set_xticks(xs)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.02), frameon=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_path}")


# ---------------------------------------------------------------------------
# Table 3 — Mixed-effects regression
# ---------------------------------------------------------------------------

def fit_mixed_effects(df: pd.DataFrame) -> str:
    import statsmodels.formula.api as smf
    import statsmodels.api as sm

    # Use token F1 as DV (NRS is ill-conditioned: median 0, heavy right tail,
    # max ~100 because EM(clean)=0 produces 0/0 fallbacks).  Drop C(tau) because
    # tau=none iff rho=0 by sweep design — perfectly collinear with rho.
    work = df.dropna(subset=["f1"]).copy()
    work["L_log"]  = np.log(work["L"].astype(float))
    work["pi"]     = pd.Categorical(work["pi"], categories=["begin", "middle", "end"])
    work["method"] = pd.Categorical(
        work["method"], categories=["vanilla", "bge_rerank", "cot", "ours"]
    )
    work["grp"]    = work["model_id"].astype(str) + ":" + work["dataset"].astype(str)

    full_formula = (
        "f1 ~ L_log + rho + C(pi) + C(method)"
        " + L_log:rho + L_log:C(pi) + rho:C(pi) + rho:C(method)"
        " + L_log:rho:C(pi)"
    )
    null_formula = full_formula.replace(" + L_log:rho:C(pi)", "")

    fallback_note = ""
    lr_stat = lr_p = float("nan")
    df_diff = 0
    try:
        full = smf.mixedlm(full_formula, data=work, groups=work["grp"]).fit(reml=True)
        # LR test requires ML, not REML
        full_ml = smf.mixedlm(full_formula, data=work, groups=work["grp"]).fit(reml=False)
        null_ml = smf.mixedlm(null_formula, data=work, groups=work["grp"]).fit(reml=False)
        lr_stat = float(2 * (full_ml.llf - null_ml.llf))
        df_diff = max(1, int(full_ml.params.shape[0] - null_ml.params.shape[0]))
        from scipy.stats import chi2, norm
        lr_p = float(1 - chi2.cdf(lr_stat, df_diff))
        coefs = full.params
        ses   = full.bse
        zvals = coefs / ses
        pvals = pd.Series(2 * (1 - norm.cdf(np.abs(zvals.values))),
                          index=coefs.index)
    except Exception as exc:
        fallback_note = (
            f"% mixedlm failed: {type(exc).__name__}: {exc}; using OLS fallback\n"
        )
        Y = work["f1"]
        X = pd.get_dummies(
            work[["L_log", "rho", "pi", "method", "grp"]],
            columns=["pi", "method", "grp"], drop_first=True,
        ).astype(float)
        X = sm.add_constant(X)
        ols = sm.OLS(Y, X).fit()
        coefs = ols.params
        ses   = ols.bse
        zvals = coefs / ses
        pvals = ols.pvalues

    wanted = [
        ("Intercept",                          "Intercept"),
        ("L_log",                              r"$\log L$"),
        ("rho",                                r"$\rho$"),
        ("C(pi)[T.middle]",                    r"$\pi_{\text{middle}}$"),
        ("C(pi)[T.end]",                       r"$\pi_{\text{end}}$"),
        ("C(method)[T.ours]",                  r"method$_{\text{RH-ACR}}$"),
        ("C(method)[T.bge_rerank]",            r"method$_{\text{BGE}}$"),
        ("C(method)[T.cot]",                   r"method$_{\text{CoT}}$"),
        ("L_log:rho",                          r"$\log L \times \rho$"),
        ("L_log:C(pi)[T.middle]",              r"$\log L \times \pi_{\text{middle}}$"),
        ("rho:C(pi)[T.middle]",                r"$\rho \times \pi_{\text{middle}}$"),
        ("rho:C(method)[T.ours]",              r"$\rho \times $RH-ACR"),
        ("L_log:rho:C(pi)[T.middle]",          r"$\log L \times \rho \times \pi_{\text{middle}}$"),
    ]
    n_tests = max(1, sum(1 for k, _ in wanted if k in coefs.index))

    lines = []
    lines.append(fallback_note + r"\begin{tabular}{lrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Term & $\beta$ & SE & $z$ & $p_{\text{Bonf}}$ \\")
    lines.append(r"\midrule")
    for key, pretty in wanted:
        if key not in coefs.index:
            continue
        beta = float(coefs[key]); se = float(ses[key])
        z = float(zvals[key]);    p = min(1.0, float(pvals[key]) * n_tests)
        lines.append(f"{pretty} & {beta:+.3f} & {se:.3f} & {z:+.2f} & {_fmt_p(p)} \\\\")
    lines.append(r"\midrule")
    if np.isfinite(lr_stat):
        lines.append(
            f"LR test $\\log L\\times\\rho\\times\\pi$ "
            f"& \\multicolumn{{3}}{{r}}{{$\\chi^2({df_diff})={lr_stat:.2f}$}} "
            f"& {_fmt_p(lr_p)} \\\\"
        )
    else:
        lines.append(
            r"LR test $\log L\times\rho\times\pi$ "
            r"& \multicolumn{4}{r}{(OLS fallback; LR test not computed)} \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-3:
        return r"$<0.001$"
    return f"{p:.3f}"


# ---------------------------------------------------------------------------
# Table 4 — Wilcoxon paired tests
# ---------------------------------------------------------------------------

def paired_wilcoxon_table(df: pd.DataFrame) -> str:
    from scipy.stats import wilcoxon

    pairs: dict[tuple, dict] = defaultdict(dict)
    for r in df.itertuples():
        pairs[(r.cell_id, r.query_id)][r.method] = r.f1

    rows = []
    baselines = ["vanilla", "bge_rerank", "cot"]
    n_tests = len(baselines)
    for base in baselines:
        ours, b = [], []
        for mm in pairs.values():
            if "ours" in mm and base in mm:
                ours.append(mm["ours"])
                b.append(mm[base])
        if len(ours) < 10:
            rows.append((base, len(ours), float("nan"), float("nan"),
                          float("nan"), float("nan"), float("nan")))
            continue
        delta = np.array(ours) - np.array(b)
        if np.all(delta == 0):
            w_stat, p_val = float("nan"), 1.0
        else:
            w_stat, p_val = wilcoxon(delta, zero_method="wilcox")
            w_stat = float(w_stat); p_val = float(p_val)
        med = float(np.median(delta))
        lo, hi = bootstrap_ci(delta, stat=np.median)
        rows.append((base, len(ours), w_stat, min(1.0, p_val * n_tests),
                      med, lo, hi))

    lines = []
    lines.append(r"\begin{tabular}{lrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"RH-ACR vs.\ & $n$ pairs & $W$ & $p_{\text{Bonf}}$ "
                  r"& med.\ $\Delta$F1 & 95\,\% CI \\")
    lines.append(r"\midrule")
    for base, n, w, p, med, lo, hi in rows:
        label = {"vanilla": "Vanilla", "bge_rerank": "BGE-rerank",
                 "cot":     "CoT"}[base]
        w_str   = "n/a" if not np.isfinite(w)   else f"{w:.0f}"
        med_str = "n/a" if not np.isfinite(med) else f"{med:+.3f}"
        ci_str  = "n/a" if not np.isfinite(lo)  else f"$[{lo:+.3f},\\,{hi:+.3f}]$"
        lines.append(
            f"{label} & {n} & {w_str} & {_fmt_p(p)} & {med_str} & {ci_str} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep",   default="../artefacts/runs/sweep.jsonl")
    ap.add_argument("--out-fig", default="../latex/figures")
    ap.add_argument("--out-tab", default="../latex/tables")
    args = ap.parse_args()

    sweep_path = Path(args.sweep)
    out_fig    = Path(args.out_fig)
    out_tab    = Path(args.out_tab)
    out_fig.mkdir(parents=True, exist_ok=True)
    out_tab.mkdir(parents=True, exist_ok=True)

    print(f"Reading {sweep_path} ...")
    df = load_records(sweep_path)
    print_coverage(df)

    print("Generating Figure 1 (failure-mode panel) ...")
    make_failure_mode_panel(df, out_fig / "fig_failure_modes.pdf")

    print("Generating Table 3 (mixed-effects regression) ...")
    (out_tab / "tab_mixed_effects.tex").write_text(fit_mixed_effects(df))
    print(f"  wrote {out_tab / 'tab_mixed_effects.tex'}")

    print("Generating Table 4 (Wilcoxon paired tests) ...")
    (out_tab / "tab_wilcoxon.tex").write_text(paired_wilcoxon_table(df))
    print(f"  wrote {out_tab / 'tab_wilcoxon.tex'}")

    print("\nDone.")


if __name__ == "__main__":
    sys.exit(main())

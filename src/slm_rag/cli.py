"""Click CLI entry points for the RH-ACR sweep pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click


@click.group()
def cli():
    """RH-ACR: Retrieval-Head Attention-Aware Context Reshaping."""


# ---------------------------------------------------------------------------
# identify-heads
# ---------------------------------------------------------------------------

@cli.command("identify-heads")
@click.option("--model-key", required=True, help="Key in configs/models/")
@click.option("--n-probes", default=500, show_default=True)
@click.option("--top-frac", default=0.05, show_default=True)
@click.option(
    "--artefacts-dir",
    default="artefacts",
    show_default=True,
    type=click.Path(),
)
def identify_heads(model_key: str, n_probes: int, top_frac: float, artefacts_dir: str):
    """Run NIAH probes to identify retrieval heads for MODEL_KEY."""
    from slm_rag.models import load_model
    from slm_rag.retrieval_heads import identify_retrieval_heads

    model, tokenizer = load_model(model_key)
    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads

    out = identify_retrieval_heads(
        model, tokenizer, model_key,
        num_layers=num_layers,
        num_heads=num_heads,
        n_probes=n_probes,
        top_frac=top_frac,
        artefacts_dir=Path(artefacts_dir),
    )
    click.echo(f"Wrote retrieval heads to {artefacts_dir}/retrieval_heads/{model_key}.json")
    click.echo(f"  {sum(len(v) for v in out.values())} heads selected across {len(out)} layers")


# ---------------------------------------------------------------------------
# sweep
# ---------------------------------------------------------------------------

@cli.command("sweep")
@click.option(
    "--config",
    default="configs/sweep_focused.yaml",
    show_default=True,
    type=click.Path(exists=True),
)
@click.option(
    "--sweep-path",
    default="artefacts/runs/sweep.jsonl",
    show_default=True,
    type=click.Path(),
)
@click.option("--tau-drop-multiplier", default=0.5, show_default=True)
@click.option(
    "--artefacts-dir",
    default="artefacts",
    show_default=True,
    type=click.Path(),
)
def sweep(config: str, sweep_path: str, tau_drop_multiplier: float, artefacts_dir: str):
    """Run the factorial sweep defined by CONFIG."""
    import yaml

    from slm_rag.models import load_model
    from slm_rag.scorer import load_retrieval_heads
    from slm_rag.sweep import run_sweep

    with open(config) as f:
        cfg = yaml.safe_load(f)

    cells: list[dict] = cfg["cells"]
    methods: list[str] = cfg.get("methods", ["vanilla", "ours", "bge_rerank", "cot"])
    queries_file: str = cfg["queries_file"]

    with open(queries_file) as f:
        all_queries = json.load(f)

    # Build queries_by_cell mapping
    queries_by_cell: dict[str, list[dict]] = {}
    for cell in cells:
        cell_id = cell["cell_id"]
        dataset = cell["dataset"]
        n = cfg.get("queries_per_cell", 100)
        queries_by_cell[cell_id] = all_queries[dataset][:n]

    artefacts_path = Path(artefacts_dir)

    def model_loader(model_key: str):
        model, tokenizer = load_model(model_key)
        retrieval_heads = load_retrieval_heads(model_key, artefacts_path)
        return model, tokenizer, model_key, model.config._name_or_path, retrieval_heads

    run_sweep(
        cells=cells,
        queries_by_cell=queries_by_cell,
        model_loader=model_loader,
        methods=methods,
        sweep_path=Path(sweep_path),
        tau_drop_multiplier=tau_drop_multiplier,
    )


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------

@cli.command("evaluate")
@click.option(
    "--sweep-path",
    default="artefacts/runs/sweep.jsonl",
    show_default=True,
    type=click.Path(exists=True),
)
@click.option(
    "--out",
    default="artefacts/runs/eval.jsonl",
    show_default=True,
    type=click.Path(),
)
@click.option("--nli/--no-nli", default=False, show_default=True,
              help="Run DeBERTa NLI faithfulness (slow, needs GPU).")
@click.option("--nli-sample", default=0.2, show_default=True,
              help="Fraction of records to score with NLI.")
def evaluate(sweep_path: str, out: str, nli: bool, nli_sample: float):
    """Compute EM, F1, NRS, refusal, and optionally NLI faithfulness."""
    import jsonlines

    from slm_rag.eval.em_f1 import score_record
    from slm_rag.eval.refusal import is_refusal

    records = []
    with jsonlines.open(sweep_path) as reader:
        for rec in reader:
            records.append(rec)

    click.echo(f"Loaded {len(records)} sweep records.", err=True)

    scored = []
    for rec in records:
        em, f1 = score_record(rec["answer"], rec["gold"])
        scored.append({
            **rec,
            "em": em,
            "f1": f1,
            "refusal": is_refusal(rec["answer"]),
        })

    if nli:
        from slm_rag.eval.nli_faithfulness import score_faithfulness
        import random
        sample = random.sample(scored, max(1, int(len(scored) * nli_sample)))
        click.echo(f"Running NLI faithfulness on {len(sample)} records …", err=True)
        faith_map = score_faithfulness(sample)
        for rec in scored:
            rec["nli_faithful"] = faith_map.get(rec["config_hash"])

    from slm_rag.eval.nrs import compute_nrs
    scored = compute_nrs(scored)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(out, mode="w") as writer:
        writer.write_all(scored)

    click.echo(f"Wrote {len(scored)} evaluated records to {out}")


# ---------------------------------------------------------------------------
# analyse
# ---------------------------------------------------------------------------

@cli.command("analyse")
@click.option(
    "--eval-path",
    default="artefacts/runs/eval.jsonl",
    show_default=True,
    type=click.Path(exists=True),
)
@click.option(
    "--out-dir",
    default="artefacts/results",
    show_default=True,
    type=click.Path(),
)
def analyse(eval_path: str, out_dir: str):
    """Aggregate results: pivot tables, Wilcoxon tests, ablation table."""
    import jsonlines
    import numpy as np

    records = []
    with jsonlines.open(eval_path) as reader:
        for rec in reader:
            records.append(rec)

    click.echo(f"Loaded {len(records)} evaluated records.", err=True)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Group by (model_id, dataset, method) → mean EM, mean F1
    from collections import defaultdict
    groups: dict[tuple, list] = defaultdict(list)
    for rec in records:
        key = (rec.get("model_id", "?"), rec.get("cell_id", "?").split("_")[0], rec["method"])
        groups[key].append(rec)

    rows = []
    for (model_id, dataset, method), recs in sorted(groups.items()):
        em_vals = [r["em"] for r in recs]
        f1_vals = [r["f1"] for r in recs]
        rows.append({
            "model_id": model_id,
            "dataset": dataset,
            "method": method,
            "n": len(recs),
            "em_mean": float(np.mean(em_vals)),
            "f1_mean": float(np.mean(f1_vals)),
        })

    summary_path = out / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(rows, f, indent=2)
    click.echo(f"Summary table → {summary_path}")

    _wilcoxon_ablation(records, out)
    click.echo("Analysis complete.")


def _wilcoxon_ablation(records: list[dict], out: Path) -> None:
    from collections import defaultdict
    from scipy.stats import wilcoxon
    import numpy as np

    cell_pairs: dict[str, dict[int, dict]] = defaultdict(dict)
    for rec in records:
        if rec["method"] in ("ours", "vanilla"):
            cell_pairs[rec["cell_id"]].setdefault(rec["query_id"], {})[rec["method"]] = rec

    results = []
    for cell_id, qmap in cell_pairs.items():
        ours_f1, van_f1 = [], []
        for qid, methods in qmap.items():
            if "ours" in methods and "vanilla" in methods:
                ours_f1.append(methods["ours"]["f1"])
                van_f1.append(methods["vanilla"]["f1"])
        if len(ours_f1) < 10:
            continue
        try:
            stat, p = wilcoxon(ours_f1, van_f1)
        except Exception:
            stat, p = float("nan"), float("nan")
        results.append({
            "cell_id": cell_id,
            "n_pairs": len(ours_f1),
            "ours_f1_mean": float(np.mean(ours_f1)),
            "vanilla_f1_mean": float(np.mean(van_f1)),
            "wilcoxon_stat": stat,
            "p_value": p,
        })

    wilcoxon_path = out / "wilcoxon.json"
    with open(wilcoxon_path, "w") as f:
        json.dump(results, f, indent=2)
    click.echo(f"Wilcoxon results → {wilcoxon_path}")

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
import json
from pathlib import Path
from typing import Any
import urllib.request

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dedup_lab.cluster import (
    DedupRules,
    DeduplicationPipeline,
    build_document_signature,
    classify_pair,
)
from dedup_lab.minhash import build_datasketch_minhash, build_pure_minhash
from dedup_lab.normalize import normalize_text
from dedup_lab.shingle import char_shingles
from eval.metrics import (
    compute_binary_metrics,
    compute_minhash_error,
    compute_partial_overlap_recall,
    compute_template_fp_rate,
    compute_transformation_breakdown,
    evaluate_collection_overlap,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = REPO_ROOT / ".cache" / "hf_benchmark"
DEFAULT_OUT_DIR = REPO_ROOT / "eval_outputs"
HF_BASE_URL = (
    "https://huggingface.co/datasets/"
    "JimmyParker-Verycore/near-duplicate-text-benchmark/resolve/main"
)
BENCHMARK_FILES = (
    "pairs.jsonl",
    "collection_a.jsonl",
    "collection_b.jsonl",
    "collection_b_truth.jsonl",
    "ground_truth_summary.json",
)


def ensure_benchmark_files(cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for filename in BENCHMARK_FILES:
        dest = cache_dir / filename
        if not dest.exists():
            url = f"{HF_BASE_URL}/{filename}"
            with urllib.request.urlopen(url, timeout=60) as resp:
                dest.write_bytes(resp.read())
    return cache_dir


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run_threshold_sweep(
    pairs: Sequence[dict[str, Any]],
    rules: DedupRules,
    thresholds: Sequence[float] = (
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.78,
        0.80,
        0.85,
        0.90,
    ),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    signatures = [
        (
            build_document_signature(
                f"{row['pair_id']}_a",
                row["text_a"],
                rules,
                include_pure_minhash=False,
                include_datasketch_minhash=False,
            ),
            build_document_signature(
                f"{row['pair_id']}_b",
                row["text_b"],
                rules,
                include_pure_minhash=False,
                include_datasketch_minhash=False,
            ),
        )
        for row in pairs
    ]
    y_true = [bool(row["is_duplicate"]) for row in pairs]
    sweep_rows: list[dict[str, Any]] = []

    for t in thresholds:
        pred_char5 = [float(row["jaccard_char5"]) >= t for row in pairs]
        pred_word3 = [float(row["jaccard_word3"]) >= t for row in pairs]

        for mode, preds in (
            ("char5_exact", pred_char5),
            ("word3_exact", pred_word3),
        ):
            binary = compute_binary_metrics(y_true, preds)
            tmpl = compute_template_fp_rate(pairs, preds)
            rels = ["near_duplicate" if p else "unrelated" for p in preds]
            partial = compute_partial_overlap_recall(pairs, rels)
            sweep_rows.append(
                {
                    "mode": mode,
                    "threshold": t,
                    **binary,
                    **tmpl,
                    **partial,
                }
            )

        tuned_rules = replace(rules, near_jaccard_char5=t)
        for mode, use_guard in (
            ("cascade_no_guard", False),
            ("cascade_with_guard", True),
        ):
            verdicts = [
                classify_pair(
                    sig_a,
                    sig_b,
                    tuned_rules,
                    use_template_guard=use_guard,
                )
                for sig_a, sig_b in signatures
            ]
            preds = [v.is_duplicate for v in verdicts]
            rels = [v.relation for v in verdicts]
            binary = compute_binary_metrics(y_true, preds)
            tmpl = compute_template_fp_rate(pairs, preds)
            partial = compute_partial_overlap_recall(pairs, rels)
            sweep_rows.append(
                {
                    "mode": mode,
                    "threshold": t,
                    **binary,
                    **tmpl,
                    **partial,
                }
            )

    default_verdicts = [
        classify_pair(sig_a, sig_b, rules, use_template_guard=True)
        for sig_a, sig_b in signatures
    ]
    default_rels = [v.relation for v in default_verdicts]
    default_preds = [v.is_duplicate for v in default_verdicts]
    default_summary = {
        "binary": compute_binary_metrics(y_true, default_preds),
        "template_fp": compute_template_fp_rate(pairs, default_preds),
        "partial_overlap": compute_partial_overlap_recall(pairs, default_rels),
        "transformation_breakdown": compute_transformation_breakdown(
            pairs, default_rels
        ),
    }

    pair_points = [
        {
            "pair_id": row["pair_id"],
            "label": row["label"],
            "transformation": row["transformation"],
            "jaccard_char5": verdict.jaccard_char5,
            "jaccard_word3": verdict.jaccard_word3,
            "max_containment": max(
                verdict.containment_a_in_b, verdict.containment_b_in_a
            ),
            "anchor_containment": verdict.anchor_containment,
            "predicted_relation": verdict.relation,
        }
        for row, verdict in zip(pairs, default_verdicts)
    ]

    return sweep_rows, pair_points, default_summary


def run_minhash_parity_benchmark(
    pairs: Sequence[dict[str, Any]],
    num_perms: Sequence[int] = (32, 64, 128, 256),
    sample_size: int = 400,
) -> list[dict[str, Any]]:
    subset = pairs[:sample_size]
    shingle_pairs = [
        (
            char_shingles(normalize_text(row["text_a"]), k=5),
            char_shingles(normalize_text(row["text_b"]), k=5),
            float(row["jaccard_char5"]),
        )
        for row in subset
    ]
    results: list[dict[str, Any]] = []
    for k in num_perms:
        exact_vals: list[float] = []
        pure_vals: list[float] = []
        ds_vals: list[float] = []
        for s_a, s_b, exact_j in shingle_pairs:
            exact_vals.append(exact_j)
            pure_vals.append(
                build_pure_minhash(s_a, num_perm=k, seed=42).jaccard(
                    build_pure_minhash(s_b, num_perm=k, seed=42)
                )
            )
            ds_vals.append(
                float(
                    build_datasketch_minhash(s_a, num_perm=k, seed=42).jaccard(
                        build_datasketch_minhash(s_b, num_perm=k, seed=42)
                    )
                )
            )
        results.append(
            {
                "num_perm": k,
                "sample_size": len(subset),
                "pure_minhash": compute_minhash_error(exact_vals, pure_vals),
                "datasketch_minhash": compute_minhash_error(exact_vals, ds_vals),
            }
        )
    return results


def build_sweep_figures(
    sweep_rows: Sequence[dict[str, Any]],
    pair_points: Sequence[dict[str, Any]],
    out_dir: Path,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_sweep = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Duplicate Detection F1 vs Threshold",
            "Template Sibling False Positive Rate vs Threshold",
        ),
    )
    modes = (
        ("char5_exact", "Char 5-gram Exact"),
        ("word3_exact", "Word 3-gram Exact"),
        ("cascade_no_guard", "Cascade (No Template Guard)"),
        ("cascade_with_guard", "Cascade (With Template Guard)"),
    )
    for mode_key, label in modes:
        rows = [r for r in sweep_rows if r["mode"] == mode_key]
        xs = [r["threshold"] for r in rows]
        fig_sweep.add_trace(
            go.Scatter(
                x=xs,
                y=[r["f1"] for r in rows],
                mode="lines+markers",
                name=label,
            ),
            row=1,
            col=1,
        )
        fig_sweep.add_trace(
            go.Scatter(
                x=xs,
                y=[r["template_fp_rate"] for r in rows],
                mode="lines+markers",
                name=label,
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    fig_sweep.update_xaxes(title_text="Jaccard Threshold", row=1, col=1)
    fig_sweep.update_xaxes(title_text="Jaccard Threshold", row=1, col=2)
    fig_sweep.update_yaxes(title_text="F1 Score", range=[0, 1.05], row=1, col=1)
    fig_sweep.update_yaxes(
        title_text="Template Sibling FP Rate", range=[-0.02, 1.05], row=1, col=2
    )
    fig_sweep.update_layout(
        title="Threshold Sweep: F1 vs Template Sibling False Positives",
        template="plotly_white",
        height=460,
    )
    sweep_path = out_dir / "threshold_sweep.html"
    fig_sweep.write_html(str(sweep_path), include_plotlyjs="cdn")

    fig_scatter = go.Figure()
    labels_order = (
        "exact_duplicate",
        "near_duplicate",
        "partial_overlap",
        "template_sibling",
        "heavy_rewrite",
        "unrelated",
    )
    for lbl in labels_order:
        pts = [p for p in pair_points if p["label"] == lbl]
        if not pts:
            continue
        fig_scatter.add_trace(
            go.Scatter(
                x=[p["jaccard_char5"] for p in pts],
                y=[p["max_containment"] for p in pts],
                mode="markers",
                name=lbl,
                opacity=0.65,
                text=[
                    f"{p['pair_id']} ({p['transformation']}) -> {p['predicted_relation']}"
                    for p in pts
                ],
                hoverinfo="text+x+y",
            )
        )
    fig_scatter.update_layout(
        title="Char 5-gram Jaccard vs Max Directional Containment",
        xaxis_title="Exact Char 5-gram Jaccard",
        yaxis_title="Max Containment max(C(A⊂B), C(B⊂A))",
        template="plotly_white",
        height=540,
    )
    scatter_path = out_dir / "jaccard_vs_containment.html"
    fig_scatter.write_html(str(scatter_path), include_plotlyjs="cdn")

    return sweep_path, scatter_path


def run_full_evaluation(
    out_dir: Path = DEFAULT_OUT_DIR,
    fixture_only: bool = False,
    rules_path: Path | None = None,
) -> dict[str, Any]:
    rules = DedupRules.from_json(rules_path) if rules_path else DedupRules.from_json()
    out_dir.mkdir(parents=True, exist_ok=True)

    if fixture_only:
        fixture_path = REPO_ROOT / "contracts" / "test_pairs_fixture.json"
        pairs = json.loads(fixture_path.read_text(encoding="utf-8"))["pairs"]
        collection_eval: dict[str, Any] | None = None
    else:
        cache_dir = ensure_benchmark_files()
        pairs = load_jsonl(cache_dir / "pairs.jsonl")
        coll_a = [
            (r["id"], r["text"]) for r in load_jsonl(cache_dir / "collection_a.jsonl")
        ]
        coll_b = [
            (r["id"], r["text"]) for r in load_jsonl(cache_dir / "collection_b.jsonl")
        ]
        truth = load_jsonl(cache_dir / "collection_b_truth.jsonl")
        pipeline = DeduplicationPipeline(rules=rules, backend="datasketch")
        overlap_res = pipeline.measure_overlap(coll_a, coll_b)
        collection_eval = {
            "counts": overlap_res["counts"],
            "matched_total": overlap_res["matched_total"],
            "matched_share": round(overlap_res["matched_share"], 4),
            "metrics": evaluate_collection_overlap(overlap_res, truth),
        }

    sweep_rows, pair_points, default_summary = run_threshold_sweep(pairs, rules)
    parity = run_minhash_parity_benchmark(
        pairs, sample_size=min(len(pairs), 400)
    )
    sweep_html, scatter_html = build_sweep_figures(
        sweep_rows, pair_points, out_dir
    )

    report = {
        "pair_count": len(pairs),
        "default_rules_summary": default_summary,
        "sweep_rows": sweep_rows,
        "minhash_parity": parity,
        "collection_overlap_eval": collection_eval,
        "figures": {
            "threshold_sweep": str(sweep_html),
            "jaccard_vs_containment": str(scatter_html),
        },
    }
    report_path = out_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run threshold sweep and benchmark evaluation."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fixture-only", action="store_true")
    parser.add_argument("--rules", type=Path, default=None)
    args = parser.parse_args()
    report = run_full_evaluation(
        out_dir=args.out_dir,
        fixture_only=args.fixture_only,
        rules_path=args.rules,
    )
    print(json.dumps(report["default_rules_summary"], indent=2))
    if report["collection_overlap_eval"] is not None:
        print(json.dumps(report["collection_overlap_eval"], indent=2))


if __name__ == "__main__":
    main()

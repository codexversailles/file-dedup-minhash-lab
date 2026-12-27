from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer

from dedup_lab.cluster import (
    DEFAULT_RULES_PATH,
    DedupRules,
    DeduplicationPipeline,
    build_document_signature,
    classify_pair,
)

app = typer.Typer(
    name="dedup-lab",
    help="Zero-LLM file and text deduplication lab (MinHash, LSH Ensemble, Union-Find).",
    no_args_is_help=True,
)
console = Console()


def _read_text_or_literal(value: str) -> tuple[str, str]:
    candidate = Path(value)
    if candidate.is_file():
        return candidate.name, candidate.read_text(encoding="utf-8")
    return "inline", value


def _load_documents(
    input_path: Path, text_field: str = "text", id_field: str = "id"
) -> list[tuple[str, str]]:
    if input_path.is_dir():
        docs: list[tuple[str, str]] = []
        for file_path in sorted(input_path.rglob("*")):
            if file_path.is_file():
                docs.append(
                    (
                        str(file_path.relative_to(input_path)),
                        file_path.read_text(encoding="utf-8", errors="ignore"),
                    )
                )
        return docs

    if input_path.suffix.lower() == ".jsonl":
        docs = []
        with input_path.open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                doc_id = str(row.get(id_field, f"doc_{idx:05d}"))
                docs.append((doc_id, str(row[text_field])))
        return docs

    raise typer.BadParameter(
        f"Expected a directory or .jsonl file, got: {input_path}"
    )


@app.command()
def compare(
    left: str = typer.Argument(..., help="File path or inline text A."),
    right: str = typer.Argument(..., help="File path or inline text B."),
    rules_path: Path = typer.Option(DEFAULT_RULES_PATH, "--rules"),
    no_template_guard: bool = typer.Option(False, "--no-template-guard"),
) -> None:
    rules = DedupRules.from_json(rules_path)
    label_a, text_a = _read_text_or_literal(left)
    label_b, text_b = _read_text_or_literal(right)
    sig_a = build_document_signature(
        f"A:{label_a}",
        text_a,
        rules,
        include_pure_minhash=True,
        include_datasketch_minhash=True,
    )
    sig_b = build_document_signature(
        f"B:{label_b}",
        text_b,
        rules,
        include_pure_minhash=True,
        include_datasketch_minhash=True,
    )
    verdict = classify_pair(
        sig_a, sig_b, rules, use_template_guard=not no_template_guard
    )

    table = Table(title="Pair Comparison Diagnostics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Verdict", f"[bold]{verdict.relation}[/bold] ({verdict.reason})")
    table.add_row("Duplicate", str(verdict.is_duplicate))
    table.add_row("Exact Char-5 Jaccard", f"{verdict.jaccard_char5:.4f}")
    table.add_row("Exact Word-3 Jaccard", f"{verdict.jaccard_word3:.4f}")
    table.add_row(
        "Containment (A⊂B / B⊂A)",
        f"{verdict.containment_a_in_b:.4f} / {verdict.containment_b_in_a:.4f}",
    )
    table.add_row("Length Ratio", f"{verdict.len_ratio:.4f}")
    table.add_row(
        "Anchor Containment",
        "n/a"
        if verdict.anchor_containment is None
        else f"{verdict.anchor_containment:.4f}",
    )
    table.add_row(
        "Pure-Python MinHash Est.",
        "n/a"
        if verdict.pure_minhash_jaccard is None
        else f"{verdict.pure_minhash_jaccard:.4f}",
    )
    table.add_row(
        "datasketch 2.1.0 MinHash Est.",
        "n/a"
        if verdict.datasketch_minhash_jaccard is None
        else f"{verdict.datasketch_minhash_jaccard:.4f}",
    )
    console.print(table)


@app.command()
def cluster(
    input_path: Path = typer.Argument(..., help="Directory of files or .jsonl corpus."),
    rules_path: Path = typer.Option(DEFAULT_RULES_PATH, "--rules"),
    backend: str = typer.Option("datasketch", "--backend", help="pure or datasketch"),
    include_partial: bool = typer.Option(False, "--include-partial"),
    no_template_guard: bool = typer.Option(False, "--no-template-guard"),
    text_field: str = typer.Option("text", "--text-field"),
    id_field: str = typer.Option("id", "--id-field"),
    output_json: Optional[Path] = typer.Option(None, "--output-json"),
) -> None:
    rules = DedupRules.from_json(rules_path)
    docs = _load_documents(input_path, text_field=text_field, id_field=id_field)
    pipeline = DeduplicationPipeline(
        rules=rules,
        backend=backend,
        use_template_guard=not no_template_guard,
        include_partial_in_clusters=include_partial,
    )
    summary = pipeline.cluster_documents(docs)

    multi_clusters = [c for c in summary.clusters if len(c) > 1]
    console.print(
        Panel.fit(
            f"Documents: {len(docs)} | Clusters: {len(summary.clusters)} "
            f"(Multi-doc: {len(multi_clusters)})\n"
            f"Exact pairs: {summary.exact_pairs} | Near pairs: {summary.near_pairs} | "
            f"Partial overlaps: {summary.partial_pairs} | "
            f"Template siblings blocked: {summary.template_siblings_blocked}",
            title="Deduplication Cluster Summary",
        )
    )

    if multi_clusters:
        table = Table(title="Top Multi-Document Clusters")
        table.add_column("Canonical ID", style="green")
        table.add_column("Size", justify="right")
        table.add_column("Members")
        for members in multi_clusters[:20]:
            table.add_row(members[0], str(len(members)), ", ".join(members[:8]))
        console.print(table)

    if output_json is not None:
        payload = {
            "documents": len(docs),
            "clusters": summary.clusters,
            "exact_pairs": summary.exact_pairs,
            "near_pairs": summary.near_pairs,
            "partial_pairs": summary.partial_pairs,
            "template_siblings_blocked": summary.template_siblings_blocked,
        }
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@app.command()
def overlap(
    collection_a: Path = typer.Argument(..., help="Reference corpus A (.jsonl or dir)."),
    collection_b: Path = typer.Argument(..., help="Query corpus B (.jsonl or dir)."),
    rules_path: Path = typer.Option(DEFAULT_RULES_PATH, "--rules"),
    no_template_guard: bool = typer.Option(False, "--no-template-guard"),
    text_field: str = typer.Option("text", "--text-field"),
    id_field: str = typer.Option("id", "--id-field"),
) -> None:
    rules = DedupRules.from_json(rules_path)
    docs_a = _load_documents(collection_a, text_field=text_field, id_field=id_field)
    docs_b = _load_documents(collection_b, text_field=text_field, id_field=id_field)
    pipeline = DeduplicationPipeline(
        rules=rules,
        backend="datasketch",
        use_template_guard=not no_template_guard,
    )
    result = pipeline.measure_overlap(docs_a, docs_b)

    table = Table(title="Directional Overlap Report (B in A)")
    table.add_column("Category", style="cyan")
    table.add_column("Count", justify="right")
    table.add_column("Share of B", justify="right")
    total_b = result["collection_b_count"] or 1
    for key in (
        "exact_duplicate",
        "near_duplicate",
        "partial_overlap",
        "template_sibling",
        "new",
    ):
        cnt = result["counts"].get(key, 0)
        table.add_row(key, str(cnt), f"{100.0 * cnt / total_b:.2f}%")
    table.add_row(
        "[bold]Total Matched (Exact+Near+Partial)[/bold]",
        f"[bold]{result['matched_total']}[/bold]",
        f"[bold]{100.0 * result['matched_share']:.2f}%[/bold]",
    )
    console.print(table)


@app.command()
def sweep(
    out_dir: Path = typer.Option(Path("eval_outputs"), "--out-dir"),
    fixture_only: bool = typer.Option(False, "--fixture-only"),
    rules_path: Optional[Path] = typer.Option(None, "--rules"),
) -> None:
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from eval.sweep_thresholds import run_full_evaluation

    report = run_full_evaluation(
        out_dir=out_dir, fixture_only=fixture_only, rules_path=rules_path
    )
    summary = report["default_rules_summary"]
    binary = summary["binary"]
    tmpl = summary["template_fp"]
    partial = summary["partial_overlap"]

    table = Table(title=f"Benchmark Evaluation ({report['pair_count']} pairs)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Accuracy", f"{binary['accuracy']:.4f}")
    table.add_row("Precision", f"{binary['precision']:.4f}")
    table.add_row("Recall", f"{binary['recall']:.4f}")
    table.add_row("F1", f"{binary['f1']:.4f}")
    table.add_row("Template Sibling FP Rate", f"{tmpl['template_fp_rate']:.4f}")
    table.add_row("Partial Overlap Recall", f"{partial['partial_recall']:.4f}")
    console.print(table)
    console.print(f"Report written to: {out_dir / 'eval_report.json'}")


if __name__ == "__main__":
    app()

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from dedup_lab.cli import app
from dedup_lab.cluster import (
    DedupRules,
    DeduplicationPipeline,
    UnionFind,
    build_document_signature,
    classify_pair,
)


def test_union_find_transitive_components_and_determinism() -> None:
    uf = UnionFind(["c", "a", "b", "d"])
    assert uf.union("b", "c") is True
    assert uf.union("a", "b") is True
    assert uf.union("a", "c") is False
    assert uf.find("a") == uf.find("b") == uf.find("c")
    assert uf.find("d") != uf.find("a")
    assert uf.components() == [["a", "b", "c"], ["d"]]


def test_pipeline_separates_exact_near_partial_and_template_siblings() -> None:
    rules = DedupRules.from_json()
    base = (
        "At 06:23 on 5 December, the crew was called to the fire hydrant on Quarry Way in Tampere. "
        "On arrival the drive belt was found burnt out. The unit was isolated for 246 minutes "
        "while the part was replaced. Follow-up work is scheduled within 19 days. Logged by Tobias Iyer."
    )
    format_variant = (
        "at 0623 on 5 december  the crew was called to the fire hydrant on quarry way in tampere "
        "on arrival the drive belt was found burnt out the unit was isolated for 246 minutes "
        "while the part was replaced followup work is scheduled within 19 days logged by tobias iyer"
    )
    light_edit = (
        "At 06:23 on 5 December, the crew was called to the fire hydrant on Quarry Way in Tampere. "
        "On arrival the drive belt was found burnt out. The unit was isolated for 246 minutes "
        "while the component was replaced. Follow-up work is scheduled within 19 days. Logged by Tobias Iyer."
    )
    truncated = (
        "At 06:23 on 5 December, the crew was called to the fire hydrant on Quarry Way in Tampere. "
        "On arrival the drive belt was found burnt out."
    )
    template_sibling = (
        "At 14:15 on 19 March, the crew was called to the storm drain gate on Harbour Road in Leeds. "
        "On arrival the intake valve was found corroded. The unit was isolated for 85 minutes "
        "while the seal was replaced. Follow-up work is scheduled within 7 days. Logged by Mateo Osei."
    )

    docs = [
        ("doc_base", base),
        ("doc_fmt", format_variant),
        ("doc_edit", light_edit),
        ("doc_trunc", truncated),
        ("doc_sibling", template_sibling),
    ]

    pipeline = DeduplicationPipeline(rules=rules, backend="pure")
    summary = pipeline.cluster_documents(docs)

    cluster_map = {member: idx for idx, grp in enumerate(summary.clusters) for member in grp}
    assert cluster_map["doc_base"] == cluster_map["doc_fmt"] == cluster_map["doc_edit"]
    assert cluster_map["doc_sibling"] != cluster_map["doc_base"]
    assert cluster_map["doc_trunc"] != cluster_map["doc_base"]
    assert summary.partial_pairs >= 1

    pipeline_with_partial = DeduplicationPipeline(
        rules=rules, backend="datasketch", include_partial_in_clusters=True
    )
    summary_with_partial = pipeline_with_partial.cluster_documents(docs)
    cmap2 = {
        member: idx
        for idx, grp in enumerate(summary_with_partial.clusters)
        for member in grp
    }
    assert cmap2["doc_trunc"] == cmap2["doc_base"]
    assert cmap2["doc_sibling"] != cmap2["doc_base"]


def test_cli_compare_and_cluster(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "compare",
            "Invoice 1042 for Northwind Logistics due 14 March.",
            "invoice 1042 for northwind logistics due 14 march",
        ],
    )
    assert res.exit_code == 0
    assert "exact_duplicate" in res.stdout

    corpus = tmp_path / "sample.jsonl"
    rows = [
        {"id": "d1", "text": "Invoice 1042 for Northwind Logistics due 14 March in Leeds."},
        {"id": "d2", "text": "invoice 1042 for northwind logistics due 14 march in leeds"},
        {"id": "d3", "text": "Completely unrelated product description for a ceramic desk lamp."},
    ]
    corpus.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    out_json = tmp_path / "clusters.json"
    res_cluster = runner.invoke(
        app, ["cluster", str(corpus), "--output-json", str(out_json)]
    )
    assert res_cluster.exit_code == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["clusters"] == [["d1", "d2"], ["d3"]]


def test_template_guard_blocks_high_char_overlap_sibling() -> None:
    rules = DedupRules.from_json()
    sig_a = build_document_signature(
        "a",
        "At 10:27 on 28 October, the crew was called to the traffic signal on Mill Lane in Plovdiv. "
        "No injuries were reported and the area was cleared by 19:47. Follow-up work is scheduled within 15 days. Logged by Dmitri Brennan.",
        rules,
        include_pure_minhash=False,
        include_datasketch_minhash=False,
    )
    sig_b = build_document_signature(
        "b",
        "At 03:32 on 21 July, the crew was called to the storm drain gate on Harbour Road in Leeds. "
        "No injuries were reported and the area was cleared by 03:08. Follow-up work is scheduled within 10 days. Logged by Mateo Osei.",
        rules,
        include_pure_minhash=False,
        include_datasketch_minhash=False,
    )
    verdict = classify_pair(sig_a, sig_b, rules, use_template_guard=True)
    assert verdict.relation == "template_sibling"
    assert verdict.is_duplicate is False


def test_numeric_fact_conflict_blocks_material_contract_amendment() -> None:
    rules = DedupRules.from_json()
    sig_a = build_document_signature(
        "a",
        "This Agreement is entered into by Orchid Software and Redfern Holdings on 16 September 2021. "
        "The Supplier shall deliver the services described in Schedule D within 46 business days of each purchase order. "
        "Either party may terminate this Agreement on 23 days written notice.",
        rules,
        include_pure_minhash=False,
        include_datasketch_minhash=False,
    )
    sig_b = build_document_signature(
        "b",
        "This Agreement is entered into by Orchid Software and Redfern Holdings on 16 September 2021. "
        "The Supplier shall deliver the services described in Schedule D within 44 business days of each purchase order. "
        "Either party may terminate this Agreement on 12 days written notice.",
        rules,
        include_pure_minhash=False,
        include_datasketch_minhash=False,
    )
    verdict = classify_pair(sig_a, sig_b, rules, use_template_guard=True)
    assert verdict.jaccard_char5 > 0.90
    assert verdict.is_duplicate is False
    assert verdict.relation == "template_sibling"


from __future__ import annotations

import json
from pathlib import Path

from dedup_lab.cluster import DedupRules, build_document_signature, classify_pair
from eval.metrics import (
    compute_binary_metrics,
    compute_partial_overlap_recall,
    compute_template_fp_rate,
)
from eval.sweep_thresholds import run_threshold_sweep

REPO_ROOT = Path(__file__).resolve().parents[1]
RULES_PATH = REPO_ROOT / "contracts" / "dedup_rules.json"
FIXTURE_PATH = REPO_ROOT / "contracts" / "test_pairs_fixture.json"


def test_dedup_rules_contract_loads_valid_thresholds() -> None:
    rules = DedupRules.from_json(RULES_PATH)
    assert rules.char_k == 5
    assert rules.word_k == 3
    assert rules.num_perm == 128
    assert 0.0 < rules.lsh_threshold < 1.0
    assert 0.0 < rules.near_jaccard_char5 < 1.0
    assert 0.0 < rules.partial_containment_char5 <= 1.0


def test_fixture_contract_achieves_high_f1_and_zero_template_fp() -> None:
    rules = DedupRules.from_json(RULES_PATH)
    pairs = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["pairs"]

    y_true = [bool(row["is_duplicate"]) for row in pairs]
    verdicts = [
        classify_pair(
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
            rules,
            use_template_guard=True,
        )
        for row in pairs
    ]

    binary = compute_binary_metrics(y_true, [v.is_duplicate for v in verdicts])
    tmpl = compute_template_fp_rate(pairs, [v.is_duplicate for v in verdicts])
    partial = compute_partial_overlap_recall(pairs, [v.relation for v in verdicts])

    assert binary["accuracy"] == 1.0
    assert binary["f1"] == 1.0
    assert tmpl["template_fp_rate"] == 0.0
    assert partial["partial_exact_recall"] == 1.0


def test_threshold_sweep_runs_offline_on_fixture() -> None:
    rules = DedupRules.from_json(RULES_PATH)
    pairs = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["pairs"]
    sweep_rows, pair_points, summary = run_threshold_sweep(
        pairs, rules, thresholds=(0.60, 0.78, 0.90)
    )
    assert len(sweep_rows) == 12
    assert len(pair_points) == len(pairs)
    assert summary["template_fp"]["template_fp_rate"] == 0.0

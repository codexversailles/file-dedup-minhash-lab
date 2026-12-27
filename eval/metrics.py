from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import math
from typing import Any


def compute_binary_metrics(
    y_true: Sequence[bool], y_pred: Sequence[bool]
) -> dict[str, float | int]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_template_fp_rate(
    records: Sequence[dict[str, Any]], y_pred: Sequence[bool]
) -> dict[str, float | int]:
    template_total = 0
    template_fp = 0
    for rec, pred in zip(records, y_pred):
        if rec.get("label") == "template_sibling":
            template_total += 1
            if pred:
                template_fp += 1
    rate = template_fp / template_total if template_total else 0.0
    return {
        "template_total": template_total,
        "template_fp": template_fp,
        "template_fp_rate": round(rate, 4),
    }


def compute_partial_overlap_recall(
    records: Sequence[dict[str, Any]], predicted_relations: Sequence[str]
) -> dict[str, float | int]:
    total = 0
    detected_any = 0
    detected_exact_partial = 0
    for rec, rel in zip(records, predicted_relations):
        if rec.get("label") == "partial_overlap":
            total += 1
            if rel in {"partial_overlap", "near_duplicate", "exact_duplicate"}:
                detected_any += 1
            if rel == "partial_overlap":
                detected_exact_partial += 1
    return {
        "partial_total": total,
        "partial_detected_any": detected_any,
        "partial_detected_exact": detected_exact_partial,
        "partial_recall": round(detected_any / total, 4) if total else 0.0,
        "partial_exact_recall": (
            round(detected_exact_partial / total, 4) if total else 0.0
        ),
    }


def compute_transformation_breakdown(
    records: Sequence[dict[str, Any]], predicted_relations: Sequence[str]
) -> dict[str, dict[str, int]]:
    breakdown: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for rec, rel in zip(records, predicted_relations):
        tx = str(rec.get("transformation", "unknown"))
        breakdown[tx][rel] += 1
    return {tx: dict(counts) for tx, counts in sorted(breakdown.items())}


def compute_minhash_error(
    exact_scores: Sequence[float], estimated_scores: Sequence[float]
) -> dict[str, float]:
    if not exact_scores:
        return {"mae": 0.0, "rmse": 0.0, "max_abs_error": 0.0}
    diffs = [abs(a - b) for a, b in zip(exact_scores, estimated_scores)]
    mae = sum(diffs) / len(diffs)
    rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs))
    return {
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "max_abs_error": round(max(diffs), 5),
    }


def evaluate_collection_overlap(
    overlap_result: dict[str, Any], truth_records: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    matches = overlap_result["matches"]
    y_true: list[bool] = []
    y_pred: list[bool] = []
    exact_source_hits = 0
    planted_total = 0
    truncated_total = 0
    truncated_hits = 0
    new_total = 0
    new_fp = 0
    new_template_blocked = 0

    for row in truth_records:
        b_id = row["b_id"]
        true_a = row["a_id"]
        tx = row["transformation"]
        is_planted = true_a is not None
        verdict = matches.get(b_id)
        pred_matched = verdict is not None and verdict.relation in {
            "exact_duplicate",
            "near_duplicate",
            "partial_overlap",
        }
        y_true.append(is_planted)
        y_pred.append(pred_matched)

        if is_planted:
            planted_total += 1
            if pred_matched and verdict is not None and verdict.doc_a == true_a:
                exact_source_hits += 1
            if tx == "truncated":
                truncated_total += 1
                if pred_matched:
                    truncated_hits += 1
        else:
            new_total += 1
            if pred_matched:
                new_fp += 1
            elif verdict is not None and verdict.relation == "template_sibling":
                new_template_blocked += 1

    binary = compute_binary_metrics(y_true, y_pred)
    return {
        **binary,
        "planted_total": planted_total,
        "exact_source_hits": exact_source_hits,
        "exact_source_recall": (
            round(exact_source_hits / planted_total, 4) if planted_total else 0.0
        ),
        "truncated_total": truncated_total,
        "truncated_hits": truncated_hits,
        "truncated_recall": (
            round(truncated_hits / truncated_total, 4) if truncated_total else 0.0
        ),
        "new_total": new_total,
        "new_fp": new_fp,
        "new_fp_rate": round(new_fp / new_total, 4) if new_total else 0.0,
        "new_template_blocked": new_template_blocked,
    }

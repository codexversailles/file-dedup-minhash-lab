from __future__ import annotations

import json
from pathlib import Path

import pytest

from dedup_lab.normalize import (
    extract_fact_anchors,
    normalize_text,
    normalized_sha256,
    raw_sha256,
)
from dedup_lab.shingle import (
    char_shingles,
    exact_containment,
    exact_jaccard,
    length_ratio,
    max_containment,
    word_shingles,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1] / "contracts" / "test_pairs_fixture.json"
)


def _load_fixture_pairs() -> list[dict]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["pairs"]


def test_normalization_and_shingle_scores_match_benchmark_ground_truth() -> None:
    pairs = _load_fixture_pairs()
    assert len(pairs) >= 11
    for row in pairs:
        norm_a = normalize_text(row["text_a"])
        norm_b = normalize_text(row["text_b"])
        assert (norm_a == norm_b) is bool(row["normalized_equal"])

        c_a = char_shingles(norm_a, k=5)
        c_b = char_shingles(norm_b, k=5)
        w_a = word_shingles(norm_a, k=3)
        w_b = word_shingles(norm_b, k=3)

        assert exact_jaccard(c_a, c_b) == pytest.approx(
            row["jaccard_char5"], abs=1e-4
        )
        assert exact_jaccard(w_a, w_b) == pytest.approx(
            row["jaccard_word3"], abs=1e-4
        )
        assert exact_containment(c_a, c_b) == pytest.approx(
            row["containment_a_in_b"], abs=1e-4
        )
        assert exact_containment(c_b, c_a) == pytest.approx(
            row["containment_b_in_a"], abs=1e-4
        )


def test_unicode_and_format_variants_collapse_to_same_canonical_hash() -> None:
    raw_a = "Invoice #4821 — Total: $1,250.00 for Northwind Logistics."
    raw_b = "invoice 4821   total 125000 for northwind logistics"
    assert raw_sha256(raw_a) != raw_sha256(raw_b)
    assert normalized_sha256(normalize_text(raw_a)) == normalized_sha256(
        normalize_text(raw_b)
    )


def test_fact_anchors_distinguish_template_siblings() -> None:
    inv_a = (
        "At 10:27 on 28 October, the crew was called to the traffic signal "
        "on Mill Lane in Plovdiv. Logged by Dmitri Brennan."
    )
    inv_b = (
        "At 03:32 on 21 July, the crew was called to the storm drain gate "
        "on Harbour Road in Leeds. Logged by Mateo Osei."
    )
    anchors_a = extract_fact_anchors(inv_a)
    anchors_b = extract_fact_anchors(inv_b)
    assert len(anchors_a) >= 4
    assert len(anchors_b) >= 4
    assert max_containment(anchors_a, anchors_b) == 0.0


def test_shingle_edge_cases() -> None:
    assert char_shingles("", k=5) == frozenset()
    assert word_shingles("", k=3) == frozenset()
    assert char_shingles("abc", k=5) == frozenset({"abc"})
    assert word_shingles("one two", k=3) == frozenset({"one two"})
    assert length_ratio(frozenset({"a"}), frozenset({"a", "b"})) == 0.5

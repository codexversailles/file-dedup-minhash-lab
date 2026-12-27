from __future__ import annotations

import pytest

from dedup_lab.minhash import (
    DatasketchContainmentIndex,
    DatasketchLSHIndex,
    PureMinHashLSH,
    build_datasketch_minhash,
    build_pure_minhash,
    optimal_lsh_params,
)
from dedup_lab.normalize import normalize_text
from dedup_lab.shingle import char_shingles, exact_containment, exact_jaccard


def test_pure_and_datasketch_minhash_estimate_jaccard_accurately() -> None:
    text_a = (
        "Hello support team, our office router overheats while charging and we "
        "cannot work around it. Serial number C13370X bought in March 2022."
    )
    text_b = (
        "Hello support team, our office router overheats while charging and we "
        "can't work around it. Serial number C13370X bought in March 2022."
    )
    s_a = char_shingles(normalize_text(text_a), k=5)
    s_b = char_shingles(normalize_text(text_b), k=5)
    exact = exact_jaccard(s_a, s_b)

    pure_a = build_pure_minhash(s_a, num_perm=256, seed=42)
    pure_b = build_pure_minhash(s_b, num_perm=256, seed=42)
    ds_a = build_datasketch_minhash(s_a, num_perm=256, seed=42)
    ds_b = build_datasketch_minhash(s_b, num_perm=256, seed=42)

    assert pure_a.jaccard(pure_b) == pytest.approx(exact, abs=0.08)
    assert float(ds_a.jaccard(ds_b)) == pytest.approx(exact, abs=0.08)


def test_pure_lsh_and_datasketch_lsh_retrieve_near_duplicate() -> None:
    docs = {
        "d1": "At 06:23 on 5 December, the crew inspected the fire hydrant on Quarry Way in Tampere.",
        "d2": "At 06:23 on 5 December, the crew inspected the fire hydrant at Quarry Way in Tampere.",
        "d3": "Organic roasted coffee beans packaged in recyclable craft pouches with valve seal.",
    }
    shingles = {k: char_shingles(normalize_text(v), k=5) for k, v in docs.items()}

    pure_lsh = PureMinHashLSH(threshold=0.65, num_perm=128)
    ds_lsh = DatasketchLSHIndex(threshold=0.65, num_perm=128)

    pure_sigs = {k: build_pure_minhash(s, num_perm=128, seed=42) for k, s in shingles.items()}
    ds_sigs = {k: build_datasketch_minhash(s, num_perm=128, seed=42) for k, s in shingles.items()}

    for k in docs:
        pure_lsh.insert(k, pure_sigs[k])
        ds_lsh.insert(k, ds_sigs[k])

    assert "d2" in pure_lsh.query(pure_sigs["d1"])
    assert "d3" not in pure_lsh.query(pure_sigs["d1"])
    assert "d2" in ds_lsh.query(ds_sigs["d1"])
    assert "d3" not in ds_lsh.query(ds_sigs["d1"])


def test_lsh_ensemble_retrieves_truncated_partial_overlap() -> None:
    full_doc = (
        "At 06:23 on 5 December, the crew was called to the fire hydrant on Quarry Way in Tampere. "
        "On arrival the drive belt was found burnt out. The unit was isolated for 246 minutes "
        "while the part was replaced. Follow-up work is scheduled within 19 days. Logged by Tobias Iyer."
    )
    truncated_doc = (
        "At 06:23 on 5 December, the crew was called to the fire hydrant on Quarry Way in Tampere. "
        "On arrival the drive belt was found burnt out."
    )
    unrelated_doc = (
        "Our travel kettle uses borosilicate glass and includes an automatic boil-dry cutoff."
    )

    s_full = char_shingles(normalize_text(full_doc), k=5)
    s_trunc = char_shingles(normalize_text(truncated_doc), k=5)
    s_unrel = char_shingles(normalize_text(unrelated_doc), k=5)

    assert exact_jaccard(s_full, s_trunc) < 0.60
    assert exact_containment(s_trunc, s_full) > 0.95

    mh_full = build_datasketch_minhash(s_full, num_perm=128, seed=42)
    mh_trunc = build_datasketch_minhash(s_trunc, num_perm=128, seed=42)
    mh_unrel = build_datasketch_minhash(s_unrel, num_perm=128, seed=42)

    ensemble = DatasketchContainmentIndex(threshold=0.8, num_perm=128, num_part=4)
    ensemble.index(
        [
            ("full", mh_full, len(s_full)),
            ("unrel", mh_unrel, len(s_unrel)),
        ]
    )
    hits = ensemble.query(mh_trunc, len(s_trunc))
    assert "full" in hits
    assert "unrel" not in hits


def test_optimal_lsh_params_respects_budget() -> None:
    b, r = optimal_lsh_params(threshold=0.75, num_perm=128)
    assert b >= 1 and r >= 1
    assert b * r <= 128

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
import hashlib
import random
import struct

from datasketch import MinHash, MinHashLSH, MinHashLSHEnsemble

_MERSENNE_PRIME = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


def stable_hash32(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return struct.unpack("<I", digest)[0]


def _generate_permutations(
    num_perm: int, seed: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    rng = random.Random(seed)
    a_coeffs = tuple(rng.randint(1, _MERSENNE_PRIME - 1) for _ in range(num_perm))
    b_coeffs = tuple(rng.randint(0, _MERSENNE_PRIME - 1) for _ in range(num_perm))
    return a_coeffs, b_coeffs


def optimal_lsh_params(
    threshold: float,
    num_perm: int,
    fp_weight: float = 0.5,
    fn_weight: float = 0.5,
) -> tuple[int, int]:
    best_error = float("inf")
    best_pair = (1, num_perm)
    steps = 100
    for b in range(1, num_perm + 1):
        max_r = num_perm // b
        for r in range(1, max_r + 1):
            fp_step = threshold / steps
            fp = sum(
                1.0 - (1.0 - ((i + 0.5) * fp_step) ** r) ** b
                for i in range(steps)
            ) * fp_step
            fn_step = (1.0 - threshold) / steps
            fn = sum(
                (1.0 - (threshold + (i + 0.5) * fn_step) ** r) ** b
                for i in range(steps)
            ) * fn_step
            error = fp_weight * fp + fn_weight * fn
            if error < best_error:
                best_error = error
                best_pair = (b, r)
    return best_pair


class PureMinHash:
    def __init__(self, num_perm: int = 128, seed: int = 42) -> None:
        self.num_perm = num_perm
        self.seed = seed
        self._a, self._b = _generate_permutations(num_perm, seed)
        self.hashvalues: list[int] = [_MAX_HASH] * num_perm

    def update(self, token: str) -> None:
        hv = stable_hash32(token)
        a_coeffs = self._a
        b_coeffs = self._b
        current = self.hashvalues
        for i in range(self.num_perm):
            permuted = ((a_coeffs[i] * hv + b_coeffs[i]) % _MERSENNE_PRIME) & _MAX_HASH
            if permuted < current[i]:
                current[i] = permuted

    def update_batch(self, tokens: Iterable[str]) -> None:
        a_coeffs = self._a
        b_coeffs = self._b
        current = self.hashvalues
        n = self.num_perm
        for token in tokens:
            hv = stable_hash32(token)
            for i in range(n):
                permuted = ((a_coeffs[i] * hv + b_coeffs[i]) % _MERSENNE_PRIME) & _MAX_HASH
                if permuted < current[i]:
                    current[i] = permuted

    def jaccard(self, other: PureMinHash) -> float:
        if self.num_perm != other.num_perm:
            raise ValueError("MinHash signatures must have equal num_perm")
        matches = sum(
            1 for x, y in zip(self.hashvalues, other.hashvalues) if x == y
        )
        return matches / self.num_perm

    def containment(
        self, other: PureMinHash, self_size: int, other_size: int
    ) -> float:
        if self_size == 0:
            return 0.0
        j = self.jaccard(other)
        if j <= 0.0:
            return 0.0
        estimated_intersection = (j / (1.0 + j)) * (self_size + other_size)
        return min(1.0, estimated_intersection / self_size)


def build_pure_minhash(
    shingles: Iterable[str], num_perm: int = 128, seed: int = 42
) -> PureMinHash:
    mh = PureMinHash(num_perm=num_perm, seed=seed)
    mh.update_batch(shingles)
    return mh


class PureMinHashLSH:
    def __init__(
        self, threshold: float = 0.65, num_perm: int = 128
    ) -> None:
        self.threshold = threshold
        self.num_perm = num_perm
        self.bands, self.rows = optimal_lsh_params(threshold, num_perm)
        self._buckets: list[dict[tuple[int, ...], list[str]]] = [
            defaultdict(list) for _ in range(self.bands)
        ]

    def _band_keys(self, mh: PureMinHash) -> list[tuple[int, ...]]:
        hv = mh.hashvalues
        r = self.rows
        return [tuple(hv[b * r : (b + 1) * r]) for b in range(self.bands)]

    def insert(self, key: str, mh: PureMinHash) -> None:
        for band_idx, band_key in enumerate(self._band_keys(mh)):
            self._buckets[band_idx][band_key].append(key)

    def query(self, mh: PureMinHash) -> list[str]:
        candidates: set[str] = set()
        for band_idx, band_key in enumerate(self._band_keys(mh)):
            bucket = self._buckets[band_idx].get(band_key)
            if bucket:
                candidates.update(bucket)
        return sorted(candidates)


def build_datasketch_minhash(
    shingles: Iterable[str], num_perm: int = 128, seed: int = 42
) -> MinHash:
    mh = MinHash(num_perm=num_perm, seed=seed)
    encoded = [s.encode("utf-8") for s in shingles]
    if encoded:
        mh.update_batch(encoded)
    return mh


class DatasketchLSHIndex:
    def __init__(self, threshold: float = 0.65, num_perm: int = 128) -> None:
        self.threshold = threshold
        self.num_perm = num_perm
        self._lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)

    def insert(self, key: str, mh: MinHash) -> None:
        self._lsh.insert(key, mh)

    def query(self, mh: MinHash) -> list[str]:
        return sorted(str(k) for k in self._lsh.query(mh))


class DatasketchContainmentIndex:
    def __init__(
        self,
        threshold: float = 0.8,
        num_perm: int = 128,
        num_part: int = 8,
    ) -> None:
        self.threshold = threshold
        self.num_perm = num_perm
        self.num_part = num_part
        self._ensemble = MinHashLSHEnsemble(
            threshold=threshold, num_perm=num_perm, num_part=num_part
        )
        self._indexed = False

    def index(self, entries: Sequence[tuple[str, MinHash, int]]) -> None:
        valid = [(key, mh, max(size, 1)) for key, mh, size in entries]
        if not valid:
            return
        self._ensemble.index(valid)
        self._indexed = True

    def query(self, mh: MinHash, size: int) -> list[str]:
        if not self._indexed or size <= 0:
            return []
        return sorted(str(k) for k in self._ensemble.query(mh, size))

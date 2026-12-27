from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from datasketch import MinHash

from dedup_lab.minhash import (
    DatasketchContainmentIndex,
    DatasketchLSHIndex,
    PureMinHash,
    PureMinHashLSH,
    build_datasketch_minhash,
    build_pure_minhash,
)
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

DEFAULT_RULES_PATH = (
    Path(__file__).resolve().parents[2] / "contracts" / "dedup_rules.json"
)


@dataclass(frozen=True)
class DedupRules:
    char_k: int = 5
    word_k: int = 3
    num_perm: int = 128
    seed: int = 42
    lsh_threshold: float = 0.65
    lsh_ensemble_threshold: float = 0.8
    lsh_ensemble_num_part: int = 8
    near_jaccard_char5: float = 0.78
    partial_containment_char5: float = 0.88
    partial_max_length_ratio: float = 0.85
    partial_min_jaccard_char5: float = 0.35
    template_guard_min_char5: float = 0.35
    template_guard_max_char5: float = 0.88
    template_min_anchor_count: int = 2
    template_min_anchor_containment: float = 0.25
    template_max_word3_jaccard: float = 0.62
    merge_relations: tuple[str, ...] = ("exact_duplicate", "near_duplicate")

    @classmethod
    def from_json(cls, path: Path | str = DEFAULT_RULES_PATH) -> DedupRules:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        shingling = data["shingling"]
        minhash = data["minhash"]
        thresholds = data["thresholds"]
        clustering = data["clustering"]
        return cls(
            char_k=int(shingling["char_k"]),
            word_k=int(shingling["word_k"]),
            num_perm=int(minhash["num_perm"]),
            seed=int(minhash["seed"]),
            lsh_threshold=float(minhash["lsh_threshold"]),
            lsh_ensemble_threshold=float(minhash["lsh_ensemble_threshold"]),
            lsh_ensemble_num_part=int(minhash["lsh_ensemble_num_part"]),
            near_jaccard_char5=float(thresholds["near_jaccard_char5"]),
            partial_containment_char5=float(thresholds["partial_containment_char5"]),
            partial_max_length_ratio=float(thresholds["partial_max_length_ratio"]),
            partial_min_jaccard_char5=float(thresholds["partial_min_jaccard_char5"]),
            template_guard_min_char5=float(thresholds["template_guard_min_char5"]),
            template_guard_max_char5=float(thresholds["template_guard_max_char5"]),
            template_min_anchor_count=int(thresholds["template_min_anchor_count"]),
            template_min_anchor_containment=float(
                thresholds["template_min_anchor_containment"]
            ),
            template_max_word3_jaccard=float(thresholds["template_max_word3_jaccard"]),
            merge_relations=tuple(clustering["merge_relations"]),
        )


@dataclass(frozen=True)
class DocumentSignature:
    doc_id: str
    raw_text: str
    normalized_text: str
    raw_hash: str
    normalized_hash: str
    char_set: frozenset[str]
    word_set: frozenset[str]
    anchors: frozenset[str]
    pure_minhash: PureMinHash | None = None
    datasketch_minhash: MinHash | None = None


@dataclass(frozen=True)
class PairVerdict:
    doc_a: str
    doc_b: str
    relation: str
    is_duplicate: bool
    reason: str
    jaccard_char5: float
    jaccard_word3: float
    containment_a_in_b: float
    containment_b_in_a: float
    anchor_containment: float | None
    len_ratio: float
    pure_minhash_jaccard: float | None = None
    datasketch_minhash_jaccard: float | None = None


@dataclass(frozen=True)
class ClusterSummary:
    clusters: list[list[str]]
    verdicts: list[PairVerdict]
    exact_pairs: int
    near_pairs: int
    partial_pairs: int
    template_siblings_blocked: int
    candidate_pairs_evaluated: int


class UnionFind:
    def __init__(self, items: Sequence[str]) -> None:
        self._parent: dict[str, str] = {item: item for item in items}
        self._rank: dict[str, int] = {item: 0 for item in items}

    def find(self, item: str) -> str:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        curr = item
        while self._parent[curr] != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, a: str, b: str) -> bool:
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a == root_b:
            return False
        rank_a = self._rank[root_a]
        rank_b = self._rank[root_b]
        if rank_a < rank_b:
            self._parent[root_a] = root_b
        elif rank_a > rank_b:
            self._parent[root_b] = root_a
        else:
            if root_a <= root_b:
                self._parent[root_b] = root_a
                self._rank[root_a] += 1
            else:
                self._parent[root_a] = root_b
                self._rank[root_b] += 1
        return True

    def components(self) -> list[list[str]]:
        groups: dict[str, list[str]] = defaultdict(list)
        for item in self._parent:
            groups[self.find(item)].append(item)
        return sorted(
            (sorted(members) for members in groups.values()),
            key=lambda members: (members[0], len(members)),
        )


def build_document_signature(
    doc_id: str,
    text: str,
    rules: DedupRules,
    include_pure_minhash: bool = True,
    include_datasketch_minhash: bool = True,
) -> DocumentSignature:
    normalized = normalize_text(text)
    c_shingles = char_shingles(normalized, k=rules.char_k)
    w_shingles = word_shingles(normalized, k=rules.word_k)
    anchors = extract_fact_anchors(text)
    pure_mh = (
        build_pure_minhash(c_shingles, num_perm=rules.num_perm, seed=rules.seed)
        if include_pure_minhash
        else None
    )
    ds_mh = (
        build_datasketch_minhash(
            c_shingles, num_perm=rules.num_perm, seed=rules.seed
        )
        if include_datasketch_minhash
        else None
    )
    return DocumentSignature(
        doc_id=doc_id,
        raw_text=text,
        normalized_text=normalized,
        raw_hash=raw_sha256(text),
        normalized_hash=normalized_sha256(normalized),
        char_set=c_shingles,
        word_set=w_shingles,
        anchors=anchors,
        pure_minhash=pure_mh,
        datasketch_minhash=ds_mh,
    )


def classify_pair(
    sig_a: DocumentSignature,
    sig_b: DocumentSignature,
    rules: DedupRules,
    use_template_guard: bool = True,
) -> PairVerdict:
    pure_est = (
        sig_a.pure_minhash.jaccard(sig_b.pure_minhash)
        if sig_a.pure_minhash is not None and sig_b.pure_minhash is not None
        else None
    )
    ds_est = (
        float(sig_a.datasketch_minhash.jaccard(sig_b.datasketch_minhash))
        if sig_a.datasketch_minhash is not None
        and sig_b.datasketch_minhash is not None
        else None
    )

    if sig_a.raw_hash == sig_b.raw_hash:
        return PairVerdict(
            doc_a=sig_a.doc_id,
            doc_b=sig_b.doc_id,
            relation="exact_duplicate",
            is_duplicate=True,
            reason="raw_sha256_match",
            jaccard_char5=1.0,
            jaccard_word3=1.0,
            containment_a_in_b=1.0,
            containment_b_in_a=1.0,
            anchor_containment=1.0 if sig_a.anchors else None,
            len_ratio=1.0,
            pure_minhash_jaccard=pure_est,
            datasketch_minhash_jaccard=ds_est,
        )

    if sig_a.normalized_hash == sig_b.normalized_hash:
        return PairVerdict(
            doc_a=sig_a.doc_id,
            doc_b=sig_b.doc_id,
            relation="exact_duplicate",
            is_duplicate=True,
            reason="normalized_sha256_match",
            jaccard_char5=1.0,
            jaccard_word3=1.0,
            containment_a_in_b=1.0,
            containment_b_in_a=1.0,
            anchor_containment=(
                max_containment(sig_a.anchors, sig_b.anchors)
                if sig_a.anchors and sig_b.anchors
                else None
            ),
            len_ratio=1.0,
            pure_minhash_jaccard=pure_est,
            datasketch_minhash_jaccard=ds_est,
        )

    j_char5 = exact_jaccard(sig_a.char_set, sig_b.char_set)
    j_word3 = exact_jaccard(sig_a.word_set, sig_b.word_set)
    c_ab = exact_containment(sig_a.char_set, sig_b.char_set)
    c_ba = exact_containment(sig_b.char_set, sig_a.char_set)
    c_max = max(c_ab, c_ba)
    l_ratio = length_ratio(sig_a.char_set, sig_b.char_set)

    enough_anchors = (
        len(sig_a.anchors) >= rules.template_min_anchor_count
        and len(sig_b.anchors) >= rules.template_min_anchor_count
    )
    anchor_cont = (
        max_containment(sig_a.anchors, sig_b.anchors) if enough_anchors else None
    )

    if (
        use_template_guard
        and rules.template_guard_min_char5 <= j_char5 < rules.template_guard_max_char5
        and anchor_cont is not None
        and anchor_cont < rules.template_min_anchor_containment
        and j_word3 <= rules.template_max_word3_jaccard
    ):
        return PairVerdict(
            doc_a=sig_a.doc_id,
            doc_b=sig_b.doc_id,
            relation="template_sibling",
            is_duplicate=False,
            reason="template_anchor_divergence",
            jaccard_char5=j_char5,
            jaccard_word3=j_word3,
            containment_a_in_b=c_ab,
            containment_b_in_a=c_ba,
            anchor_containment=anchor_cont,
            len_ratio=l_ratio,
            pure_minhash_jaccard=pure_est,
            datasketch_minhash_jaccard=ds_est,
        )

    if j_char5 >= rules.near_jaccard_char5:
        return PairVerdict(
            doc_a=sig_a.doc_id,
            doc_b=sig_b.doc_id,
            relation="near_duplicate",
            is_duplicate=True,
            reason="jaccard_char5_threshold",
            jaccard_char5=j_char5,
            jaccard_word3=j_word3,
            containment_a_in_b=c_ab,
            containment_b_in_a=c_ba,
            anchor_containment=anchor_cont,
            len_ratio=l_ratio,
            pure_minhash_jaccard=pure_est,
            datasketch_minhash_jaccard=ds_est,
        )

    if (
        c_max >= rules.partial_containment_char5
        and l_ratio <= rules.partial_max_length_ratio
        and j_char5 >= rules.partial_min_jaccard_char5
    ):
        return PairVerdict(
            doc_a=sig_a.doc_id,
            doc_b=sig_b.doc_id,
            relation="partial_overlap",
            is_duplicate="partial_overlap" in rules.merge_relations,
            reason="asymmetric_containment_threshold",
            jaccard_char5=j_char5,
            jaccard_word3=j_word3,
            containment_a_in_b=c_ab,
            containment_b_in_a=c_ba,
            anchor_containment=anchor_cont,
            len_ratio=l_ratio,
            pure_minhash_jaccard=pure_est,
            datasketch_minhash_jaccard=ds_est,
        )

    return PairVerdict(
        doc_a=sig_a.doc_id,
        doc_b=sig_b.doc_id,
        relation="unrelated",
        is_duplicate=False,
        reason="below_thresholds",
        jaccard_char5=j_char5,
        jaccard_word3=j_word3,
        containment_a_in_b=c_ab,
        containment_b_in_a=c_ba,
        anchor_containment=anchor_cont,
        len_ratio=l_ratio,
        pure_minhash_jaccard=pure_est,
        datasketch_minhash_jaccard=ds_est,
    )


class DeduplicationPipeline:
    def __init__(
        self,
        rules: DedupRules | None = None,
        backend: str = "datasketch",
        use_template_guard: bool = True,
        include_partial_in_clusters: bool = False,
    ) -> None:
        self.rules = rules or DedupRules.from_json()
        self.backend = backend
        self.use_template_guard = use_template_guard
        self.include_partial_in_clusters = include_partial_in_clusters

    def _effective_merge_relations(self) -> set[str]:
        rels = set(self.rules.merge_relations)
        if self.include_partial_in_clusters:
            rels.add("partial_overlap")
        return rels

    def cluster_documents(
        self, documents: Sequence[tuple[str, str]]
    ) -> ClusterSummary:
        use_pure = self.backend == "pure"
        signatures: dict[str, DocumentSignature] = {
            doc_id: build_document_signature(
                doc_id=doc_id,
                text=text,
                rules=self.rules,
                include_pure_minhash=use_pure,
                include_datasketch_minhash=True,
            )
            for doc_id, text in documents
        }
        doc_ids = list(signatures.keys())
        uf = UnionFind(doc_ids)

        exact_buckets: dict[str, list[str]] = defaultdict(list)
        for doc_id, sig in signatures.items():
            exact_buckets[sig.normalized_hash].append(doc_id)

        candidate_pairs: set[tuple[str, str]] = set()
        representatives: list[DocumentSignature] = []
        for members in exact_buckets.values():
            canonical = members[0]
            representatives.append(signatures[canonical])
            for dup_id in members[1:]:
                pair = (canonical, dup_id) if canonical < dup_id else (dup_id, canonical)
                candidate_pairs.add(pair)

        if use_pure:
            lsh = PureMinHashLSH(
                threshold=self.rules.lsh_threshold,
                num_perm=self.rules.num_perm,
            )
            for sig in representatives:
                assert sig.pure_minhash is not None
                lsh.insert(sig.doc_id, sig.pure_minhash)
            for sig in representatives:
                assert sig.pure_minhash is not None
                for hit in lsh.query(sig.pure_minhash):
                    if hit != sig.doc_id:
                        pair = (
                            (sig.doc_id, hit)
                            if sig.doc_id < hit
                            else (hit, sig.doc_id)
                        )
                        candidate_pairs.add(pair)
        else:
            lsh_ds = DatasketchLSHIndex(
                threshold=self.rules.lsh_threshold,
                num_perm=self.rules.num_perm,
            )
            for sig in representatives:
                assert sig.datasketch_minhash is not None
                lsh_ds.insert(sig.doc_id, sig.datasketch_minhash)
            for sig in representatives:
                assert sig.datasketch_minhash is not None
                for hit in lsh_ds.query(sig.datasketch_minhash):
                    if hit != sig.doc_id:
                        pair = (
                            (sig.doc_id, hit)
                            if sig.doc_id < hit
                            else (hit, sig.doc_id)
                        )
                        candidate_pairs.add(pair)

        containment_index = DatasketchContainmentIndex(
            threshold=self.rules.lsh_ensemble_threshold,
            num_perm=self.rules.num_perm,
            num_part=self.rules.lsh_ensemble_num_part,
        )
        containment_index.index(
            [
                (sig.doc_id, sig.datasketch_minhash, len(sig.char_set))
                for sig in representatives
                if sig.datasketch_minhash is not None
            ]
        )
        for sig in representatives:
            if sig.datasketch_minhash is None:
                continue
            for hit in containment_index.query(
                sig.datasketch_minhash, len(sig.char_set)
            ):
                if hit != sig.doc_id:
                    pair = (
                        (sig.doc_id, hit)
                        if sig.doc_id < hit
                        else (hit, sig.doc_id)
                    )
                    candidate_pairs.add(pair)

        merge_rels = self._effective_merge_relations()
        verdicts: list[PairVerdict] = []
        exact_pairs = 0
        near_pairs = 0
        partial_pairs = 0
        template_blocked = 0

        for doc_a, doc_b in sorted(candidate_pairs):
            verdict = classify_pair(
                signatures[doc_a],
                signatures[doc_b],
                self.rules,
                use_template_guard=self.use_template_guard,
            )
            if verdict.relation == "exact_duplicate":
                exact_pairs += 1
            elif verdict.relation == "near_duplicate":
                near_pairs += 1
            elif verdict.relation == "partial_overlap":
                partial_pairs += 1
            elif verdict.relation == "template_sibling":
                template_blocked += 1

            if verdict.relation != "unrelated":
                verdicts.append(verdict)
            if verdict.relation in merge_rels:
                uf.union(doc_a, doc_b)

        return ClusterSummary(
            clusters=uf.components(),
            verdicts=verdicts,
            exact_pairs=exact_pairs,
            near_pairs=near_pairs,
            partial_pairs=partial_pairs,
            template_siblings_blocked=template_blocked,
            candidate_pairs_evaluated=len(candidate_pairs),
        )

    def measure_overlap(
        self,
        collection_a: Sequence[tuple[str, str]],
        collection_b: Sequence[tuple[str, str]],
    ) -> dict[str, Any]:
        sigs_a = {
            doc_id: build_document_signature(
                doc_id=doc_id,
                text=text,
                rules=self.rules,
                include_pure_minhash=False,
                include_datasketch_minhash=True,
            )
            for doc_id, text in collection_a
        }
        sigs_b = {
            doc_id: build_document_signature(
                doc_id=doc_id,
                text=text,
                rules=self.rules,
                include_pure_minhash=False,
                include_datasketch_minhash=True,
            )
            for doc_id, text in collection_b
        }

        exact_a: dict[str, str] = {}
        for doc_id, sig in sigs_a.items():
            exact_a.setdefault(sig.normalized_hash, doc_id)

        lsh_a = DatasketchLSHIndex(
            threshold=self.rules.lsh_threshold,
            num_perm=self.rules.num_perm,
        )
        for doc_id, sig in sigs_a.items():
            assert sig.datasketch_minhash is not None
            lsh_a.insert(doc_id, sig.datasketch_minhash)

        ensemble_a = DatasketchContainmentIndex(
            threshold=self.rules.lsh_ensemble_threshold,
            num_perm=self.rules.num_perm,
            num_part=self.rules.lsh_ensemble_num_part,
        )
        ensemble_a.index(
            [
                (doc_id, sig.datasketch_minhash, len(sig.char_set))
                for doc_id, sig in sigs_a.items()
                if sig.datasketch_minhash is not None
            ]
        )

        priority = {
            "exact_duplicate": 4,
            "near_duplicate": 3,
            "partial_overlap": 2,
            "template_sibling": 1,
            "unrelated": 0,
        }
        matches: dict[str, PairVerdict | None] = {}
        counts: dict[str, int] = defaultdict(int)

        for b_id, sig_b in sigs_b.items():
            exact_hit = exact_a.get(sig_b.normalized_hash)
            if exact_hit is not None:
                verdict = classify_pair(
                    sigs_a[exact_hit],
                    sig_b,
                    self.rules,
                    use_template_guard=self.use_template_guard,
                )
                matches[b_id] = verdict
                counts[verdict.relation] += 1
                continue

            assert sig_b.datasketch_minhash is not None
            cands = set(lsh_a.query(sig_b.datasketch_minhash))
            cands.update(
                ensemble_a.query(sig_b.datasketch_minhash, len(sig_b.char_set))
            )

            best: PairVerdict | None = None
            for a_id in sorted(cands):
                verdict = classify_pair(
                    sigs_a[a_id],
                    sig_b,
                    self.rules,
                    use_template_guard=self.use_template_guard,
                )
                if best is None or (
                    priority[verdict.relation],
                    verdict.jaccard_char5,
                    max(verdict.containment_a_in_b, verdict.containment_b_in_a),
                ) > (
                    priority[best.relation],
                    best.jaccard_char5,
                    max(best.containment_a_in_b, best.containment_b_in_a),
                ):
                    best = verdict

            if best is None or best.relation == "unrelated":
                matches[b_id] = None
                counts["new"] += 1
            else:
                matches[b_id] = best
                counts[best.relation] += 1

        total_b = len(sigs_b)
        matched_total = (
            counts["exact_duplicate"]
            + counts["near_duplicate"]
            + counts["partial_overlap"]
        )
        return {
            "collection_a_count": len(sigs_a),
            "collection_b_count": total_b,
            "matched_total": matched_total,
            "matched_share": matched_total / total_b if total_b else 0.0,
            "counts": dict(counts),
            "matches": matches,
        }

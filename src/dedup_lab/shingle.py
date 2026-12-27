from __future__ import annotations

from collections.abc import Set as AbstractSet


def char_shingles(normalized_text: str, k: int = 5) -> frozenset[str]:
    if not normalized_text:
        return frozenset()
    if len(normalized_text) <= k:
        return frozenset((normalized_text,))
    return frozenset(
        normalized_text[i : i + k] for i in range(len(normalized_text) - k + 1)
    )


def word_shingles(normalized_text: str, k: int = 3) -> frozenset[str]:
    if not normalized_text:
        return frozenset()
    words = normalized_text.split(" ")
    if len(words) <= k:
        return frozenset((normalized_text,))
    return frozenset(
        " ".join(words[i : i + k]) for i in range(len(words) - k + 1)
    )


def exact_jaccard(set_a: AbstractSet[str], set_b: AbstractSet[str]) -> float:
    if not set_a and not set_b:
        return 1.0
    union_len = len(set_a | set_b)
    if union_len == 0:
        return 1.0
    return len(set_a & set_b) / union_len


def exact_containment(
    query: AbstractSet[str], target: AbstractSet[str]
) -> float:
    if not query:
        return 0.0
    return len(query & target) / len(query)


def max_containment(set_a: AbstractSet[str], set_b: AbstractSet[str]) -> float:
    return max(exact_containment(set_a, set_b), exact_containment(set_b, set_a))


def length_ratio(set_a: AbstractSet[str], set_b: AbstractSet[str]) -> float:
    max_len = max(len(set_a), len(set_b))
    if max_len == 0:
        return 1.0
    return min(len(set_a), len(set_b)) / max_len


def word_length_ratio(words_a: tuple[str, ...], words_b: tuple[str, ...]) -> float:
    max_len = max(len(words_a), len(words_b))
    if max_len == 0:
        return 1.0
    return min(len(words_a), len(words_b)) / max_len


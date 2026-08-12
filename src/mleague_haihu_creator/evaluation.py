from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence


def multiset_overlap(left: Iterable[int], right: Iterable[int]) -> int:
    return sum((Counter(left) & Counter(right)).values())


def maximum_candidate_matching(
    candidates: Sequence[Sequence[int]], expected: Sequence[int]
) -> int:
    """Match unordered predictions to physical expected tile instances."""
    edges = [
        [index for index, code in enumerate(expected) if code in choices]
        for choices in candidates
    ]
    matched_prediction: list[int | None] = [None] * len(expected)

    def augment(prediction: int, visited: set[int]) -> bool:
        for expected_index in edges[prediction]:
            if expected_index in visited:
                continue
            visited.add(expected_index)
            previous = matched_prediction[expected_index]
            if previous is None or augment(previous, visited):
                matched_prediction[expected_index] = prediction
                return True
        return False

    return sum(augment(index, set()) for index in range(len(candidates)))

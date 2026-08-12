from mleague_haihu_creator.evaluation import (
    maximum_candidate_matching,
    multiset_overlap,
)


def test_multiset_overlap_does_not_reuse_duplicate_tiles() -> None:
    assert multiset_overlap([11, 11, 11], [11, 12, 13]) == 1


def test_maximum_candidate_matching_is_order_independent() -> None:
    candidates = [[12, 11], [11, 13], [13, 12]]

    assert maximum_candidate_matching(candidates, [11, 12, 13]) == 3


def test_maximum_candidate_matching_does_not_reuse_expected_instance() -> None:
    assert maximum_candidate_matching([[11], [11]], [11, 12]) == 1

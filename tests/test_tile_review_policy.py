from mleague_haihu_creator.tile_review_policy import (
    RECOVERY_TIER,
    STANDARD_TIER,
    ReviewedPrediction,
    candidate_quality_tier,
    derive_review_policy,
    high_confidence_eligible,
)


def _row(probability: float, accepted: bool) -> ReviewedPrediction:
    return ReviewedPrediction(
        predicted_tile="4s",
        probability=probability,
        margin=probability - 0.05,
        quality_tier=RECOVERY_TIER,
        accepted_as_predicted=accepted,
    )


def test_candidate_quality_tier_uses_explicit_recovery_marker() -> None:
    assert (
        candidate_quality_tier(
            {
                "singleTileValidation": {
                    "recoveryMode": "face_filter_recovery",
                }
            }
        )
        == RECOVERY_TIER
    )
    assert candidate_quality_tier({}) == STANDARD_TIER


def test_policy_disables_group_without_enough_precise_samples() -> None:
    policy = derive_review_policy(
        [_row(0.99, True), _row(0.98, False), _row(0.97, True)],
        minimum_selected=2,
    )
    assert policy["rules"][RECOVERY_TIER]["4s"]["enabled"] is False


def test_policy_raises_threshold_above_reviewed_errors() -> None:
    policy = derive_review_policy(
        [
            _row(0.99, True),
            _row(0.98, True),
            _row(0.90, False),
            _row(0.80, True),
        ],
        minimum_selected=2,
    )
    rule = policy["rules"][RECOVERY_TIER]["4s"]
    assert rule["enabled"] is True
    assert rule["minimumProbability"] == 0.95
    assert rule["reviewedSelected"] == 2


def test_disabled_policy_group_is_not_high_confidence() -> None:
    policy = {
        "rules": {
            RECOVERY_TIER: {
                "4s": {
                    "enabled": False,
                    "minimumProbability": None,
                    "minimumMargin": None,
                }
            }
        }
    }
    eligible, reason, _ = high_confidence_eligible(
        policy,
        quality_tier=RECOVERY_TIER,
        predicted_tile="4s",
        probability=0.999,
        margin=0.99,
        fallback_probability=0.70,
    )
    assert eligible is False
    assert reason == "review_policy_disabled"


def test_unknown_group_falls_back_to_global_threshold() -> None:
    eligible, reason, required = high_confidence_eligible(
        {"rules": {}},
        quality_tier=STANDARD_TIER,
        predicted_tile="東",
        probability=0.80,
        margin=0.50,
        fallback_probability=0.70,
    )
    assert eligible is True
    assert reason == "global_threshold_no_review_rule"
    assert required == 0.70

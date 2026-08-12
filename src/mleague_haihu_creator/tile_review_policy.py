from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping


STANDARD_TIER = "standard"
RECOVERY_TIER = "face_filter_recovery"


def candidate_quality_tier(record: Mapping[str, Any]) -> str:
    """Return the extraction tier without inferring it from the image label."""
    validation = record.get("singleTileValidation")
    if isinstance(validation, Mapping):
        recovery_mode = validation.get("recoveryMode")
        if recovery_mode:
            return str(recovery_mode)
    return STANDARD_TIER


@dataclass(frozen=True)
class ReviewedPrediction:
    predicted_tile: str
    probability: float
    margin: float
    quality_tier: str
    accepted_as_predicted: bool


def _best_rule(
    rows: list[ReviewedPrediction],
    *,
    target_precision: float,
    minimum_selected: int,
    base_probability: float,
) -> dict[str, Any]:
    # Do not place a threshold immediately above one observed error.  A fixed,
    # coarse grid keeps the policy understandable and avoids fitting to the
    # last few decimals of this review batch.
    candidates = sorted(
        {
            base_probability,
            *(
                value
                for value in (
                    0.70,
                    0.75,
                    0.80,
                    0.85,
                    0.90,
                    0.95,
                    0.98,
                    0.99,
                    0.995,
                )
                if value >= base_probability
            ),
        }
    )
    best: dict[str, Any] | None = None
    for threshold in candidates:
        selected = [row for row in rows if row.probability >= threshold]
        if len(selected) < minimum_selected:
            continue
        correct = sum(row.accepted_as_predicted for row in selected)
        precision = correct / len(selected)
        if precision < target_precision:
            continue
        candidate = {
            "enabled": True,
            "minimumProbability": threshold,
            "minimumMargin": 0.0,
            "reviewedSelected": len(selected),
            "reviewedCorrect": correct,
            "reviewedPrecision": precision,
        }
        if best is None or (
            candidate["reviewedSelected"],
            -candidate["minimumProbability"],
        ) > (
            best["reviewedSelected"],
            -best["minimumProbability"],
        ):
            best = candidate
    if best is not None:
        return best
    return {
        "enabled": False,
        "minimumProbability": None,
        "minimumMargin": None,
        "reviewedSelected": 0,
        "reviewedCorrect": 0,
        "reviewedPrecision": None,
    }


def derive_review_policy(
    reviewed: Iterable[ReviewedPrediction],
    *,
    target_precision: float = 0.99,
    minimum_selected: int = 5,
    base_probability: float = 0.70,
) -> dict[str, Any]:
    if not 0.0 < target_precision <= 1.0:
        raise ValueError("target_precision must be in (0, 1]")
    if minimum_selected < 1:
        raise ValueError("minimum_selected must be positive")
    if not 0.0 <= base_probability < 1.0:
        raise ValueError("base_probability must be in [0, 1)")

    rows = list(reviewed)
    grouped: dict[tuple[str, str], list[ReviewedPrediction]] = {}
    for row in rows:
        if not 0.0 <= row.probability <= 1.0:
            raise ValueError("probability must be between zero and one")
        grouped.setdefault(
            (row.quality_tier, row.predicted_tile),
            [],
        ).append(row)

    rules: dict[str, dict[str, Any]] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    for (tier, tile), values in sorted(grouped.items()):
        rule = _best_rule(
            values,
            target_precision=target_precision,
            minimum_selected=minimum_selected,
            base_probability=base_probability,
        )
        rules.setdefault(tier, {})[tile] = rule
        accepted = sum(value.accepted_as_predicted for value in values)
        diagnostics.setdefault(tier, {})[tile] = {
            "reviewed": len(values),
            "acceptedAsPredicted": accepted,
            "rejectedOrRelabelled": len(values) - accepted,
        }

    return {
        "schemaVersion": 1,
        "artifactType": "tile_review_selection_policy",
        "policyBasis": "user_review_diagnostic_records",
        "automaticAccuracyClaim": False,
        "targetReviewedPrecision": target_precision,
        "minimumReviewedSelected": minimum_selected,
        "baseProbability": base_probability,
        "rules": rules,
        "diagnostics": diagnostics,
    }


def high_confidence_eligible(
    policy: Mapping[str, Any] | None,
    *,
    quality_tier: str,
    predicted_tile: str,
    probability: float,
    margin: float,
    fallback_probability: float,
) -> tuple[bool, str, float]:
    """Apply a policy conservatively; unknown groups use the global threshold."""
    required_probability = fallback_probability
    if policy is None:
        return (
            probability >= required_probability,
            "global_threshold",
            required_probability,
        )

    rules = policy.get("rules")
    tier_rules = rules.get(quality_tier) if isinstance(rules, Mapping) else None
    rule = (
        tier_rules.get(predicted_tile)
        if isinstance(tier_rules, Mapping)
        else None
    )
    if not isinstance(rule, Mapping):
        return (
            probability >= required_probability,
            "global_threshold_no_review_rule",
            required_probability,
        )
    if not bool(rule.get("enabled")):
        return False, "review_policy_disabled", 1.0

    configured_probability = rule.get("minimumProbability")
    if configured_probability is not None:
        required_probability = max(
            required_probability,
            float(configured_probability),
        )
    required_margin = float(rule.get("minimumMargin") or 0.0)
    if probability < required_probability:
        return False, "below_class_tier_probability", required_probability
    if margin < required_margin:
        return False, "below_class_tier_margin", required_probability
    return True, "class_tier_policy", required_probability

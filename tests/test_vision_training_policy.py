from pathlib import Path


def test_training_policy_marks_calibration_non_production() -> None:
    text = Path("docs/vision_training_policy.md").read_text(encoding="utf-8")

    assert "productionInputEligible: false" in text
    assert "positionLabelsVerified: true" in text
    assert "配列順を画面上の左から右の位置へ対応づけてはならない" in text
    assert "同一対局をモデル精度の最終評価には使わない" in text

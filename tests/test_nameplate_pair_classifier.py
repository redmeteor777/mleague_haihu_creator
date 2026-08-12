from __future__ import annotations

import joblib
import numpy as np
from PIL import Image

from mleague_haihu_creator.nameplate_pair_classifier import (
    build_nameplate_pair_training_set,
    same_plate_probability,
    train_nameplate_pair_model,
)


def _write_group(root, match, group, values) -> None:
    folder = root / match / "accepted" / group
    folder.mkdir(parents=True)
    for index, value in enumerate(values):
        rgb = np.full((48, 128, 3), value, dtype=np.uint8)
        rgb[:, index * 10 : index * 10 + 5] = 255 - value
        Image.fromarray(rgb).save(folder / f"{index}.png")


def test_builds_same_and_different_pairs_only_within_each_match(tmp_path) -> None:
    _write_group(tmp_path, "match-1", "plate_01", (20, 25))
    _write_group(tmp_path, "match-1", "plate_02", (180, 185))

    features, labels, summary = build_nameplate_pair_training_set(tmp_path)

    assert features.shape[0] == 6
    assert labels.tolist().count(1) == 2
    assert labels.tolist().count(0) == 4
    assert summary["matchCount"] == 1
    assert summary["acceptedImageCount"] == 4


def test_trains_versioned_pair_model_from_reviewed_groups(tmp_path) -> None:
    _write_group(tmp_path, "match-1", "plate_01", (20, 25, 30))
    _write_group(tmp_path, "match-1", "plate_02", (180, 185, 190))
    target = tmp_path / "model.joblib"

    summary = train_nameplate_pair_model(tmp_path, target)
    payload = joblib.load(target)
    image = np.full((48, 128, 3), 20, dtype=np.uint8)
    probability = same_plate_probability(payload, image, image.copy())

    assert summary["samePairCount"] == 6
    assert summary["differentPairCount"] == 9
    assert payload["manualLabelsUsedForTraining"] is True
    assert 0.0 <= probability <= 1.0

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from mleague_haihu_creator.river_slot_occupancy import (
    track_unresolved_river_slot_occupancy,
)
from mleague_haihu_creator.river_tracking import RiverLayout


def _write_frame(path: Path, *, occupied: bool) -> None:
    rgb = np.zeros((100, 160, 3), dtype=np.uint8)
    rgb[:, :] = (25, 105, 65)
    if occupied:
        rgb[35:45, 65:80] = (230, 230, 225)
    Image.fromarray(rgb).save(path)


def _inputs(tmp_path: Path) -> tuple[dict, dict, Path, Path]:
    frames = tmp_path / "frames"
    frames.mkdir()
    values = []
    for index, (timestamp, shot, occupied) in enumerate(
        [
            (1.0, 1, False),
            (1.1, 1, False),
            (3.0, 2, False),
            (3.1, 2, False),
            (7.0, 3, True),
            (7.1, 3, True),
            (9.0, 4, True),
            (9.1, 4, True),
        ]
    ):
        path = frames / f"frame_{index:03d}.png"
        _write_frame(path, occupied=occupied)
        values.append(
            {
                "frameIndex": index,
                "timestampSeconds": timestamp,
                "shotId": shot,
                "cameraClass": 2,
                "sceneClass": "table",
                "image": f"frames/{path.name}",
            }
        )
    action_index = {
        "artifactType": "action_scan_index",
        "manualLabelsUsed": False,
        "frames": values,
    }
    discards = {
        "manualLabelsUsed": False,
        "roundId": "east1",
        "events": [
            {
                "eventRef": "target",
                "timestampSeconds": 5.0,
                "cameraClass": 2,
                "changeCandidate": {
                    "box": [65, 35, 80, 45],
                    "changedPixels": 150,
                    "fillRatio": 1.0,
                    "score": 150.0,
                },
                "evidence": [
                    {"role": "before", "image": "frames/frame_002.png"}
                ],
                "postDiscardOutcome": {
                    "kind": "unresolved_after_context"
                },
            }
        ],
    }
    action_path = tmp_path / "action.json"
    discard_path = tmp_path / "discards.json"
    return discards, action_index, discard_path, action_path


def test_observes_empty_to_occupied_slot_without_applying_event_as_evidence(
    tmp_path: Path,
) -> None:
    discards, action_index, discard_path, action_path = _inputs(tmp_path)

    result = track_unresolved_river_slot_occupancy(
        discards,
        action_index,
        discard_artifact_path=discard_path,
        action_index_path=action_path,
        layout=RiverLayout(
            change_roi=(0.0, 0.0, 1.0, 1.0),
            patch_padding=(0.0, 0.0, 0.0, 0.0),
        ),
    )

    assert result["summary"]["slotOccupancyIncreaseObservedCount"] == 1
    assert result["observations"][0]["status"] == "slot_occupancy_increase_observed"
    assert result["promotionPolicy"]["eventSelfApplicationIsEvidence"] is False


def test_keeps_target_unresolved_when_slot_geometry_is_missing(
    tmp_path: Path,
) -> None:
    discards, action_index, discard_path, action_path = _inputs(tmp_path)
    discards["events"][0]["changeCandidate"] = None

    result = track_unresolved_river_slot_occupancy(
        discards,
        action_index,
        discard_artifact_path=discard_path,
        action_index_path=action_path,
        layout=RiverLayout(
            change_roi=(0.0, 0.0, 1.0, 1.0),
            patch_padding=(0.0, 0.0, 0.0, 0.0),
        ),
    )

    assert result["summary"]["stillUnresolvedCount"] == 1
    assert result["observations"][0]["status"] == "unresolved"


def test_intervening_same_slot_event_prevents_attribution(tmp_path: Path) -> None:
    discards, action_index, discard_path, action_path = _inputs(tmp_path)
    interfering = dict(discards["events"][0])
    interfering["eventRef"] = "fixed-later"
    interfering["timestampSeconds"] = 6.0
    interfering["postDiscardOutcome"] = {"kind": "river_persisted"}
    discards["events"].append(interfering)

    result = track_unresolved_river_slot_occupancy(
        discards,
        action_index,
        discard_artifact_path=discard_path,
        action_index_path=action_path,
        layout=RiverLayout(
            change_roi=(0.0, 0.0, 1.0, 1.0),
            patch_padding=(0.0, 0.0, 0.0, 0.0),
        ),
    )

    assert result["summary"]["slotOccupancyIncreaseObservedCount"] == 0
    assert result["observations"][0]["interferingEventRefs"] == ["fixed-later"]
    assert result["summary"]["fixedEventsModifiedCount"] == 0


def test_accepts_legacy_automatic_action_index_without_manual_label_field(
    tmp_path: Path,
) -> None:
    discards, action_index, discard_path, action_path = _inputs(tmp_path)
    del action_index["manualLabelsUsed"]

    result = track_unresolved_river_slot_occupancy(
        discards,
        action_index,
        discard_artifact_path=discard_path,
        action_index_path=action_path,
        layout=RiverLayout(
            change_roi=(0.0, 0.0, 1.0, 1.0),
            patch_padding=(0.0, 0.0, 0.0, 0.0),
        ),
    )

    assert result["manualLabelsUsed"] is False
    assert result["inputProvenance"]["legacyActionIndexWithoutManualLabelsField"] is True


def test_rejects_multi_tile_change_region_as_a_single_slot(tmp_path: Path) -> None:
    discards, action_index, discard_path, action_path = _inputs(tmp_path)
    discards["events"][0]["changeCandidate"]["box"] = [40, 25, 120, 70]

    result = track_unresolved_river_slot_occupancy(
        discards,
        action_index,
        discard_artifact_path=discard_path,
        action_index_path=action_path,
        layout=RiverLayout(
            change_roi=(0.0, 0.0, 1.0, 1.0),
            patch_padding=(0.0, 0.0, 0.0, 0.0),
        ),
    )

    assert result["summary"]["slotOccupancyIncreaseObservedCount"] == 0
    assert result["observations"][0]["reason"] == (
        "event has no independently observable slot geometry"
    )

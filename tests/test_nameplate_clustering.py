from __future__ import annotations

import numpy as np

from mleague_haihu_creator.nameplate_clustering import (
    classify_event_nameplates_from_prototypes,
    cluster_nameplate_descriptors,
)


def test_kmedoids_groups_nearby_plate_descriptors() -> None:
    # Descriptor length keeps the production distance split (144 color + edges).
    centers = [np.full(528, value, dtype=np.float32) for value in (0.0, 1.0, 2.0, 3.0)]
    values = [
        center + np.full(528, offset, dtype=np.float32)
        for center in centers
        for offset in (0.0, 0.01)
    ]

    labels, medoids, distances = cluster_nameplate_descriptors(values, class_count=4)

    assert len(set(labels)) == 4
    assert all(labels[index] == labels[index + 1] for index in range(0, 8, 2))
    assert len(medoids) == 4
    assert all(second > first for first, second in distances)


def test_kmedoids_rejects_more_classes_than_events() -> None:
    try:
        cluster_nameplate_descriptors([np.zeros(528, dtype=np.float32)], class_count=2)
    except ValueError as exc:
        assert "sample count" in str(exc)
    else:
        raise AssertionError("invalid class count must fail")


def test_classification_keeps_prototype_class_ids(monkeypatch) -> None:
    descriptors = {
        "prototype-a": np.zeros(528, dtype=np.float32),
        "prototype-b": np.ones(528, dtype=np.float32),
        "target": np.full(528, 0.9, dtype=np.float32),
    }
    monkeypatch.setattr(
        "mleague_haihu_creator.nameplate_clustering._event_descriptor",
        lambda event: descriptors[event["eventRef"]],
    )
    result = classify_event_nameplates_from_prototypes(
        {"events": [{"eventRef": "target", "sourceFrames": []}]},
        prototype_classes={
            "prototypes": [
                {"plateClass": "class-a", "eventRef": "prototype-a"},
                {"plateClass": "class-b", "eventRef": "prototype-b"},
            ]
        },
        prototype_events={
            "events": [
                {"eventRef": "prototype-a"},
                {"eventRef": "prototype-b"},
            ]
        },
    )

    assert result["events"][0]["plateClass"] == "class-b"

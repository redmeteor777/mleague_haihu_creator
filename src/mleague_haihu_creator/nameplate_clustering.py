from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .nameplate_classifier import (
    descriptor_distance,
    extract_nameplate_patch,
    nameplate_descriptor,
)


def _event_descriptor(event: Mapping[str, Any]) -> np.ndarray:
    values = []
    crops = list(event.get("nameplateCrops", []))
    sources = (
        [(value["path"], value["box"]) for value in crops]
        if crops
        else [(path, None) for path in event.get("sourceFrames", [])]
    )
    for path, box in sources:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        if box is None:
            patch = extract_nameplate_patch(rgb)
        else:
            left, top, right, bottom = (int(value) for value in box)
            patch = np.ascontiguousarray(rgb[top:bottom, left:right])
        values.append(nameplate_descriptor(patch))
    if not values:
        raise ValueError("event requires at least one source frame")
    return np.median(np.stack(values), axis=0).astype(np.float32)


def cluster_nameplate_descriptors(
    descriptors: list[np.ndarray],
    *,
    class_count: int = 4,
    maximum_iterations: int = 50,
) -> tuple[list[int], list[int], list[tuple[float, float]]]:
    """Deterministic small-sample k-medoids using the plate distance metric."""
    if class_count < 1 or class_count > len(descriptors):
        raise ValueError("class_count must be between one and the sample count")
    if maximum_iterations < 1:
        raise ValueError("maximum_iterations must be positive")
    medoids = [0]
    while len(medoids) < class_count:
        next_index = max(
            (index for index in range(len(descriptors)) if index not in medoids),
            key=lambda index: min(
                descriptor_distance(descriptors[index], descriptors[value])
                for value in medoids
            ),
        )
        medoids.append(next_index)

    labels = [0] * len(descriptors)
    for _ in range(maximum_iterations):
        distances = [
            [descriptor_distance(value, descriptors[medoid]) for medoid in medoids]
            for value in descriptors
        ]
        labels = [int(np.argmin(value)) for value in distances]
        updated = []
        for label in range(class_count):
            members = [index for index, value in enumerate(labels) if value == label]
            if not members:
                updated.append(medoids[label])
                continue
            updated.append(
                min(
                    members,
                    key=lambda candidate: sum(
                        descriptor_distance(descriptors[candidate], descriptors[member])
                        for member in members
                    ),
                )
            )
        if updated == medoids:
            break
        medoids = updated

    ranked_distances = []
    for descriptor in descriptors:
        values = sorted(
            descriptor_distance(descriptor, descriptors[medoid]) for medoid in medoids
        )
        ranked_distances.append(
            (values[0], values[1] if len(values) >= 2 else float("inf"))
        )
    return labels, medoids, ranked_distances


def cluster_event_nameplates(
    grouped_events: Mapping[str, Any],
    *,
    class_count: int = 4,
) -> dict[str, Any]:
    events = list(grouped_events.get("events", []))
    if len(events) < class_count:
        raise ValueError("not enough grouped events for requested nameplate classes")
    descriptors = [_event_descriptor(value) for value in events]
    labels, medoids, distances = cluster_nameplate_descriptors(
        descriptors, class_count=class_count
    )
    values = []
    for event, label, (best, second) in zip(events, labels, distances, strict=True):
        values.append(
            {
                "eventRef": event["eventRef"],
                "plateClass": f"plate-class-{label + 1}",
                "distance": round(best, 6),
                "margin": round(second - best, 6),
                "sourceFrames": list(event["sourceFrames"]),
            }
        )
    diagnostics = []
    conflict_count = 0
    for label in range(class_count):
        members = [
            event
            for event, assigned in zip(events, labels, strict=True)
            if assigned == label
        ]
        colors = sorted(
            {
                color
                for event in members
                for color in event.get("nameplateColors", [])
            }
        )
        conflict = len(colors) > 1
        conflict_count += int(conflict)
        diagnostics.append(
            {
                "plateClass": f"plate-class-{label + 1}",
                "eventCount": len(members),
                "observedColors": colors,
                "colorConflict": conflict,
            }
        )
    return {
        "schemaVersion": 1,
        "artifactType": "event_nameplate_classes",
        "roundId": grouped_events.get("roundId"),
        "classCount": class_count,
        "events": values,
        "status": "needs_more_evidence" if conflict_count else "inferred",
        "classDiagnostics": diagnostics,
        "prototypes": [
            {
                "plateClass": f"plate-class-{index + 1}",
                "eventRef": events[medoid]["eventRef"],
                "sourceFrames": list(events[medoid]["sourceFrames"]),
            }
            for index, medoid in enumerate(medoids)
        ],
    }


def classify_event_nameplates_from_prototypes(
    grouped_events: Mapping[str, Any],
    *,
    prototype_classes: Mapping[str, Any],
    prototype_events: Mapping[str, Any],
) -> dict[str, Any]:
    """Classify a larger event set without allowing prototype IDs to drift."""
    source_by_ref = {
        str(value["eventRef"]): value for value in prototype_events.get("events", [])
    }
    prototypes: list[tuple[str, str, np.ndarray]] = []
    for value in prototype_classes.get("prototypes", []):
        event_ref = str(value["eventRef"])
        if event_ref not in source_by_ref:
            raise ValueError(f"missing prototype event {event_ref}")
        prototypes.append(
            (
                str(value["plateClass"]),
                event_ref,
                _event_descriptor(source_by_ref[event_ref]),
            )
        )
    if not prototypes:
        raise ValueError("prototype class artifact contains no prototypes")

    values = []
    for event in grouped_events.get("events", []):
        descriptor = _event_descriptor(event)
        distances = sorted(
            (
                descriptor_distance(descriptor, prototype),
                plate_class,
                prototype_ref,
            )
            for plate_class, prototype_ref, prototype in prototypes
        )
        best, plate_class, prototype_ref = distances[0]
        second = distances[1][0] if len(distances) > 1 else float("inf")
        values.append(
            {
                "eventRef": event["eventRef"],
                "plateClass": plate_class,
                "prototypeEventRef": prototype_ref,
                "distance": round(best, 6),
                "margin": round(second - best, 6),
                "sourceFrames": list(event["sourceFrames"]),
            }
        )
    return {
        "schemaVersion": 1,
        "artifactType": "event_nameplate_classes",
        "roundId": grouped_events.get("roundId"),
        "classCount": len(prototypes),
        "events": values,
        "status": "inferred",
        "prototypeSource": {
            "roundId": prototype_events.get("roundId"),
            "eventRefs": [value[1] for value in prototypes],
        },
    }

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image


def rectify_meld_inset_content(
    rgb: np.ndarray,
    content_box: tuple[int, int, int, int],
    *,
    rotation_degrees: float = -45.0,
) -> np.ndarray:
    """Crop and rotate the 2025-26 diagonal inset into horizontal meld rows."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape HxWx3")
    x0, y0, x1, y1 = content_box
    if not 0 <= x0 < x1 <= rgb.shape[1] or not 0 <= y0 < y1 <= rgb.shape[0]:
        raise ValueError("content_box must be inside the source image")
    content = Image.fromarray(np.ascontiguousarray(rgb[y0:y1, x0:x1]))
    rectified = content.rotate(
        rotation_degrees,
        resample=Image.Resampling.BICUBIC,
        expand=True,
        fillcolor=(0, 0, 0),
    )
    return np.asarray(rectified.convert("RGB"))


def extract_rectified_meld_contents(
    inset_artifact: Mapping[str, Any],
    *,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Write one rectified representative per persistent inventory state."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    observations = []
    for state in inset_artifact.get("contentStates", []):
        source = Path(str(state["representativeImage"]))
        box = tuple(int(value) for value in state["representativeContentBox"])
        with Image.open(source) as image:
            rgb = np.asarray(image.convert("RGB"))
        rectified = rectify_meld_inset_content(rgb, box)  # type: ignore[arg-type]
        target = destination / f"{state['contentStateRef']}.png"
        Image.fromarray(rectified).save(target)
        observations.append(
            {
                "contentStateRef": state["contentStateRef"],
                "sourceImage": source.as_posix(),
                "sourceContentBox": list(box),
                "rectifiedImage": target.as_posix(),
                "rotationDegrees": -45.0,
                "contentWhiteFractionMedian": state["contentWhiteFractionMedian"],
                "candidateFineScanWindow": dict(state["candidateFineScanWindow"]),
                "needsTileClassification": True,
                "needsActorResolution": True,
            }
        )
    return {
        "schemaVersion": 1,
        "artifactType": "rectified_meld_content_observations",
        "roundId": inset_artifact.get("roundId"),
        "profileId": inset_artifact.get("profileId"),
        "observations": observations,
        "summary": {"contentStateCount": len(observations)},
    }

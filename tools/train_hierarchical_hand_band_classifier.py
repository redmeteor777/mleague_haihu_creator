from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import sys
from pathlib import Path

import joblib
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))

from train_hand_band_classifier import (  # noqa: E402
    _image_paths,
    _new_model,
    _sha256,
)
from mleague_haihu_creator.hand_band import (  # noqa: E402
    ALL_OUTPUT_CLASSES,
    COUNT_BANDS,
    HIERARCHICAL_ARTIFACT_TYPE,
    HIERARCHICAL_SCHEMA_VERSION,
    LENGTH_CLASSES,
    LENGTH_FEATURE_ID,
    QUALITY_CLASSES,
    QUALITY_FEATURE_ID,
    REDUCED_BANDS,
    build_hand_band_model_input_from_path,
    build_hand_band_model_input_from_path_for_angle,
    quality_row_rgb,
    row_image_feature,
)


ANGLE_SUFFIXES = ("a", "b")
TRAINING_FOLDER_TO_BASE_CLASS = {
    **{
        f"{band}_{suffix}": band
        for band in COUNT_BANDS
        for suffix in ANGLE_SUFFIXES
    },
    "not_a_hand": "not_a_hand",
    "exclude_a": "exclude",
    "exclude_b": "exclude",
}


def quality_label(band: str) -> str:
    return "valid_hand" if band in COUNT_BANDS else band


def length_label(band: str) -> str:
    if band == "count_13_14":
        return "count_13_14"
    if band in REDUCED_BANDS:
        return "reduced_hand"
    raise ValueError(f"band is not a valid hand-count class: {band}")


def _extract_labeled_sample(
    path: Path, band: str, *, source_folder: str, angle_class: str | None
) -> dict[str, object]:
    if band in COUNT_BANDS:
        if angle_class is None:
            model_input = build_hand_band_model_input_from_path(path)
        else:
            model_input = build_hand_band_model_input_from_path_for_angle(
                path, angle_class=angle_class
            )
        quality_feature = model_input.quality_feature
        length_feature = model_input.length_feature
    else:
        from PIL import Image

        with Image.open(path) as source:
            rgb = np.asarray(source.convert("RGB"))
        quality_feature = row_image_feature(quality_row_rgb(rgb))
        length_feature = None
    return {
        "path": path.resolve().as_posix(),
        "band": band,
        "sourceFolder": source_folder,
        "angleClass": angle_class,
        "sha256": _sha256(path),
        "qualityFeature": quality_feature,
        "lengthFeature": length_feature,
    }


def train_hierarchical_classifier(
    *,
    training_root: Path,
    output_path: Path,
    allow_missing_length_rows: bool = False,
    workers: int = 1,
) -> dict[str, object]:
    if workers < 1:
        raise ValueError("workers must be positive")
    samples: list[dict[str, object]] = []
    sample_counts = {band: 0 for band in ALL_OUTPUT_CLASSES}
    training_folder_counts = {
        folder_name: 0 for folder_name in TRAINING_FOLDER_TO_BASE_CLASS
    }
    length_sample_counts = {band: 0 for band in COUNT_BANDS}
    length_excluded_counts = {band: 0 for band in COUNT_BANDS}
    length_excluded_samples: list[dict[str, str]] = []
    for source_folder, band in TRAINING_FOLDER_TO_BASE_CLASS.items():
        folder = training_root / source_folder
        if not folder.is_dir():
            raise ValueError(f"training folder is missing: {source_folder}")
        paths = _image_paths(folder)
        angle_class = (
            "angle_a"
            if source_folder.endswith("_a")
            else "angle_b"
            if source_folder.endswith("_b")
            else None
        )
        extractor = partial(
            _extract_labeled_sample,
            band=band,
            source_folder=source_folder,
            angle_class=angle_class,
        )
        executor = (
            ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
        )
        try:
            extracted = executor.map(extractor, paths) if executor else map(extractor, paths)
            for index, sample in enumerate(extracted, start=1):
                path = Path(str(sample["path"]))
                if band in COUNT_BANDS and sample["lengthFeature"] is None:
                    if not allow_missing_length_rows:
                        raise ValueError(
                            f"labelled hand has no valid length row: {path.resolve()}"
                        )
                    length_excluded_counts[band] += 1
                    length_excluded_samples.append(
                        {
                            "path": path.resolve().as_posix(),
                            "band": band,
                            "sha256": str(sample["sha256"]),
                            "reason": "length_row_not_found",
                        }
                    )
                elif band in COUNT_BANDS:
                    length_sample_counts[band] += 1
                samples.append(sample)
                sample_counts[band] += 1
                training_folder_counts[source_folder] += 1
                if index % 250 == 0 or index == len(paths):
                    print(f"features {band}: {index}/{len(paths)}", flush=True)
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    missing_base_classes = [
        band
        for band in (*COUNT_BANDS, "not_a_hand", "exclude")
        if sample_counts[band] == 0
    ]
    if missing_base_classes:
        raise ValueError(f"training classes have no images: {missing_base_classes}")

    quality_features = np.stack([sample["qualityFeature"] for sample in samples])
    quality_targets = np.asarray(
        [quality_label(str(sample["band"])) for sample in samples]
    )
    quality_model = _new_model()
    quality_model.fit(quality_features, quality_targets)

    hand_indices = [
        index
        for index, sample in enumerate(samples)
        if sample["band"] in COUNT_BANDS and sample["lengthFeature"] is not None
    ]
    if not hand_indices:
        raise ValueError("no labelled hand has a valid length row")
    length_model = _new_model()
    length_model.fit(
        np.stack([samples[index]["lengthFeature"] for index in hand_indices]),
        np.asarray([length_label(str(samples[index]["band"])) for index in hand_indices]),
    )

    reduced_indices = [
        index
        for index, sample in enumerate(samples)
        if sample["band"] in REDUCED_BANDS and sample["lengthFeature"] is not None
    ]
    missing_reduced = [band for band in REDUCED_BANDS if length_sample_counts[band] == 0]
    if missing_reduced:
        raise ValueError(f"reduced classes have no valid length rows: {missing_reduced}")
    reduced_model = _new_model()
    reduced_model.fit(
        np.stack([samples[index]["lengthFeature"] for index in reduced_indices]),
        np.asarray([str(samples[index]["band"]) for index in reduced_indices]),
    )

    serializable_samples = [
        {
            key: value
            for key, value in sample.items()
            if key not in {"qualityFeature", "lengthFeature"}
        }
        for sample in samples
    ]
    artifact: dict[str, object] = {
        "schemaVersion": HIERARCHICAL_SCHEMA_VERSION,
        "artifactType": HIERARCHICAL_ARTIFACT_TYPE,
        "manualLabelsUsed": True,
        "productionInputEligible": False,
        "sampleCount": len(samples),
        "sampleCounts": sample_counts,
        "trainingFolderCounts": training_folder_counts,
        "trainingLayout": "angle_suffixed_13_class_v1",
        "lengthSampleCount": len(hand_indices),
        "lengthSampleCounts": length_sample_counts,
        "lengthExcludedCount": len(length_excluded_samples),
        "lengthExcludedCounts": length_excluded_counts,
        "lengthExcludedSamples": length_excluded_samples,
        "qualityClasses": list(QUALITY_CLASSES),
        "lengthClasses": list(LENGTH_CLASSES),
        "reducedClasses": list(REDUCED_BANDS),
        "outputClasses": list(ALL_OUTPUT_CLASSES),
        "confidencePolicy": "minimum_selected_probability_along_path",
        "featureContract": {
            "qualityFeatureId": QUALITY_FEATURE_ID,
            "lengthFeatureId": LENGTH_FEATURE_ID,
            "preprocessor": "mleague_haihu_creator.hand_band.build_hand_band_model_input",
            "angleAwarePreprocessor": "mleague_haihu_creator.hand_band.build_hand_band_model_input_for_angle",
        },
        "trainingSamples": serializable_samples,
        "qualityModel": quality_model,
        "lengthModel": length_model,
        "reducedModel": reduced_model,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--training-root",
        type=Path,
        default=REPOSITORY_ROOT / "training_data/hand_band",
    )
    parser.add_argument("--allow-missing-length-rows", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT
        / "tmp/hand_band_classifier/hierarchical_hand_band_classifier.joblib",
    )
    args = parser.parse_args()
    artifact = train_hierarchical_classifier(
        training_root=args.training_root.resolve(),
        output_path=args.output.resolve(),
        allow_missing_length_rows=args.allow_missing_length_rows,
        workers=args.workers,
    )
    print(
        json.dumps(
            {
                "output": args.output.resolve().as_posix(),
                "sampleCount": artifact["sampleCount"],
                "sampleCounts": artifact["sampleCounts"],
                "trainingFolderCounts": artifact["trainingFolderCounts"],
                "lengthSampleCount": artifact["lengthSampleCount"],
                "lengthSampleCounts": artifact["lengthSampleCounts"],
                "lengthExcludedCount": artifact["lengthExcludedCount"],
                "lengthExcludedCounts": artifact["lengthExcludedCounts"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

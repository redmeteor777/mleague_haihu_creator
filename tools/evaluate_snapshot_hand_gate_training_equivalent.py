from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

import numpy as np
from PIL import Image


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))

from classify_hand_candidates_hierarchical import (  # noqa: E402
    _load_artifact,
    predict_hierarchy,
)
from evaluate_snapshot_hand_gate import (  # noqa: E402
    _patch_diagnostics,
    _save_review_pair,
    _sha256,
    choose_count_for_band,
    gate_decision,
)
from predict_hand_bands_for_video import (  # noqa: E402
    OBSERVATION_MINIMUM_SCORE,
    SAMPLING_FPS,
    _extract_one_fps,
)
from mleague_haihu_creator.hand_band import (  # noqa: E402
    build_hand_band_model_input_from_path,
)
from mleague_haihu_creator.round_observation import (  # noqa: E402
    observe_hand_frame,
    segment_hand_shots,
)
from mleague_haihu_creator.training_candidate_extraction import (  # noqa: E402
    _extract_frame_candidates,
)
from mleague_haihu_creator.tile_faces import split_hand_tiles  # noqa: E402


def evaluate_training_equivalent_video(
    *,
    video: Path,
    model_path: Path,
    output_root: Path,
) -> dict[str, object]:
    if not video.is_file():
        raise FileNotFoundError(video)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    review_root = output_root / "review_pairs"
    review_root.mkdir()
    artifact = _load_artifact(model_path)

    with TemporaryDirectory(
        prefix="snapshot_gate_training_equivalent_",
        dir=REPOSITORY_ROOT / "tmp",
    ) as temporary:
        frames = _extract_one_fps(video, Path(temporary) / "frames")
        observations = []
        for index, path in enumerate(frames):
            observation = observe_hand_frame(
                path,
                frame_index=index,
                timestamp_seconds=index / SAMPLING_FPS,
                minimum_score=OBSERVATION_MINIMUM_SCORE,
            )
            if observation is not None:
                observations.append(observation)
            if (index + 1) % 500 == 0:
                print(
                    f"observed={index + 1}/{len(frames)} "
                    f"accepted={len(observations)}",
                    flush=True,
                )
        shots = segment_hand_shots(observations)

        records: list[dict[str, object]] = []
        counts = {
            "sampledFrames": len(frames),
            "framesRejectedByObservationGate": len(frames) - len(observations),
            "shotCount": len(shots),
            "baselineRectified": 0,
            "qualityRejected": 0,
            "gatedSplitAvailable": 0,
            "countChanged": 0,
            "reviewPairs": 0,
        }
        for shot_number, shot in enumerate(shots, start=1):
            representative = shot.recognition_frames[0]
            prediction = predict_hierarchy(
                artifact,
                build_hand_band_model_input_from_path(representative.image_path),
            )
            decision = gate_decision(prediction)
            with Image.open(representative.image_path) as source:
                rgb = np.asarray(source.convert("RGB"))
            status, baseline = _extract_frame_candidates(
                rgb,
                minimum_hand_score=100.0,
                minimum_geometry_score=50.0,
                maximum_count_residual=0.90,
                minimum_patch_sharpness=20.0,
                minimum_patch_light_fraction=0.22,
            )
            record: dict[str, object] = {
                "shotNumber": shot_number,
                "shotId": shot.shot_id,
                "startSeconds": round(shot.start_seconds, 6),
                "endSeconds": round(shot.end_seconds, 6),
                "representativeSourceFrame": representative.image_path.name,
                "representativePolicy": "first_recognition_frame",
                "baselineStatus": status,
                "prediction": prediction,
                "gateDecision": decision,
                "reviewPair": None,
            }
            if status != "rectified" or baseline is None:
                records.append(record)
                continue

            counts["baselineRectified"] += 1
            row = baseline["row"]
            baseline_count = int(baseline["count"])
            baseline_patches = [value["patch"] for value in baseline["patches"]]
            record["baseline"] = {
                "count": baseline_count,
                "residual": float(baseline["residual"]),
                **_patch_diagnostics(baseline_patches),
            }
            gated_patches: list[np.ndarray] = []
            if not bool(decision["accepted"]):
                counts["qualityRejected"] += 1
                record["gated"] = {"status": "quality_rejected", "count": None}
            else:
                predicted_band = str(prediction["predictedBand"])
                gated_count, gated_residual = choose_count_for_band(
                    row.shape, predicted_band
                )
                gated_patches = split_hand_tiles(row, gated_count)
                counts["gatedSplitAvailable"] += 1
                if gated_count != baseline_count:
                    counts["countChanged"] += 1
                record["gated"] = {
                    "status": "split_available",
                    "count": gated_count,
                    "residual": gated_residual,
                    **_patch_diagnostics(gated_patches),
                }

            if (
                not bool(decision["accepted"])
                or record["gated"].get("count") != baseline_count
            ):
                record["reviewPair"] = _save_review_pair(
                    review_root,
                    frame_index=shot_number,
                    frame=rgb,
                    baseline_row=row,
                    baseline_patches=baseline_patches,
                    gated_patches=gated_patches,
                    record=record,
                )
                counts["reviewPairs"] += 1
            records.append(record)

    payload: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "snapshot_hand_gate_training_equivalent_diagnostic",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "video": video.resolve().as_posix(),
        "videoSha256": _sha256(video),
        "model": model_path.resolve().as_posix(),
        "modelSha256": _sha256(model_path),
        "preprocessing": {
            "frameExtraction": "predict_hand_bands_for_video._extract_one_fps",
            "fps": SAMPLING_FPS,
            "width": 480,
            "jpegQualityArgument": 3,
            "observationMinimumScore": OBSERVATION_MINIMUM_SCORE,
            "shotSegmentation": "segment_hand_shots",
            "representativePolicy": "first_recognition_frame",
            "modelInput": "mleague_haihu_creator.hand_band.build_hand_band_model_input_from_path",
        },
        "counts": counts,
        "records": records,
        "limitations": [
            "the model was trained from manually labelled images",
            "there is no independent frozen ground truth for this video",
            "exclude-triggered neighbouring-frame resampling is not implemented",
            "count changes are diagnostic candidates, not correctness evidence",
        ],
    }
    (output_root / "snapshot_hand_gate_diagnostic.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    payload = evaluate_training_equivalent_video(
        video=args.video,
        model_path=args.model,
        output_root=args.output_root,
    )
    print(json.dumps(payload["counts"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

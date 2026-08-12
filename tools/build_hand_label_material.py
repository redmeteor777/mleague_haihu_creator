from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.hand_recognition import (  # noqa: E402
    write_hand_extraction_trace,
)
from mleague_haihu_creator.round_observation import (  # noqa: E402
    HandFrameObservation,
    HandShot,
    observe_hand_frame,
    segment_hand_shots,
)
from mleague_haihu_creator.tile_faces import (  # noqa: E402
    VALID_CONCEALED_TILE_COUNTS,
)


LABEL_OBSERVATION_MINIMUM_SCORE = 20.0
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})


@dataclass(frozen=True)
class VideoInput:
    video_key: str
    relative_frame_dir: Path
    sampling_method: str
    group_uniform_frames: bool


VIDEO_INPUTS = (
    VideoInput(
        "east1_full_sample",
        Path("tmp/full_sample/keyframes"),
        "irregular_keyframe",
        False,
    ),
    VideoInput("v1", Path("tmp/hand001_diagnostic/extra_frames/v1"), "uniform_1fps", True),
    VideoInput("v2", Path("tmp/hand001_diagnostic/extra_frames/v2"), "uniform_1fps", True),
    VideoInput(
        "kakan",
        Path("tmp/hand001_diagnostic/extra_frames/kakan"),
        "uniform_1fps",
        True,
    ),
    VideoInput(
        "daiminkan",
        Path("tmp/hand001_diagnostic/extra_frames/daiminkan"),
        "uniform_1fps",
        True,
    ),
    VideoInput(
        "ankan",
        Path("tmp/hand001_diagnostic/extra_frames/ankan"),
        "uniform_1fps",
        True,
    ),
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _frame_paths(directory: Path) -> tuple[Path, ...]:
    if not directory.is_dir():
        raise FileNotFoundError(f"frame directory does not exist: {directory}")
    return tuple(
        path
        for path in sorted(directory.iterdir(), key=lambda value: value.name)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _shot_directory(output_dir: Path, observation_ref: str) -> Path:
    safe_ref = re.sub(r"[^0-9A-Za-z_.-]+", "_", observation_ref)
    return output_dir / safe_ref


def _write_label_material(
    *,
    output_root: Path,
    video_key: str,
    observation_ref: str,
    frame_paths: Iterable[Path],
    sampling_method: str,
) -> Path:
    paths = tuple(frame_paths)
    video_output = output_root / video_key
    write_hand_extraction_trace(
        observation_ref=observation_ref,
        frame_paths=paths,
        expected_tile_counts=VALID_CONCEALED_TILE_COUNTS,
        output_dir=video_output,
    )
    shot_dir = _shot_directory(video_output, observation_ref)
    label_path = shot_dir / "label.json"
    _write_json(
        label_path,
        {
            "observationRef": observation_ref,
            "videoKey": video_key,
            "sourceFrames": [str(path) for path in paths],
            "sourceSamplingMethod": sampling_method,
            "visibleTileCount": None,
            "positionTiles": None,
            "splitValid": None,
        },
    )
    return label_path


def _observe_frames(paths: tuple[Path, ...]) -> tuple[list[HandFrameObservation], int]:
    observations: list[HandFrameObservation] = []
    for index, path in enumerate(paths):
        observation = observe_hand_frame(
            path,
            frame_index=index,
            timestamp_seconds=float(index),
            minimum_score=LABEL_OBSERVATION_MINIMUM_SCORE,
        )
        if observation is not None:
            observations.append(observation)
    return observations, len(paths) - len(observations)


def _write_keyframe_material(
    *,
    item: VideoInput,
    paths: tuple[Path, ...],
    output_root: Path,
) -> tuple[int, int]:
    observations, rejected = _observe_frames(paths)
    for number, observation in enumerate(observations, start=1):
        observation_ref = f"{item.video_key}_keyframe-{number:04d}"
        _write_label_material(
            output_root=output_root,
            video_key=item.video_key,
            observation_ref=observation_ref,
            frame_paths=(observation.image_path,),
            sampling_method=item.sampling_method,
        )
    return len(observations), rejected


def _write_uniform_material(
    *,
    item: VideoInput,
    paths: tuple[Path, ...],
    output_root: Path,
) -> tuple[int, int]:
    observations, rejected = _observe_frames(paths)
    shots: list[HandShot] = segment_hand_shots(observations)
    for number, shot in enumerate(shots, start=1):
        observation_ref = f"{item.video_key}_hand-shot-{number:04d}"
        _write_label_material(
            output_root=output_root,
            video_key=item.video_key,
            observation_ref=observation_ref,
            frame_paths=(value.image_path for value in shot.recognition_frames),
            sampling_method=item.sampling_method,
        )
    return len(shots), rejected


def build_hand_label_material(
    *,
    repository_root: Path = REPOSITORY_ROOT,
    output_root: Path | None = None,
) -> dict[str, object]:
    output = output_root or repository_root / "tmp/hand_label_material"
    per_video: dict[str, dict[str, int]] = {}
    total_shots = 0
    for item in VIDEO_INPUTS:
        paths = _frame_paths(repository_root / item.relative_frame_dir)
        if item.group_uniform_frames:
            shot_count, rejected = _write_uniform_material(
                item=item,
                paths=paths,
                output_root=output,
            )
        else:
            shot_count, rejected = _write_keyframe_material(
                item=item,
                paths=paths,
                output_root=output,
            )
        per_video[item.video_key] = {
            "framesScanned": len(paths),
            "framesRejectedByScoreGate": rejected,
            "shotCount": shot_count,
        }
        total_shots += shot_count

    label_count = sum(1 for _ in output.glob("*/*/label.json"))
    summary: dict[str, object] = {
        "perVideo": per_video,
        "totalShotCount": total_shots,
        "totalLabelFileCount": label_count,
    }
    _write_json(output / "summary.json", summary)
    if label_count != total_shots:
        raise RuntimeError(
            "label file count does not match generated shot count: "
            f"{label_count} != {total_shots}"
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    summary = build_hand_label_material(
        repository_root=args.repository_root.resolve(),
        output_root=args.output_root.resolve() if args.output_root else None,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
BAND_TO_POSSIBLE_COUNTS: dict[str, tuple[int, ...]] = {
    "count_13_14": (13, 14),
    "count_10_11": (10, 11),
    "count_7_8": (7, 8),
    "count_4_5": (4, 5),
    "count_1_2": (1, 2),
    "not_a_hand": (),
    "skip_ambiguous": (),
}


@dataclass(frozen=True)
class BandTruthRecord:
    observation_ref: str
    band: str
    possible_visible_tile_counts: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "observationRef": self.observation_ref,
            "band": self.band,
            "possibleVisibleTileCounts": list(self.possible_visible_tile_counts),
        }


def _band_images(directory: Path) -> tuple[Path, ...]:
    if not directory.is_dir():
        raise FileNotFoundError(f"required band directory does not exist: {directory}")
    return tuple(
        path
        for path in sorted(directory.iterdir(), key=lambda value: value.name)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def collect_band_truth_records(sort_root: Path) -> list[BandTruthRecord]:
    records_by_ref: dict[str, BandTruthRecord] = {}
    source_by_ref: dict[str, Path] = {}
    for band, possible_counts in BAND_TO_POSSIBLE_COUNTS.items():
        for image_path in _band_images(sort_root / band):
            observation_ref = image_path.stem
            previous = source_by_ref.get(observation_ref)
            if previous is not None:
                raise ValueError(
                    "observationRef exists in multiple fixed label folders: "
                    f"{observation_ref!r}: {previous} and {image_path}"
                )
            source_by_ref[observation_ref] = image_path
            records_by_ref[observation_ref] = BandTruthRecord(
                observation_ref=observation_ref,
                band=band,
                possible_visible_tile_counts=possible_counts,
            )
    return [records_by_ref[key] for key in sorted(records_by_ref)]


def convert_hand_labels_to_band_truth(
    *,
    sort_root: Path,
    output_path: Path,
) -> dict[str, object]:
    records = collect_band_truth_records(sort_root)
    artifact: dict[str, object] = {
        "schemaVersion": 1,
        "manualLabelsUsed": True,
        "productionInputEligible": False,
        "note": (
            "枚数帯までの人手ラベル。正確な枚数（例: 13か14か）は未確定であり、"
            "visibleTileCountとしてそのまま使用できない。"
        ),
        "records": [record.to_dict() for record in records],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(artifact, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(output_path)
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sort-root",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/hand_label_material/sort_by_count",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/hand_label_material/hand_label_band_truth.json",
    )
    args = parser.parse_args()
    artifact = convert_hand_labels_to_band_truth(
        sort_root=args.sort_root.resolve(),
        output_path=args.output.resolve(),
    )
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "recordCount": len(artifact["records"]),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

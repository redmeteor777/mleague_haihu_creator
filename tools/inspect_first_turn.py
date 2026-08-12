from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from mleague_haihu_creator.action_tracking import (
    predict_oriented_tile,
    rank_removed_slots,
)
from mleague_haihu_creator.review import ReviewImage, ReviewItem
from mleague_haihu_creator.tile_classifier import TileEmbeddingClassifier
from mleague_haihu_creator.tile_faces import HandRowGeometry, rectify_hand_row


def _quad(value: str) -> np.ndarray:
    numbers = [float(item) for item in value.split(",")]
    if len(numbers) != 8:
        raise argparse.ArgumentTypeError("quad needs eight comma-separated numbers")
    return np.asarray(numbers, dtype=np.float32).reshape(4, 2)


def _warp(rgb: np.ndarray, source: np.ndarray) -> np.ndarray:
    width, height = 80, 120
    target = np.asarray(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    return cv2.warpPerspective(
        rgb, cv2.getPerspectiveTransform(source, target), (width, height)
    )


def _predictions(values: object) -> list[dict[str, object]]:
    return [
        {
            "tileCode": value.code,
            "score": round(value.score, 6),
            "quarterTurns": value.quarter_turns,
        }
        for value in values
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--draw-frame", type=Path, required=True)
    parser.add_argument("--draw-quad", type=_quad, required=True)
    parser.add_argument("--draw-review-quad", type=_quad)
    parser.add_argument("--river-frame", type=Path, required=True)
    parser.add_argument("--river-quad", type=_quad, required=True)
    parser.add_argument("--row-predictions", type=Path, required=True)
    parser.add_argument("--geometry-index", type=int, default=0)
    parser.add_argument("--templates", type=Path, required=True)
    parser.add_argument("--draw-range", nargs=2, type=float, required=True)
    parser.add_argument("--draw-evidence-timestamp", type=float, required=True)
    parser.add_argument("--discard-range", nargs=2, type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    row_payload = json.loads(args.row_predictions.read_text(encoding="utf-8"))
    corners = row_payload["geometries"][args.geometry_index]["corners"]
    geometry = HandRowGeometry(tuple(tuple(value) for value in corners), 1.0, 1.0)

    with Image.open(args.before) as image:
        before = np.asarray(image.convert("RGB"))
    with Image.open(args.after) as image:
        after = np.asarray(image.convert("RGB"))
    before_row = rectify_hand_row(before, geometry)
    after_row = rectify_hand_row(after, geometry)
    removed = rank_removed_slots(before_row, after_row, count=13)
    removed_position = removed[0].position
    prior_candidates = row_payload["tiles"][removed_position - 1]["candidates"]

    classifier = TileEmbeddingClassifier(args.templates)
    with Image.open(args.draw_frame) as image:
        draw_rgb = np.asarray(image.convert("RGB"))
    with Image.open(args.river_frame) as image:
        river_rgb = np.asarray(image.convert("RGB"))
    draw_crop = _warp(draw_rgb, args.draw_quad)
    draw_predictions = predict_oriented_tile(
        draw_crop, classifier, limit=5, quarter_turns=(0,)
    )
    river_predictions = predict_oriented_tile(
        _warp(river_rgb, args.river_quad), classifier, limit=5
    )

    prior_top = int(prior_candidates[0]["tileCode"])
    river_codes = {value.code for value in river_predictions}
    gap_ratio = removed[0].exposed_table_fraction / max(
        removed[1].exposed_table_fraction, 1e-6
    )
    draw_margin = (
        draw_predictions[1].score - draw_predictions[0].score
        if len(draw_predictions) >= 2
        else 0.0
    )
    draw_event_id = "event-east1-dealer-draw-001"
    discard_event_id = "event-east1-dealer-discard-001"
    draw_status = "confirmed" if draw_margin >= 0.03 else "needs_review"
    review_items: list[dict[str, object]] = []
    if draw_status == "needs_review":
        review_dir = args.output.parent / "review"
        review_dir.mkdir(parents=True, exist_ok=True)
        review_crop = review_dir / "first-draw-tile.jpg"
        review_quad = (
            args.draw_review_quad
            if args.draw_review_quad is not None
            else args.draw_quad
        )
        Image.fromarray(_warp(draw_rgb, review_quad)).save(review_crop, quality=95)
        left = int(np.floor(review_quad[:, 0].min()))
        top = int(np.floor(review_quad[:, 1].min()))
        right = int(np.ceil(review_quad[:, 0].max()))
        bottom = int(np.ceil(review_quad[:, 1].max()))
        review_items.append(
            ReviewItem(
                review_id="review-east1-dealer-draw-001",
                target_ref=f"{draw_event_id}.tile",
                reason_code="ambiguous_tile_classification",
                question="石井一馬の東1局第一ツモはどの牌か",
                checklist=(
                    "手牌列ではなく、右端に離して置かれた独立牌を確認する",
                    "緑色の字形が發であるかを確認する",
                    "手や反射で字形が欠けていないかを元フレームでも確認する",
                ),
                candidates=tuple(_predictions(draw_predictions)),
                images=(
                    ReviewImage(
                        image_id="east1-dealer-draw-context",
                        path=str(args.draw_frame.resolve()),
                        role="context",
                        timestamp_seconds=args.draw_evidence_timestamp,
                        roi_pixels=(left, top, right, bottom),
                    ),
                    ReviewImage(
                        image_id="east1-dealer-draw-crop",
                        path=str(review_crop.resolve()),
                        role="crop",
                        timestamp_seconds=args.draw_evidence_timestamp,
                    ),
                ),
            ).to_dict()
        )

    payload = {
        "schemaVersion": 1,
        "artifactType": "video_only_first_turn_observation",
        "productionInputEligible": True,
        "events": [
            {
                "eventId": draw_event_id,
                "type": "draw",
                "tileCandidates": _predictions(draw_predictions),
                "timestampRange": args.draw_range,
                "verification": {
                    "status": draw_status,
                    "reviewItemId": (
                        "review-east1-dealer-draw-001"
                        if draw_status == "needs_review"
                        else None
                    ),
                    "evidence": [str(args.draw_frame.resolve())],
                    "reason": (
                        "separate drawn tile is stable and face-up; automatic "
                        "classification requires a 0.03 top-candidate margin"
                    ),
                    "topCandidateMargin": round(draw_margin, 6),
                },
            },
            {
                "eventId": discard_event_id,
                "type": "discard",
                "tileCandidates": prior_candidates,
                "removedPosition": removed_position,
                "timestampRange": args.discard_range,
                "verification": {
                    "status": (
                        "confirmed"
                        if gap_ratio >= 2.0 and prior_top in river_codes
                        else "needs_review"
                    ),
                    "evidence": [
                        str(args.before.resolve()),
                        str(args.after.resolve()),
                        str(args.river_frame.resolve()),
                    ],
                    "reason": (
                        "standing-hand slot exposes felt and its prior top candidate "
                        "also appears among river-tile candidates"
                    ),
                    "gapScoreRatio": round(gap_ratio, 4),
                    "riverTileCandidates": _predictions(river_predictions),
                },
            },
        ],
        "removedSlotCandidates": [
            {
                "position": value.position,
                "exposedTableFraction": round(value.exposed_table_fraction, 6),
            }
            for value in removed[:5]
        ],
        "modelVersions": {"tileClassifier": classifier.__class__.__name__},
        "reviewItems": review_items,
        "referenceRawUsed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

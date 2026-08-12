from __future__ import annotations

from mleague_haihu_creator.review import ReviewImage, ReviewItem


def test_review_item_serializes_review_instructions_and_images() -> None:
    item = ReviewItem(
        review_id="review-1",
        target_ref="event-1.tile",
        reason_code="ambiguous_tile_classification",
        question="第一ツモはどの牌か",
        checklist=("独立したツモ牌を見る", "前後フレームで字形を確認する"),
        candidates=({"tileCode": 46}, {"tileCode": 31}),
        images=(
            ReviewImage(
                image_id="image-1",
                path="crops/draw.jpg",
                role="crop",
                timestamp_seconds=202.2,
                roi_pixels=(1425, 335, 1530, 505),
            ),
        ),
    )

    value = item.to_dict()

    assert value["status"] == "open"
    assert value["targetRef"] == "event-1.tile"
    assert value["checklist"][0] == "独立したツモ牌を見る"
    assert value["images"][0]["roiPixels"] == [1425, 335, 1530, 505]
    assert value["resolution"] is None

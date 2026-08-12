from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


ReviewImageRole = Literal["context", "crop", "before", "after"]
ReviewStatus = Literal["open", "resolved", "dismissed"]


@dataclass(frozen=True)
class ReviewImage:
    image_id: str
    path: str
    role: ReviewImageRole
    timestamp_seconds: float | None = None
    roi_pixels: tuple[int, int, int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "imageId": self.image_id,
            "path": self.path,
            "role": self.role,
        }
        if self.timestamp_seconds is not None:
            value["timestampSeconds"] = self.timestamp_seconds
        if self.roi_pixels is not None:
            value["roiPixels"] = list(self.roi_pixels)
        return value


@dataclass(frozen=True)
class ReviewItem:
    review_id: str
    target_ref: str
    reason_code: str
    question: str
    checklist: tuple[str, ...]
    candidates: tuple[dict[str, Any], ...]
    images: tuple[ReviewImage, ...]
    status: ReviewStatus = "open"

    def to_dict(self) -> dict[str, Any]:
        return {
            "reviewId": self.review_id,
            "status": self.status,
            "targetRef": self.target_ref,
            "reasonCode": self.reason_code,
            "question": self.question,
            "checklist": list(self.checklist),
            "candidates": [dict(value) for value in self.candidates],
            "images": [value.to_dict() for value in self.images],
            "resolution": None,
        }

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ScheduleCard:
    source_key: str
    game_date: date
    ordinal: int
    teams: tuple[str, str, str, str]
    source_url: str
    fetched_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sourceKey": self.source_key,
            "date": self.game_date.isoformat(),
            "ordinal": self.ordinal,
            "teams": list(self.teams),
            "sourceUrl": self.source_url,
            "fetchedAt": self.fetched_at,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ScheduleCard":
        return cls(
            source_key=value.get("sourceKey", value.get("source_key")),
            game_date=date.fromisoformat(value.get("date", value.get("game_date"))),
            ordinal=int(value["ordinal"]),
            teams=tuple(value["teams"]),  # type: ignore[arg-type]
            source_url=value.get("sourceUrl", value.get("source_url")),
            fetched_at=value.get("fetchedAt", value.get("fetched_at")),
        )


@dataclass(frozen=True)
class GameIdentity:
    game_id: str
    season: str
    series: str
    series_id: str
    game_date: date
    schedule_ordinal: int
    match_number: int
    teams: tuple[str, str, str, str]
    schedule_source_key: str
    schedule_source_url: str
    schedule_fetched_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "gameId": self.game_id,
            "season": self.season,
            "series": self.series,
            "seriesId": self.series_id,
            "date": self.game_date.isoformat(),
            "scheduleOrdinal": self.schedule_ordinal,
            "matchNumber": self.match_number,
            "teams": list(self.teams),
            "scheduleSourceKey": self.schedule_source_key,
            "scheduleSourceUrl": self.schedule_source_url,
            "scheduleFetchedAt": self.schedule_fetched_at,
        }


@dataclass(frozen=True)
class VideoSource:
    path: Path
    sha256: str
    size_bytes: int
    duration_seconds: float
    width: int
    height: int
    frame_rate: float | None
    frame_rate_raw: str | None
    time_base: str | None
    codec_name: str | None
    format_name: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path.resolve()),
            "sha256": self.sha256,
            "sizeBytes": self.size_bytes,
            "durationSeconds": self.duration_seconds,
            "width": self.width,
            "height": self.height,
            "frameRate": self.frame_rate,
            "frameRateRaw": self.frame_rate_raw,
            "timeBase": self.time_base,
            "codecName": self.codec_name,
            "formatName": self.format_name,
        }

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
import re
from pathlib import Path
import time
from typing import Iterable

from bs4 import BeautifulSoup
import cv2
import requests
from rapidocr_onnxruntime import RapidOCR


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".ts", ".avi", ".webm"}
MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


@dataclass(frozen=True)
class VideoEvidence:
    path: Path
    game_date: date
    match_number: int
    overlay_votes: int
    sampled_frames: int
    ocr_tokens: tuple[str, ...]


@dataclass(frozen=True)
class OfficialMatch:
    source_key: str
    game_date: date
    schedule_ordinal: int
    match_number: int
    teams: tuple[str, ...]
    players: tuple[str, ...]
    official_game_id: str | None


def _normalize(value: str) -> str:
    return re.sub(r"[^0-9a-zA-Z一-龥ぁ-んァ-ヶー]", "", value).lower()


def _similarity(left: str, right: str) -> float:
    left_normalized = _normalize(left)
    right_normalized = _normalize(right)
    if not left_normalized or not right_normalized:
        return 0.0
    if left_normalized in right_normalized or right_normalized in left_normalized:
        shorter = min(len(left_normalized), len(right_normalized))
        longer = max(len(left_normalized), len(right_normalized))
        return shorter / longer
    return SequenceMatcher(None, left_normalized, right_normalized).ratio()


def _ocr(engine: RapidOCR, image) -> list[tuple[str, float]]:
    result, _ = engine(image)
    if not result:
        return []
    return [(str(item[1]), float(item[2])) for item in result]


def _parse_overlay(items: Iterable[tuple[str, float]]) -> tuple[int, int, int] | None:
    confident = [text for text, score in items if score >= 0.70]
    joined = " ".join(confident)
    date_match = re.search(
        r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
        r"\.?\s*([0-9]{1,2})\b",
        joined,
        flags=re.IGNORECASE,
    )
    match_match = re.search(r"#\s*([12])\b", joined)
    if date_match is None or match_match is None:
        return None
    month = MONTHS[date_match.group(1).lower()]
    day = int(date_match.group(2))
    return month, day, int(match_match.group(1))


def inspect_video(engine: RapidOCR, path: Path) -> VideoEvidence:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or frames <= 0:
            raise RuntimeError(f"duration metadata unavailable: {path}")
        duration = frames / fps
        sample_count = min(15, max(7, round(duration / 180.0)))
        start = min(120.0, duration * 0.10)
        end = max(start, duration - 60.0)
        preferred = (0.50, 0.25, 0.75, 0.15, 0.85)
        evenly_spaced = tuple(
            index / max(sample_count - 1, 1) for index in range(sample_count)
        )
        timestamps = []
        for fraction in (*preferred, *evenly_spaced):
            timestamp = start + (end - start) * fraction
            if all(abs(timestamp - old) >= 1.0 for old in timestamps):
                timestamps.append(timestamp)
        overlay_values: list[tuple[int, int, int]] = []
        recognized_frames: list[tuple[tuple[int, int, int], object]] = []
        sampled = 0
        for timestamp in timestamps:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            sampled += 1
            height, width = frame.shape[:2]
            overlay = frame[0 : round(height * 0.20), round(width * 0.70) : width]
            overlay_value = _parse_overlay(_ocr(engine, overlay))
            if overlay_value is None:
                windowed_overlay = frame[
                    round(height * 0.16) : round(height * 0.38),
                    round(width * 0.52) : round(width * 0.82),
                ]
                windowed_overlay = cv2.resize(
                    windowed_overlay,
                    None,
                    fx=3.0,
                    fy=3.0,
                    interpolation=cv2.INTER_CUBIC,
                )
                overlay_value = _parse_overlay(_ocr(engine, windowed_overlay))
            if overlay_value is not None:
                overlay_values.append(overlay_value)
                recognized_frames.append((overlay_value, frame))
                if Counter(overlay_values).most_common(1)[0][1] >= 2:
                    break
        if not overlay_values:
            raise RuntimeError(f"date/match overlay was not recognized: {path.name}")
        counts = Counter(overlay_values)
        (month, day, match_number), votes = counts.most_common(1)[0]
        if votes < 2:
            raise RuntimeError(
                f"date/match overlay lacks repeated confirmation: "
                f"{path.name}: {counts}"
            )
        if len(counts) > 1 and counts.most_common(2)[0][1] == counts.most_common(2)[1][1]:
            raise RuntimeError(f"date/match overlay is tied: {path.name}: {counts}")
        winning_value = (month, day, match_number)
        tokens: list[str] = []
        for _, frame in [
            value for value in recognized_frames if value[0] == winning_value
        ][:2]:
            height = frame.shape[0]
            lower = frame[round(height * 0.70) : height, :]
            tokens.extend(
                text
                for text, score in _ocr(engine, lower)
                if score >= 0.70 and len(_normalize(text)) >= 2
            )
        year = 2025 if month >= 9 else 2026
        return VideoEvidence(
            path=path,
            game_date=date(year, month, day),
            match_number=match_number,
            overlay_votes=votes,
            sampled_frames=sampled,
            ocr_tokens=tuple(tokens),
        )
    finally:
        capture.release()


def fetch_official_matches(year: int, month: int) -> list[OfficialMatch]:
    url = f"https://m-league.jp/games/?mly={year}&mlm={month}"
    response = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "mleague-haihu-creator/0.1 (local catalog builder)"},
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    matches: list[OfficialMatch] = []
    for card in soup.select("li.p-gamesSchedule2__list[data-target]"):
        source_key = str(card.get("data-target") or "")
        key_match = re.fullmatch(r"key([0-9]{8})-([0-9]+)", source_key)
        if key_match is None:
            continue
        key_date = date.fromisoformat(
            f"{key_match.group(1)[:4]}-{key_match.group(1)[4:6]}-"
            f"{key_match.group(1)[6:]}"
        )
        if (key_date.year, key_date.month) != (year, month):
            continue
        teams = tuple(
            dict.fromkeys(
                str(image.get("alt")).strip()
                for image in card.select("img[alt]")
                if str(image.get("alt") or "").strip()
            )
        )
        modal = soup.select_one(f"#js-modal-{source_key}")
        if modal is None:
            raise RuntimeError(f"official result modal not found: {source_key}")
        for column_index, column in enumerate(
            modal.select(".p-gamesResult__column"), start=1
        ):
            number_text = column.select_one(".p-gamesResult__number")
            number_match = re.search(
                r"第\s*([12])\s*回戦",
                number_text.get_text(" ", strip=True) if number_text else "",
            )
            match_number = int(number_match.group(1)) if number_match else column_index
            players = tuple(
                value.get_text(" ", strip=True)
                for value in column.select(".p-gamesResult__name")
                if value.get_text(" ", strip=True)
            )
            form = column.select_one("form[data-game-id]")
            official_game_id = str(form.get("data-game-id")) if form else None
            if len(teams) != 4 or len(players) != 4:
                raise RuntimeError(
                    f"official match is incomplete: {source_key} match {match_number}: "
                    f"teams={teams}, players={players}"
                )
            matches.append(
                OfficialMatch(
                    source_key=source_key,
                    game_date=key_date,
                    schedule_ordinal=int(key_match.group(2)),
                    match_number=match_number,
                    teams=teams,
                    players=players,
                    official_game_id=official_game_id,
                )
            )
    if not matches:
        raise RuntimeError(f"no official matches parsed from {url}")
    return matches


def _candidate_score(evidence: VideoEvidence, match: OfficialMatch) -> float:
    expected = (*match.teams, *match.players)
    return sum(
        max((_similarity(value, token) for token in evidence.ocr_tokens), default=0.0)
        for value in expected
    )


def resolve_match(
    evidence: VideoEvidence, official_matches: Iterable[OfficialMatch]
) -> tuple[OfficialMatch, float, float | None]:
    candidates = [
        match
        for match in official_matches
        if match.game_date == evidence.game_date
        and match.match_number == evidence.match_number
    ]
    if not candidates:
        raise RuntimeError(
            f"official match not found: {evidence.path.name}: "
            f"{evidence.game_date} #{evidence.match_number}"
        )
    scored = sorted(
        ((_candidate_score(evidence, match), match) for match in candidates),
        key=lambda value: value[0],
        reverse=True,
    )
    best_score, best = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else None
    if len(scored) > 1 and (
        best_score < 2.0
        or second_score is None
        or best_score - second_score < 0.5
    ):
        raise RuntimeError(
            f"dual-table match is not uniquely identified: {evidence.path.name}: "
            f"{[(round(score, 3), match.source_key) for score, match in scored]}"
        )
    return best, best_score, second_score


def write_catalog(
    video_dir: Path,
    output: Path,
    *,
    include_names: set[str] | None = None,
) -> None:
    discovered = sorted(
        value
        for value in video_dir.iterdir()
        if value.is_file()
        and value.suffix.lower() in VIDEO_EXTENSIONS
        and (include_names is None or value.name in include_names)
    )
    first_snapshot = {
        value: (value.stat().st_size, value.stat().st_mtime_ns)
        for value in discovered
    }
    time.sleep(5.0)
    now = time.time()
    videos: list[Path] = []
    ignored_active: list[Path] = []
    for value in discovered:
        current = (value.stat().st_size, value.stat().st_mtime_ns)
        unchanged = current == first_snapshot[value]
        old_enough = now - value.stat().st_mtime >= 60.0
        if unchanged and old_enough:
            videos.append(value)
        else:
            ignored_active.append(value)
    for value in ignored_active:
        print(f"ignored active or unstable video: {value.name}", flush=True)
    if not videos:
        raise RuntimeError(f"no videos found: {video_dir}")
    engine = RapidOCR()
    evidence = []
    for index, video in enumerate(videos, start=1):
        value = inspect_video(engine, video)
        evidence.append(value)
        print(
            f"[{index}/{len(videos)}] {video.name}: "
            f"{value.game_date} #{value.match_number} "
            f"({value.overlay_votes}/{value.sampled_frames} overlay votes)",
            flush=True,
        )
    official_by_month: dict[tuple[int, int], list[OfficialMatch]] = {}
    rows = []
    seen_game_ids: set[str] = set()
    for value in evidence:
        month_key = (value.game_date.year, value.game_date.month)
        if month_key not in official_by_month:
            official_by_month[month_key] = fetch_official_matches(*month_key)
        official, score, second_score = resolve_match(
            value, official_by_month[month_key]
        )
        game_id = (
            f"ML_2025-26_{official.game_date:%Y%m%d}_"
            f"{official.schedule_ordinal:02d}_{official.match_number:02d}"
        )
        if game_id in seen_game_ids:
            raise RuntimeError(f"duplicate game id: {game_id}")
        seen_game_ids.add(game_id)
        rows.append(
            {
                "game_id": game_id,
                "video_filename": value.path.name,
                "match_date": official.game_date.isoformat(),
                "match_number": official.match_number,
                "schedule_ordinal": official.schedule_ordinal,
                "schedule_source_key": official.source_key,
                "teams": "|".join(official.teams),
                "players": "|".join(official.players),
                "season_stage": "regular",
                "dataset_split": "train",
                "training_data_generated": "false",
                "official_game_id": official.official_game_id or "",
                "overlay_votes": value.overlay_votes,
                "sampled_frames": value.sampled_frames,
                "match_evidence_score": f"{score:.3f}",
                "second_candidate_score": (
                    "" if second_score is None else f"{second_score:.3f}"
                ),
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows: {output}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--include-name",
        action="append",
        help="process only this exact filename; repeat for multiple videos",
    )
    args = parser.parse_args()
    write_catalog(
        args.video_dir,
        args.output,
        include_names=set(args.include_name) if args.include_name else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

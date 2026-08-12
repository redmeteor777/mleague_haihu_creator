from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Mapping

from .game_export import (
    ExportGame,
    ExportPlayer,
    ExportRound,
    write_game_exports,
)
from .raw_encoding import RawAction, RawRoundInput
from .result_observation import ResolvedRoundResult
from .round_state import PointPenalty, RoundAttempts, RoundResult


def _resolved_result(value: Mapping[str, Any]) -> ResolvedRoundResult:
    score_delta = value.get("scoreDelta")
    scores_after = value.get("scoresAfter")
    return ResolvedRoundResult(
        status=value["status"],
        result_type=value["resultType"],
        winner=value.get("winner"),
        target=value.get("target"),
        score_delta=tuple(score_delta) if score_delta is not None else None,
        scores_after=tuple(scores_after) if scores_after is not None else None,
        detail_text=value.get("detailText"),
        reasons=tuple(value.get("reasons", [])),
        evidence_refs=tuple(value.get("evidenceRefs", [])),
    )


def _raw_actions(events: list[Mapping[str, Any]]) -> tuple[RawAction, ...]:
    actions: list[RawAction] = []
    last_draw: dict[int, int] = {}
    for event in events:
        kind = str(event["type"])
        actor = int(event["actor"])
        tile_value = event.get("tile")
        tile = int(tile_value) if tile_value is not None else None
        target_value = event.get("target")
        target = int(target_value) if target_value is not None else None
        tsumogiri = kind == "discard" and tile is not None and last_draw.get(actor) == tile
        actions.append(
            RawAction(
                kind=kind,  # type: ignore[arg-type]
                actor=actor,
                tile=tile,
                target=target,
                consumed=tuple(int(value) for value in event.get("consumed", [])),
                tsumogiri=tsumogiri,
            )
        )
        if kind == "draw" and tile is not None:
            last_draw[actor] = tile
        elif kind == "discard":
            last_draw.pop(actor, None)
        elif kind in {"chi", "pon", "daiminkan"}:
            last_draw.pop(actor, None)
    return tuple(actions)


def export_reconstructed_game(
    *,
    spec: Mapping[str, Any],
    reconstructed: Mapping[str, Any],
    validation: Mapping[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    if not validation.get("rawEligible"):
        raise ValueError("validation has not opened the raw output gate")
    if spec["gameId"] != reconstructed.get("gameId"):
        raise ValueError("spec and reconstructed gameId do not match")
    players_raw = spec.get("players")
    if not isinstance(players_raw, list) or len(players_raw) != 4:
        raise ValueError("export spec requires four final player records")
    players = tuple(
        ExportPlayer(
            name=str(value["name"]),
            team=str(value["team"]),
            point=float(value["point"]),
            rank=int(value["rank"]),
        )
        for value in players_raw
    )
    spec_rounds = {str(value["roundId"]): value for value in spec["rounds"]}
    reconstructed_rounds = reconstructed.get("rounds", [])
    if set(spec_rounds) != {
        str(value["roundId"]) for value in reconstructed_rounds
    }:
        raise ValueError("spec and reconstructed round sets do not match")

    exports: list[ExportRound] = []
    attempts: list[RoundAttempts] = []
    for value in reconstructed_rounds:
        round_id = str(value["roundId"])
        metadata = spec_rounds[round_id]
        result_raw = value.get("result")
        if not isinstance(result_raw, Mapping):
            raise ValueError(f"round {round_id} has no resolved result")
        result = _resolved_result(result_raw)
        dora = metadata.get("doraIndicators")
        if not isinstance(dora, list) or not dora:
            raise ValueError(f"round {round_id} requires doraIndicators")
        scores = metadata.get("scoresBefore")
        if not isinstance(scores, list) or len(scores) != 4:
            raise ValueError(f"round {round_id} requires four scoresBefore values")
        kyotaku = metadata.get("kyotaku")
        if kyotaku is None:
            raise ValueError(f"round {round_id} requires kyotaku")
        raw = RawRoundInput(
            round_id=round_id,
            kyotaku=int(kyotaku),
            scores=tuple(int(score) for score in scores),  # type: ignore[arg-type]
            dora_indicators=tuple(int(tile) for tile in dora),
            ura_indicators=tuple(int(tile) for tile in metadata.get("uraIndicators", [])),
            initial_hands=tuple(
                tuple(int(tile) for tile in hand)
                for hand in value["initialHands"]
            ),  # type: ignore[arg-type]
            actions=_raw_actions(value.get("events", [])),
            result=result,
        )
        attempt_id = str(metadata.get("roundAttemptId", f"{round_id}@0"))
        exports.append(ExportRound(raw, attempt_id, value.get("status", "inferred")))
        wind, rest = round_id.split("z", 1)
        number, honba_text = rest.split("-", 1)
        dealer = ((int(wind) - 1) * 4 + int(number) - 1) % 4
        group = RoundAttempts(round_id=round_id, dealer=dealer, honba=int(honba_text))
        for prior in metadata.get("priorAttempts", []):
            if prior.get("resultType") != "chombo":
                raise ValueError(
                    f"round {round_id} prior attempt must end in chombo"
                )
            prior_scores = prior.get("scoresAtStart")
            prior_kyotaku = prior.get("kyotakuAtStart")
            if not isinstance(prior_scores, list) or len(prior_scores) != 4:
                raise ValueError(
                    f"round {round_id} prior attempt requires four scoresAtStart"
                )
            if prior_kyotaku is None:
                raise ValueError(
                    f"round {round_id} prior attempt requires kyotakuAtStart"
                )
            invalid_attempt = group.start(
                scores_at_start=tuple(int(score) for score in prior_scores),  # type: ignore[arg-type]
                kyotaku_at_start=int(prior_kyotaku),
            )
            for event in prior.get("events", []):
                invalid_attempt.append_event(dict(event))
            penalties = tuple(
                PointPenalty(
                    player=int(penalty["player"]),
                    base_points=float(penalty["basePoints"]),
                    reason=str(penalty["reason"]),
                    multiplier=int(penalty.get("multiplier", 1)),
                    source=str(penalty.get("source", "chombo")),
                )
                for penalty in prior.get("penalties", [])
            )
            invalid_attempt.finish(
                RoundResult(
                    "chombo",
                    evidence_refs=tuple(prior.get("evidenceRefs", [])),
                ),
                penalties=penalties,
            )
        attempt = group.start(
            scores_at_start=raw.scores,
            kyotaku_at_start=raw.kyotaku,
        )
        for event in value.get("events", []):
            attempt.append_event(dict(event))
        attempt.finish(
            RoundResult(
                result.result_type,  # type: ignore[arg-type]
                evidence_refs=result.evidence_refs,
            )
        )
        if attempt.attempt_id != attempt_id:
            raise ValueError(
                f"round {round_id} attempt history is missing {attempt_id}"
            )
        attempts.append(group)

    game = ExportGame(
        game_id=str(spec["gameId"]),
        game_date=date.fromisoformat(str(spec["date"])),
        title=str(spec.get("title", "Mリーグ")),
        players=players,  # type: ignore[arg-type]
        rounds=tuple(exports),
    )
    return write_game_exports(
        game,
        output_dir=output_dir,
        round_attempts=attempts,
        candidate=True,
    )

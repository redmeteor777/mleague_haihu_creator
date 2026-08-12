from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping


_RED_NORMALIZATION = {51: 15, 52: 25, 53: 35}
_KINDS = {"chi", "pon", "daiminkan", "ankan", "kakan", "unknown"}


def _normalize_tile(tile: int) -> int:
    return _RED_NORMALIZATION.get(tile, tile)


@dataclass(frozen=True)
class MeldSighting:
    actor_candidates: tuple[int, ...]
    kind_candidates: tuple[str, ...]
    tile_candidates: tuple[tuple[int, ...], ...]
    source_region: str | None = None
    owner_class_candidates: tuple[str, ...] = ()
    target_candidates: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.actor_candidates or any(
            actor not in range(4) for actor in self.actor_candidates
        ):
            raise ValueError("meld actor candidates must be player slots from 0 to 3")
        if not self.kind_candidates or any(
            kind not in _KINDS for kind in self.kind_candidates
        ):
            raise ValueError("unsupported or empty meld kind candidates")
        if not self.tile_candidates or any(
            len(tiles) not in {3, 4} for tiles in self.tile_candidates
        ):
            raise ValueError("meld tile candidates must contain three or four tiles")
        if any(target not in range(4) for target in self.target_candidates):
            raise ValueError("meld target candidates must be player slots from 0 to 3")
        if any(not value for value in self.owner_class_candidates):
            raise ValueError("meld owner class candidates must not contain empty values")

    @property
    def key(self) -> tuple[object, ...]:
        normalized_tiles = tuple(
            sorted(
                tuple(sorted(_normalize_tile(tile) for tile in candidate))
                for candidate in self.tile_candidates
            )
        )
        return (
            tuple(sorted(self.actor_candidates)),
            tuple(sorted(self.kind_candidates)),
            normalized_tiles,
            self.source_region,
            tuple(sorted(self.owner_class_candidates)),
            tuple(sorted(self.target_candidates)),
        )

    def caller_target_candidates(self) -> tuple[tuple[int, int, str], ...]:
        """Return unresolved (caller, discard owner, kind) hypotheses.

        This deliberately does not use the four-copy tile constraint to choose
        a caller.  That constraint is only sound after hand/discard recognition
        has established which physical copies are where.
        """
        allowed_targets = (
            set(self.target_candidates) if self.target_candidates else set(range(4))
        )
        pairs: set[tuple[int, int, str]] = set()
        for kind in self.kind_candidates:
            if kind == "chi":
                for actor in self.actor_candidates:
                    target = (actor - 1) % 4
                    if target in allowed_targets:
                        pairs.add((actor, target, kind))
            elif kind in {"pon", "daiminkan"}:
                for actor in self.actor_candidates:
                    for target in allowed_targets:
                        if actor != target:
                            pairs.add((actor, target, kind))
        return tuple(sorted(pairs))

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "actorCandidates": list(self.actor_candidates),
            "kindCandidates": list(self.kind_candidates),
            "tileCandidates": [list(tiles) for tiles in self.tile_candidates],
        }
        if self.source_region is not None:
            value["sourceRegion"] = self.source_region
        if self.owner_class_candidates:
            value["ownerClassCandidates"] = list(self.owner_class_candidates)
        if self.target_candidates:
            value["targetCandidates"] = list(self.target_candidates)
        caller_targets = self.caller_target_candidates()
        if caller_targets:
            value["callerTargetCandidates"] = [
                {"actor": actor, "target": target, "kind": kind}
                for actor, target, kind in caller_targets
            ]
        return value


@dataclass(frozen=True)
class InventoryObservation:
    observation_ref: str
    timestamp_seconds: float
    melds: tuple[MeldSighting, ...]

    def __post_init__(self) -> None:
        if not self.observation_ref:
            raise ValueError("inventory observation_ref must not be empty")
        if self.timestamp_seconds < 0:
            raise ValueError("inventory observation timestamp must be non-negative")

    @property
    def key(self) -> tuple[tuple[object, ...], ...]:
        return tuple(sorted((meld.key for meld in self.melds), key=repr))


@dataclass(frozen=True)
class StableInventorySnapshot:
    first_seen_at: float
    last_seen_at: float
    observation_refs: tuple[str, ...]
    melds: tuple[MeldSighting, ...]

    def to_dict(self, index: int) -> dict[str, Any]:
        return {
            "snapshotRef": f"meld-snapshot-{index:04d}",
            "firstSeenAt": round(self.first_seen_at, 6),
            "lastSeenAt": round(self.last_seen_at, 6),
            "sourceObservationRefs": list(self.observation_refs),
            "melds": [meld.to_dict() for meld in self.melds],
        }


def _sighting(value: Mapping[str, Any]) -> MeldSighting:
    return MeldSighting(
        actor_candidates=tuple(sorted(int(actor) for actor in value["actorCandidates"])),
        kind_candidates=tuple(sorted(str(kind) for kind in value["kindCandidates"])),
        tile_candidates=tuple(
            tuple(int(tile) for tile in candidate)
            for candidate in value["tileCandidates"]
        ),
        source_region=(
            None if value.get("sourceRegion") is None else str(value["sourceRegion"])
        ),
        owner_class_candidates=tuple(
            sorted(str(owner) for owner in value.get("ownerClassCandidates", []))
        ),
        target_candidates=tuple(
            sorted(int(target) for target in value.get("targetCandidates", []))
        ),
    )


def _observations(artifact: Mapping[str, Any]) -> tuple[InventoryObservation, ...]:
    values = []
    for index, item in enumerate(artifact.get("observations", [])):
        if not bool(item.get("inventoryObservable", True)):
            continue
        missing = [
            key
            for key in ("observationRef", "timestampSeconds", "melds")
            if key not in item
        ]
        if missing:
            artifact_type = artifact.get("artifactType", "unknown")
            raise ValueError(
                "meld inventory requires classified complete meld snapshots; "
                f"observation {index} from {artifact_type!r} is missing "
                f"{', '.join(missing)}"
            )
        values.append(
            InventoryObservation(
                observation_ref=str(item["observationRef"]),
                timestamp_seconds=float(item["timestampSeconds"]),
                melds=tuple(_sighting(meld) for meld in item.get("melds", [])),
            )
        )
    return tuple(sorted(values, key=lambda value: value.timestamp_seconds))


def _stable_snapshots(
    observations: Iterable[InventoryObservation],
    *,
    minimum_stable_observations: int,
) -> tuple[StableInventorySnapshot, ...]:
    if minimum_stable_observations < 1:
        raise ValueError("minimum_stable_observations must be positive")
    runs: list[list[InventoryObservation]] = []
    for observation in observations:
        if not runs or runs[-1][-1].key != observation.key:
            runs.append([observation])
        else:
            runs[-1].append(observation)
    return tuple(
        StableInventorySnapshot(
            first_seen_at=run[0].timestamp_seconds,
            last_seen_at=run[-1].timestamp_seconds,
            observation_refs=tuple(value.observation_ref for value in run),
            melds=run[-1].melds,
        )
        for run in runs
        if len(run) >= minimum_stable_observations
    )


def _single_tile_identity(meld: MeldSighting) -> int | None:
    identities = {
        _normalize_tile(candidate[0])
        for candidate in meld.tile_candidates
        if len(set(_normalize_tile(tile) for tile in candidate)) == 1
    }
    return next(iter(identities)) if len(identities) == 1 else None


def _is_triplet(meld: MeldSighting) -> bool:
    return "pon" in meld.kind_candidates and all(
        len(candidate) == 3 for candidate in meld.tile_candidates
    )


def _is_quad(meld: MeldSighting) -> bool:
    return bool({"daiminkan", "ankan", "kakan", "unknown"} & set(meld.kind_candidates)) and all(
        len(candidate) == 4 for candidate in meld.tile_candidates
    )


def _actor_overlap(left: MeldSighting, right: MeldSighting) -> bool:
    return bool(set(left.actor_candidates) & set(right.actor_candidates))


def _event(
    *,
    index: int,
    transition: str,
    meld: MeldSighting,
    last_absent_at: float,
    first_seen_at: float,
    source_refs: Iterable[str],
    fine_scan_padding_seconds: float,
) -> dict[str, Any]:
    kinds = ("kakan",) if transition == "upgraded" else meld.kind_candidates
    value = {
        "eventRef": f"meld-event-{index:04d}",
        "transition": transition,
        "lastAbsentAt": round(last_absent_at, 6),
        "firstSeenAt": round(first_seen_at, 6),
        "actorCandidates": list(meld.actor_candidates),
        "kindCandidates": list(kinds),
        "tileCandidates": [list(value) for value in meld.tile_candidates],
        "sourceObservationRefs": list(source_refs),
        "needsFineScan": True,
        "fineScanWindow": {
            "startSeconds": round(
                max(0.0, last_absent_at - fine_scan_padding_seconds), 6
            ),
            "endSeconds": round(first_seen_at + fine_scan_padding_seconds, 6),
        },
        "status": "inferred",
    }
    if meld.owner_class_candidates:
        value["ownerClassCandidates"] = list(meld.owner_class_candidates)
    caller_targets = meld.caller_target_candidates()
    if caller_targets:
        value["callerTargetCandidates"] = [
            {"actor": actor, "target": target, "kind": kind}
            for actor, target, kind in caller_targets
        ]
    return value


def build_meld_inventory(
    observations_artifact: Mapping[str, Any],
    *,
    minimum_stable_observations: int = 2,
    fine_scan_padding_seconds: float = 3.0,
) -> dict[str, Any]:
    """Build a monotone meld inventory before draw/discard reconstruction.

    Input observations describe complete, observable inventory snapshots.  A
    disappearance is retained as a review anomaly and never removes a meld
    from accepted state.  This prevents camera cuts from undoing calls.
    """
    if fine_scan_padding_seconds < 0:
        raise ValueError("fine_scan_padding_seconds must be non-negative")
    observations = _observations(observations_artifact)
    stable = _stable_snapshots(
        observations,
        minimum_stable_observations=minimum_stable_observations,
    )
    accepted: dict[tuple[object, ...], MeldSighting] = {}
    events: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    last_accepted_at = float(observations_artifact.get("roundStartSeconds", 0.0))

    for snapshot in stable:
        current = {meld.key: meld for meld in snapshot.melds}
        missing_keys = set(accepted) - set(current)
        new_keys = set(current) - set(accepted)

        # A pon changing into a same-player, same-tile quad is one kakan event,
        # not a removed pon plus an unrelated added meld.
        for old_key in tuple(missing_keys):
            old = accepted[old_key]
            if not _is_triplet(old):
                continue
            match = next(
                (
                    key
                    for key in new_keys
                    if _is_quad(current[key])
                    and _actor_overlap(old, current[key])
                    and _single_tile_identity(old) is not None
                    and _single_tile_identity(old) == _single_tile_identity(current[key])
                ),
                None,
            )
            if match is None:
                continue
            upgraded = current[match]
            events.append(
                _event(
                    index=len(events) + 1,
                    transition="upgraded",
                    meld=upgraded,
                    last_absent_at=last_accepted_at,
                    first_seen_at=snapshot.first_seen_at,
                    source_refs=snapshot.observation_refs,
                    fine_scan_padding_seconds=fine_scan_padding_seconds,
                )
            )
            del accepted[old_key]
            accepted[match] = upgraded
            missing_keys.remove(old_key)
            new_keys.remove(match)

        for key in sorted(new_keys, key=repr):
            meld = current[key]
            events.append(
                _event(
                    index=len(events) + 1,
                    transition="added",
                    meld=meld,
                    last_absent_at=last_accepted_at,
                    first_seen_at=snapshot.first_seen_at,
                    source_refs=snapshot.observation_refs,
                    fine_scan_padding_seconds=fine_scan_padding_seconds,
                )
            )
            accepted[key] = meld

        if missing_keys:
            anomalies.append(
                {
                    "reasonCode": "meld_disappeared_from_observation",
                    "atSeconds": round(snapshot.first_seen_at, 6),
                    "sourceObservationRefs": list(snapshot.observation_refs),
                    "missingMelds": [accepted[key].to_dict() for key in sorted(missing_keys, key=repr)],
                    "stateMutationAllowed": False,
                }
            )
        if new_keys or not missing_keys:
            last_accepted_at = snapshot.last_seen_at

    return {
        "schemaVersion": 1,
        "artifactType": "meld_inventory",
        "roundId": observations_artifact.get("roundId"),
        "minimumStableObservations": minimum_stable_observations,
        "stableSnapshots": [
            snapshot.to_dict(index)
            for index, snapshot in enumerate(stable, start=1)
        ],
        "events": events,
        "fineScanWindows": [
            {"eventRef": event["eventRef"], **event["fineScanWindow"]}
            for event in events
        ],
        "acceptedMelds": [
            meld.to_dict() for _, meld in sorted(accepted.items(), key=lambda item: repr(item[0]))
        ],
        "anomalies": anomalies,
        "summary": {
            "inputObservationCount": len(observations),
            "stableSnapshotCount": len(stable),
            "eventCount": len(events),
            "addedCount": sum(event["transition"] == "added" for event in events),
            "upgradeCount": sum(event["transition"] == "upgraded" for event in events),
            "anomalyCount": len(anomalies),
        },
        "limitations": [
            "input meld snapshots must be produced by a separate visual detector",
            "events remain inferred until discard, exposure and following action evidence are joined",
            "caller/target pairs are not reduced by four-copy constraints until hand and discard evidence is reliable",
        ],
    }

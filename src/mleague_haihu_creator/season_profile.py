from __future__ import annotations

from dataclasses import dataclass

from .errors import ConfigurationError


@dataclass(frozen=True)
class BroadcastVisionProfile:
    """Versioned geometry for one season's broadcast camera format.

    These values are detector configuration, not per-video review labels.
    A new season must define and validate its own profile explicitly.
    """

    profile_id: str
    identity_roi: tuple[float, float, float, float]
    river_roi: tuple[float, float, float, float]
    player_panel_accent_rois: tuple[
        tuple[float, float, float, float], ...
    ]
    player_panel_score_rois: tuple[
        tuple[float, float, float, float], ...
    ]
    player_panel_team_rois: tuple[
        tuple[float, float, float, float], ...
    ]
    player_panel_name_rois: tuple[
        tuple[float, float, float, float], ...
    ]
    player_panel_points_rois: tuple[
        tuple[float, float, float, float], ...
    ]
    player_rail_accent_roi: tuple[float, float, float, float]
    minimum_panel_presence_score: float
    minimum_player_panel_accent_fraction: float
    minimum_team_assignment_margin: float
    minimum_table_green_fraction: float
    minimum_panel_table_green_fraction: float
    minimum_mean_frames_per_shot: float
    minimum_camera_class_frames: int
    minimum_camera_class_shots: int = 2
    camera_class_roi: tuple[float, float, float, float] | None = None
    camera_class_ignore_rois: tuple[
        tuple[float, float, float, float], ...
    ] = ()
    physical_nameplate_quadrilateral: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] | None = None
    minimum_table_green_grid_coverage: float = 0.50

    def __post_init__(self) -> None:
        for name, box in (
            ("identity_roi", self.identity_roi),
            ("river_roi", self.river_roi),
            ("player_rail_accent_roi", self.player_rail_accent_roi),
            *(
                (("camera_class_roi", self.camera_class_roi),)
                if self.camera_class_roi is not None
                else ()
            ),
            *(
                (f"camera_class_ignore_rois[{index}]", box)
                for index, box in enumerate(self.camera_class_ignore_rois)
            ),
            *(
                (f"player_panel_accent_rois[{index}]", box)
                for index, box in enumerate(self.player_panel_accent_rois)
            ),
            *(
                (f"player_panel_score_rois[{index}]", box)
                for index, box in enumerate(self.player_panel_score_rois)
            ),
            *(
                (f"player_panel_team_rois[{index}]", box)
                for index, box in enumerate(self.player_panel_team_rois)
            ),
            *(
                (f"player_panel_name_rois[{index}]", box)
                for index, box in enumerate(self.player_panel_name_rois)
            ),
            *(
                (f"player_panel_points_rois[{index}]", box)
                for index, box in enumerate(self.player_panel_points_rois)
            ),
        ):
            left, top, right, bottom = box
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ConfigurationError(f"{name} must be inside 0..1")
        if len(self.player_panel_accent_rois) != 4:
            raise ConfigurationError(
                "player_panel_accent_rois must contain four seats"
            )
        if len(self.player_panel_score_rois) != 4:
            raise ConfigurationError(
                "player_panel_score_rois must contain four seats"
            )
        for name, boxes in (
            ("player_panel_team_rois", self.player_panel_team_rois),
            ("player_panel_name_rois", self.player_panel_name_rois),
            ("player_panel_points_rois", self.player_panel_points_rois),
        ):
            if len(boxes) != 4:
                raise ConfigurationError(f"{name} must contain four seats")
        for name, value in (
            ("minimum_panel_presence_score", self.minimum_panel_presence_score),
            (
                "minimum_player_panel_accent_fraction",
                self.minimum_player_panel_accent_fraction,
            ),
            ("minimum_table_green_fraction", self.minimum_table_green_fraction),
            (
                "minimum_panel_table_green_fraction",
                self.minimum_panel_table_green_fraction,
            ),
            (
                "minimum_table_green_grid_coverage",
                self.minimum_table_green_grid_coverage,
            ),
        ):
            if not 0 <= value <= 1:
                raise ConfigurationError(f"{name} must be inside 0..1")
        if not 0 <= self.minimum_team_assignment_margin <= 4:
            raise ConfigurationError(
                "minimum_team_assignment_margin must be inside 0..4"
            )
        if self.minimum_mean_frames_per_shot <= 0:
            raise ConfigurationError(
                "minimum_mean_frames_per_shot must be positive"
            )
        if self.minimum_camera_class_frames < 1:
            raise ConfigurationError(
                "minimum_camera_class_frames must be at least one"
            )
        if self.minimum_camera_class_shots < 1:
            raise ConfigurationError(
                "minimum_camera_class_shots must be at least one"
            )
        if self.physical_nameplate_quadrilateral is not None:
            if len(self.physical_nameplate_quadrilateral) != 4 or any(
                not (0 <= x <= 1 and 0 <= y <= 1)
                for x, y in self.physical_nameplate_quadrilateral
            ):
                raise ConfigurationError(
                    "physical_nameplate_quadrilateral must contain four "
                    "normalized points"
                )


@dataclass(frozen=True)
class RuleProfile:
    competition: str
    profile_id: str
    allow_abortive_draw: bool
    maximum_kans_per_round: int
    allow_tobi_end: bool

    def __post_init__(self) -> None:
        if self.maximum_kans_per_round < 0:
            raise ConfigurationError("maximum_kans_per_round must be non-negative")


@dataclass(frozen=True)
class SeasonProfile:
    season: str
    series_ids: dict[str, str]
    schedule_url_template: str
    schedule_target_pattern: str
    rules: RuleProfile
    broadcast_vision: BroadcastVisionProfile

    def series_id(self, series: str) -> str:
        try:
            return self.series_ids[series]
        except KeyError as exc:
            choices = ", ".join(sorted(self.series_ids))
            raise ConfigurationError(
                f"unknown series {series!r} for {self.season}; choose one of: {choices}"
            ) from exc


_PROFILES = {
    "2025-26": SeasonProfile(
        season="2025-26",
        series_ids={
            "regular": "S022",
            "semifinal": "S023",
            "final": "S024",
        },
        schedule_url_template=(
            "https://m-league.jp/games/?mly={year}&mlm={month}#schedule"
        ),
        schedule_target_pattern=r"^key(?P<date>[0-9]{8})-(?P<ordinal>[0-9]+)$",
        rules=RuleProfile(
            competition="m_league_main",
            profile_id="m_league_2025_26",
            allow_abortive_draw=False,
            maximum_kans_per_round=4,
            allow_tobi_end=False,
        ),
        broadcast_vision=BroadcastVisionProfile(
            profile_id="m_league_broadcast_2025_26_v1",
            # Physical rail/nameplate area.  This separates otherwise aligned
            # close-ups of different players before river action detection.
            identity_roi=(0.58, 0.48, 0.96, 0.69),
            # Common table/river area in the player close-up camera family.
            river_roi=(0.10, 0.20, 0.61, 0.55),
            # Lower graphics are ordered east, south, west, north in East 1.
            # The accent strip is compared with the physical team-colour rail.
            player_panel_accent_rois=(
                (0.055, 0.920, 0.130, 0.960),
                (0.280, 0.920, 0.355, 0.960),
                (0.505, 0.920, 0.585, 0.960),
                (0.735, 0.920, 0.815, 0.960),
            ),
            player_panel_score_rois=(
                (0.130, 0.885, 0.260, 0.985),
                (0.355, 0.885, 0.480, 0.985),
                (0.580, 0.885, 0.710, 0.985),
                (0.815, 0.885, 0.950, 0.985),
            ),
            player_panel_team_rois=(
                (0.130, 0.815, 0.307, 0.859),
                (0.359, 0.815, 0.536, 0.859),
                (0.589, 0.815, 0.766, 0.859),
                (0.818, 0.815, 0.995, 0.859),
            ),
            player_panel_name_rois=(
                (0.130, 0.852, 0.286, 0.915),
                (0.359, 0.852, 0.516, 0.915),
                (0.589, 0.852, 0.745, 0.915),
                (0.818, 0.852, 0.974, 0.915),
            ),
            player_panel_points_rois=(
                (0.130, 0.904, 0.276, 0.974),
                (0.359, 0.904, 0.505, 0.974),
                (0.589, 0.904, 0.735, 0.974),
                (0.818, 0.904, 0.964, 0.974),
            ),
            player_rail_accent_roi=(0.765, 0.525, 0.815, 0.555),
            minimum_panel_presence_score=0.80,
            minimum_player_panel_accent_fraction=0.20,
            minimum_team_assignment_margin=0.10,
            minimum_table_green_fraction=0.18,
            minimum_panel_table_green_fraction=0.08,
            # One-frame classes are transitions/graphics rather than stable
            # player shots.  Selection is derived from the scan, never entered
            # as a reviewed list of camera class IDs.
            minimum_mean_frames_per_shot=2.0,
            minimum_camera_class_frames=2,
            minimum_camera_class_shots=2,
            # Camera recurrence masks changing graphics while retaining the
            # rest of the full-frame geometry. Cut detection remains unmasked.
            camera_class_roi=None,
            camera_class_ignore_rois=(
                (0.0, 0.0, 1.0, 0.13),
                (0.0, 0.79, 1.0, 1.0),
                (0.78, 0.50, 1.0, 0.79),
            ),
            # Ordered top-left, top-right, bottom-right, bottom-left.  The
            # physical rail is perspective-skewed in the player close-up.
            physical_nameplate_quadrilateral=(
                (0.43, 0.55),
                (0.93, 0.47),
                (0.995, 0.62),
                (0.43, 0.67),
            ),
        ),
    )
}


def get_season_profile(season: str) -> SeasonProfile:
    try:
        return _PROFILES[season]
    except KeyError as exc:
        raise ConfigurationError(
            f"season profile {season!r} is not defined; do not reuse another season implicitly"
        ) from exc

from __future__ import annotations

import pytest

from mleague_haihu_creator.errors import ConfigurationError
from mleague_haihu_creator.season_profile import RuleProfile, get_season_profile


def test_2025_26_rule_profile_is_explicit() -> None:
    rules = get_season_profile("2025-26").rules
    assert rules.competition == "m_league_main"
    assert rules.profile_id == "m_league_2025_26"
    assert rules.allow_abortive_draw is False
    assert rules.maximum_kans_per_round == 4
    assert rules.allow_tobi_end is False


def test_rule_profile_rejects_negative_kan_limit() -> None:
    with pytest.raises(ConfigurationError, match="maximum_kans_per_round"):
        RuleProfile(
            competition="test",
            profile_id="invalid",
            allow_abortive_draw=False,
            maximum_kans_per_round=-1,
            allow_tobi_end=False,
        )

import pytest

from mleague_haihu_creator.teams import normalize_team, require_team


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("KONAMI", "KONAMI麻雀格闘倶楽部"),
        ("雷電", "TEAM RAIDEN / 雷電"),
        ("U-NEXT Pirates", "U-NEXT Pirates"),
        ("サクラナイツ", "KADOKAWAサクラナイツ"),
    ],
)
def test_normalize_team(source: str, expected: str) -> None:
    assert normalize_team(source) == expected


def test_unknown_team() -> None:
    assert normalize_team("unknown") is None
    with pytest.raises(ValueError):
        require_team("unknown")

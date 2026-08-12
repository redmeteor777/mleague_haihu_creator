from __future__ import annotations

import re
import unicodedata


CANONICAL_TEAMS = (
    "EARTH JETS",
    "赤坂ドリブンズ",
    "EX風林火山",
    "KADOKAWAサクラナイツ",
    "KONAMI麻雀格闘倶楽部",
    "渋谷ABEMAS",
    "セガサミーフェニックス",
    "TEAM RAIDEN / 雷電",
    "BEAST X",
    "U-NEXT Pirates",
)


def _key(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[\s\-_/・]+", "", value)


_ALIASES: dict[str, str] = {}


def _register(canonical: str, *aliases: str) -> None:
    for alias in (canonical, *aliases):
        _ALIASES[_key(alias)] = canonical


_register("EARTH JETS", "アースジェッツ", "JETS")
_register("赤坂ドリブンズ", "ドリブンズ")
_register("EX風林火山", "風林火山")
_register("KADOKAWAサクラナイツ", "サクラナイツ")
_register("KONAMI麻雀格闘倶楽部", "KONAMI", "麻雀格闘倶楽部")
_register("渋谷ABEMAS", "ABEMAS", "渋谷アベマズ")
_register("セガサミーフェニックス", "フェニックス")
_register("TEAM RAIDEN / 雷電", "TEAM RAIDEN", "雷電", "TEAM RAIDEN/雷電")
_register("BEAST X", "BEAST", "ビースト")
_register("U-NEXT Pirates", "Pirates", "パイレーツ", "U-NEXTPirates")


def normalize_team(value: str) -> str | None:
    return _ALIASES.get(_key(value))


def require_team(value: str) -> str:
    normalized = normalize_team(value)
    if normalized is None:
        raise ValueError(f"unknown M.League team: {value!r}")
    return normalized

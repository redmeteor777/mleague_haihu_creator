from __future__ import annotations

import collections
import json
import pathlib
import re
import urllib.parse


ROOT = pathlib.Path(r"D:\mleague_analyzer_bucket\2025-26\raw")
ROUND_RE = re.compile(r"^([1-4])z([1-4])-(\d+)$")


def marker_kind(value: str) -> str:
    if value.startswith("r"):
        return "reach"
    for marker, kind in (("c", "chi"), ("p", "pon"), ("m", "daiminkan"),
                         ("a", "ankan"), ("k", "kakan")):
        if marker in value:
            return kind
    return "other"


def main() -> None:
    stats: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    examples: dict[str, list] = collections.defaultdict(list)
    transition_rows: list[dict] = []
    total_rounds = 0

    files = sorted(ROOT.glob("*.json"))
    for path in files:
        game = json.loads(path.read_text(encoding="utf-8-sig"))
        stats["top_keys"][tuple(game.keys())] += 1
        stats["player_counts"][len(game.get("players", []))] += 1
        stats["round_counts"][len(game.get("rounds", []))] += 1
        stats["date_lengths"][len(game.get("date", ""))] += 1

        decoded_rounds: list[tuple[dict, dict, list]] = []
        for round_info in game.get("rounds", []):
            total_rounds += 1
            payload_text = urllib.parse.unquote(round_info["payload"])
            payload = json.loads(payload_text)
            log_outer = payload.get("log")
            log0 = log_outer[0]
            decoded_rounds.append((round_info, payload, log0))

            stats["round_keys"][tuple(round_info.keys())] += 1
            stats["payload_keys"][tuple(payload.keys())] += 1
            stats["log_outer_lengths"][len(log_outer)] += 1
            stats["log0_lengths"][len(log0)] += 1
            stats["header_lengths"][len(log0[0])] += 1
            stats["score_lengths"][len(log0[1])] += 1
            stats["payload_name_counts"][len(payload.get("name", []))] += 1
            stats["rule_values"][json.dumps(payload.get("rule"), ensure_ascii=False, sort_keys=True)] += 1
            stats["names_match"][tuple(payload.get("name", [])) == tuple(p.get("name") for p in game["players"])] += 1

            match = ROUND_RE.fullmatch(round_info.get("roundId", ""))
            stats["round_id_valid"][bool(match)] += 1
            if match:
                wind, kyoku, honba = map(int, match.groups())
                expected_abs = (wind - 1) * 4 + kyoku - 1
                stats["header_abs_matches_round"][log0[0][0] == expected_abs] += 1
                stats["header_honba_matches_round"][log0[0][1] == honba] += 1

            for idx in (2, 3, 4, 7, 10, 13):
                for code in log0[idx]:
                    stats[f"tile_codes_index_{idx}"][code] += 1

            kan_count = 0
            reach_actors: list[int] = []
            for player in range(4):
                hand, draws, discards = log0[4 + player * 3:7 + player * 3]
                stats["initial_hand_lengths"][len(hand)] += 1
                stats["draw_lengths"][len(draws)] += 1
                stats["discard_lengths"][len(discards)] += 1
                for value in draws:
                    if isinstance(value, int):
                        stats["draw_int_codes"][value] += 1
                    else:
                        kind = marker_kind(value)
                        stats["draw_string_kinds"][kind] += 1
                        stats[f"draw_{kind}_lengths"][len(value)] += 1
                        marker = {"chi": "c", "pon": "p", "daiminkan": "m", "ankan": "a", "kakan": "k"}.get(kind)
                        if marker:
                            stats[f"draw_{kind}_positions"][value.index(marker)] += 1
                        if len(examples[f"draw_{kind}"]) < 12:
                            examples[f"draw_{kind}"].append(value)
                        if kind in ("daiminkan", "ankan", "kakan"):
                            kan_count += 1
                for value in discards:
                    if isinstance(value, int):
                        stats["discard_int_codes"][value] += 1
                    else:
                        kind = marker_kind(value)
                        stats["discard_string_kinds"][kind] += 1
                        stats[f"discard_{kind}_lengths"][len(value)] += 1
                        if kind == "reach":
                            reach_actors.append(player)
                            stats["reach_suffixes"][value[1:]] += 1
                        else:
                            marker = {"ankan": "a", "kakan": "k"}.get(kind)
                            if marker:
                                stats[f"discard_{kind}_positions"][value.index(marker)] += 1
                            if kind in ("ankan", "kakan"):
                                kan_count += 1
                        if len(examples[f"discard_{kind}"]) < 12:
                            examples[f"discard_{kind}"].append(value)

            stats["dora_indicator_lengths"][len(log0[2])] += 1
            stats["ura_indicator_lengths"][len(log0[3])] += 1
            stats["dora_count_matches_kans"][len(log0[2]) == 1 + kan_count] += 1

            result = log0[16]
            stats["result_types"][result[0]] += 1
            stats[f"result_{result[0]}_lengths"][len(result)] += 1
            stats["delta_lengths"][len(result[1])] += 1
            stats[f"delta_sum_{result[0]}"][sum(result[1])] += 1
            if result[0] == "和了":
                detail = result[2]
                stats["agari_detail_lengths"][len(detail)] += 1
                stats["agari_detail_type_signatures"][tuple(type(x).__name__ for x in detail)] += 1
                stats["agari_tsumo"][detail[0] == detail[1]] += 1

        for index in range(len(decoded_rounds) - 1):
            round_info, payload, log0 = decoded_rounds[index]
            next_log0 = decoded_rounds[index + 1][2]
            result = log0[16]
            base = [log0[1][i] + result[1][i] for i in range(4)]
            residual = tuple(next_log0[1][i] - base[i] for i in range(4))
            reach_actors = []
            for player in range(4):
                if any(isinstance(v, str) and v.startswith("r") for v in log0[6 + player * 3]):
                    reach_actors.append(player)
            expected_all_reach = tuple(-1000 if i in reach_actors else 0 for i in range(4))
            detail = result[2] if result[0] == "和了" and len(result) > 2 else []
            winner = detail[0] if detail and isinstance(detail[0], int) else None
            expected_winner_reach = tuple(-1000 if i == winner and i in reach_actors else 0 for i in range(4))
            stats["transition_residuals"][residual] += 1
            stats["transition_matches_all_reach"][residual == expected_all_reach] += 1
            stats["transition_matches_winner_reach"][residual == expected_winner_reach] += 1
            if residual != expected_all_reach and len(examples["transition_mismatch_all_reach"]) < 20:
                examples["transition_mismatch_all_reach"].append({
                    "file": path.name,
                    "round": round_info["roundId"],
                    "result": result[0],
                    "reach": reach_actors,
                    "winner": winner,
                    "residual": residual,
                    "delta": result[1],
                })

    print(json.dumps({
        "file_count": len(files),
        "round_count": total_rounds,
        "stats": {key: [[list(k) if isinstance(k, tuple) else k, v] for k, v in value.most_common()]
                  for key, value in sorted(stats.items())},
        "examples": examples,
    }, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()

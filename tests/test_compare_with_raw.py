from tools.compare_with_raw import count_reference_content


def test_count_reference_content_empty_game() -> None:
    assert count_reference_content({"rounds": []}) == {
        "initialTiles": 0,
        "drawsAndCalls": 0,
        "discardsAndDeclarations": 0,
        "calls": 0,
        "declarations": 0,
        "agariRounds": 0,
        "ryukyokuRounds": 0,
    }

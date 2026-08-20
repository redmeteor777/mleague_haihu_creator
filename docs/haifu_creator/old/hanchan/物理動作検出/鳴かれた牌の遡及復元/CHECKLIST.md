# 鳴かれて即座に回収された牌を遡及復元できる

最終更新: 2026-08-09（`call_bracketing.py`の実装を実コード・実データで突合済み）
対応課題: `DISC-003`（依存: `DISC-001`, `CALL-001`, `CALL-003`）

## 完了条件

直接河観測または横向き副露牌から打牌1件が生成され、両方ある場合は同一イベントへ統合される。

## 現状（コード突合済み）

`src/mleague_haihu_creator/call_bracketing.py`に`bracket_calls_with_discard_motions`と`annotate_discard_outcomes_with_calls`が実装済みで、`tests/test_call_bracketing.py`（3ケース、合成データ）で検証されている。

- `bracket_calls_with_discard_motions`: 新規副露内容状態ごとに、直前の打牌をtarget候補、直後の打牌をcaller候補としてbracketする。種別・牌種・actorは分類しない。
- `annotate_discard_outcomes_with_calls`: bracketのtarget対象になった打牌イベントへ`postDiscardOutcome.kind="removed_by_call"`を付与する。target候補でない打牌は、`evidenceComplete`が真なら`river_persisted`、そうでなければ`unresolved_after_context`とする。

東1局の実データ（`tmp/full_sample/discard_motion_refinement_cross_shot_20260802/discard_outcomes_with_calls.json`）では、4つの副露内容状態から4件の打牌が副露target候補としてbracketされ`removed_by_call`となった。このうち3件はbracket適用前から`evidenceComplete=True`（河永続確認済み）で、`removed_by_call`分類によって新たに解決したのは`discard-candidate-0029`の1件のみである。30fps再走査後の基準（[打牌検出/CHECKLIST.md](../打牌検出/CHECKLIST.md)の`refined.json`、evidenceComplete=True 34件・未解決22件）に対しては、この1件により未解決が22件から21件へ減った。

この仕組みは、`postDiscardOutcome.kind`を通じて「打牌が河に残らなかった（鳴かれて回収された）」ことを説明する点で、小項目1「鳴かれた牌が河へ残らないケースを検出する」を部分的に満たす。ただし対象は、独立した河動作候補としてすでに検出されている打牌に限られる。動作候補自体が一切生成されなかったケースを検出する仕組みではない。

小項目2「横向き副露牌から取得牌・取得元を遡及復元する」に対応する実装は見つからなかった（`meld_overlay.py`、`meld_tile_layout.py`、`meld_inventory.py`をgrep確認済み）。`meld_tile_layout.py`は面子内の各画像パッチを`face`/`sideways_face`/`stacked_face`/`concealed_back`へ分類する`PatchRole`を持ち、横向き牌（`sideways_face`）の位置は識別できるが、そこから取得牌の牌種・取得元actor・打牌イベントを生成する処理はない。したがって小項目2、および直接河観測との統合を扱う小項目3も未実装のままである。

## 小項目

- [ ] 鳴かれた牌が河へ残らないケースを検出する（`call_bracketing.annotate_discard_outcomes_with_calls`が既存の打牌候補に対してのみ`removed_by_call`を付与する形で部分実装。東1局で1件を新規解決。動作候補自体が欠落するケースは未対応）
- [ ] 横向き副露牌から取得牌・取得元を遡及復元する（未実装）
- [ ] 直接河観測と横向き副露牌からの復元結果を同一イベントへ統合する（未実装、小項目2に依存）

実装: `src/mleague_haihu_creator/call_bracketing.py`

テスト: `tests/test_call_bracketing.py`

Codex実装確認後、各小項目を実際の関数・ファイルへ紐づけてTICKET.md化する。

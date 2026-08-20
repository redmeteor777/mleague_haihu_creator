# 画面イベントを巡目・親・副露から正しい選手へ割り当てられる

最終更新: 2026-08-09（実コード再確認済み。ID-002等との依存関係は未突合）
対応課題: `ID-001`（依存: `ARCH-005`, `TIMELINE-001`）

## 目的・完了条件

東1局全イベントで人物が巡目・副露・親・点数と整合し、不可能な手番数が0であること（ISSUE_TRACKER原文）。

## 現状（コード確認済み）

57手番のactor導出ロジックは`src/mleague_haihu_creator/turn_timeline.py`に実装済み。`resolve_subject`（`subject_tracking.py`、視覚証拠と巡目制約を交差させる関数）はここでは使っておらず、`hand_recognition.py`側で手牌画面candidateの絞り込みにのみ使われている別経路である。

`turn_timeline.py`の実際のロジック:

- 通常手番は`expected_actor = dealer`から`(actor+1) % 4`で巡目どおり回す（[turn_timeline.py:197-199](../../../../../src/mleague_haihu_creator/turn_timeline.py#L197)）。
- 副露割込みは`call["actor"]` / `call["target"]`を使う（[turn_timeline.py:175-182](../../../../../src/mleague_haihu_creator/turn_timeline.py#L175)）。
- どちらも河観測側の`discard["actor"]`と突き合わせるが、不一致でも例外にせず処理を継続する。不一致時は`verifiedAgainstOriginalRotation`を`false`にし、`per_player_actor_mismatch_count`（actor別の不一致件数）を加算する（[turn_timeline.py:200-207](../../../../../src/mleague_haihu_creator/turn_timeline.py#L200-L207)）。1件でも不一致が起きると、それ以降の全手番（終局手番含む）の`verifiedAgainstOriginalRotation`も`false`のまま維持される（カスケード隠蔽対策）。以前は不一致時に`ValueError`で処理全体を中断していたが、2026-08-09のGATE-001系チケットで現在の非中断・記録方式へ変更済み。
- 手番ごとに`actorResolution.automated`・`inputReviewDependency`フラグを保持し、`actorResolutionWithReviewedInputCount`という集計値までレポートに出す仕組みが**すでにある**（[turn_timeline.py:412-423](../../../../../src/mleague_haihu_creator/turn_timeline.py#L412-L423)）。

東1局の「57件`inferred`（補完あり）」は、このロジック自体の未実装ではなく、突き合わせ相手である河observationの`discard["actor"]`が現時点では目視統合由来（[../../物理動作検出/打牌検出/CHECKLIST.md](../../物理動作検出/打牌検出/CHECKLIST.md)参照）であることが原因。したがって本項目の完全自動化は、`ID-001`単体の実装課題ではなく、上流の河・打牌actor観測が自動化された時点で解消される可能性が高い。

## `resolve_subject`と`turn_timeline`の関係（2026-08-09調査済み）

2つは重複していない。別の問いに答える別モジュールである。

- `turn_timeline.build_turn_timeline`（[turn_timeline.py:90-114](../../../../../src/mleague_haihu_creator/turn_timeline.py#L90-L114)）: 「この手番のactorは誰か」を、既にactorラベル付きの河データ（`river_states.players[].seatIndex`）＋鳴きルールから導出する。`resolve_subject`やネームプレート情報は入力に一切使わない。
- `hand_recognition.resolve_subject`: 「この手牌画面candidateは誰の画面か」を、ネームプレート色＋巡目/手牌連続性/点数制約から絞り込む。turn_timelineのactor骨格には使われない別経路。
- 接続点は`turn_timeline.attach_turn_observations`（[turn_timeline.py:565-614](../../../../../src/mleague_haihu_creator/turn_timeline.py#L565-L614)）で、`bindings`（`eventId`→`turnIndex`+`role`の対応表）を外部から受け取り、既に確定したturnへ牌候補を接続する。

**未接続（新たな発見）**: `"bindings"`という文字列を含む実装は`turn_timeline.py`自身しかなく（grep 1ファイルのみ）、`resolve_subject`の絞り込み結果からこの`bindings`を自動生成するコードがどこにも存在しない。つまり、手牌画面candidateとturnの対応付けは自動化されておらず、現状は個別（手動またはケースごとのスクリプト）で行われていると見られる。これは`ID-001`固有の課題というより、`resolve_subject`の出力を`bindings`へ変換する未実装の橋渡し工程であり、新規の課題として切り出す価値がある。

## 小項目（実コード確認済み）

- [x] 局開始の親位置と巡目ルールからactor骨格を生成する（`turn_timeline.py`のdealer起点＋`(actor+1)%4`ロジック）
- [x] 副露割込み発生時に`call["actor"]`/`call["target"]`からactorを切り替える
- [x] 導出したactorを河観測`discard["actor"]`と突き合わせ、不一致を`verifiedAgainstOriginalRotation`/`per_player_actor_mismatch_count`として記録する（2026-08-09以前は例外で中断していたが、現在は非中断・記録方式）
- [ ] （新規提案）`verifiedAgainstOriginalRotation`/`per_player_actor_mismatch_count`を`reconstruct_manifest`・`workflow.py`側で参照し、run結果（レビュー要否等）へ反映する。現状は`build_turn_timeline`の出力に残るだけで、run結果には未接続（[../../物理動作検出/動作数整合ゲート/CHECKLIST.md](../../物理動作検出/動作数整合ゲート/CHECKLIST.md)のスコープ外注記を参照）
- [x] `actorResolution.automated`/`inputReviewDependency`の集計を維持し、レビュー依存度を可視化し続ける
- [x] `resolve_subject`（hand_recognition経路）と`turn_timeline`（actor骨格経路）の関係を整理し、重複または未接続がないか確認する（重複なし。`bindings`自動生成が未実装と判明）
- [ ] （新規提案）`resolve_subject`の絞り込み結果から`attach_turn_observations`用の`bindings`を自動生成する変換工程を実装する

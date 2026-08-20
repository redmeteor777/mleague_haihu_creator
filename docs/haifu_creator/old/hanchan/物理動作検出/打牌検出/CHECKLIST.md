# 打牌動作を重複なく検出できる

最終更新: 2026-08-08（東1局の未解決21件へ河slot占有状態列を自動出力）
対応課題: `DISC-001`（依存: `SCAN-001`, `ARCH-004`）, `DISC-002`（依存: `ARCH-004`）, `RIVER-002`（依存: `DISC-002`, `DISC-003`, `EVENT-001`）

## 実装状況の確認

`src/mleague_haihu_creator/automatic_river_scan.py`の`_attach_automatic_panel_seats`は「物理座席を東1局固定の下部パネル順へマップする」処理（docstring: "Map physical player rails to ordered East-1 lower player panels"）であり、東1局の下部パネル画角に特化している。`river_tracking.py`（`detect_new_river_tile_candidates`, `scan_river_action_sequence`, `scan_river_placement_sequence`等）も同様に単一の河ROIレイアウト（`RiverLayout`）を前提にしている。`DISC-002`が求める「全画角で打牌位置を河・座席へ割り当て、未知画角はレビューになる」という多画角対応は、コード上も未実装であることを確認した（ISSUE_TRACKERの記載と一致）。

## 完了条件

- `DISC-001`: 東1局の全打牌に時刻・前・設置・後画像があり、時刻・actor・種別で事後正解と1対1対応し、重複・欠落がない。
- `DISC-002`: 全画角で打牌位置を河・座席へ割り当て、未知画角はレビューになる。
- `RIVER-002`: 画角・座席別の河slot占有状態を自動追跡し、未見局で同一状態の再表示とリーチを扱う。

## 現状

選手別の安定河checkpointを目視統合すると16/16/12/12、合計56件で評価rawと一致した。ただし設置瞬間の全件回収と、同一状態統合の自動化はまだ未達（現状は目視統合に依存）。河ROIは固定ROI依存のままで、画角・座席別追跡は未実装。

2026-08-02に、対局者OCR・actor割当を要求しない独立前段`detect_automatic_discard_motion_candidates`とCLI `detect-automatic-discard-motions`を追加した。自動局境界から作られた既存8fps索引へ初回の未修正プログラムを実行した結果は次のとおり。

- 候補60件
- 河牌の永続変化あり43件
- 画面切替境界の動作候補10件
- 安定ショット終端からの補完候補7件
- before/action/afterがすべて揃う候補33件
- actor付与0件（この前段では意図的に人物識別しない）
- `manualLabelsUsed=false`

診断用の既知打牌数56件より候補が4件多く、27件は証拠3点が未完である。件数一致も1対1対応も未達なので、打牌動作検出は未Done。成果物は`tmp/full_sample/action_scan_8fps/automatic_discard_motions_unmodified.json`。

未完27件を同一箇所の30fps再走査へ渡した結果、3件だけが証拠完備へ昇格し、24件は`boundary_incomplete`のまま残った。全体の証拠完備は36/60。主因は時間解像度ではなく、動作直後の画面切替により同一画角の安定afterが存在しないことである。fpsをさらに上げる方針は採用せず、画面切替をまたぐ証拠と河状態・副露表示を接続する。成果物は`tmp/full_sample/discard_motion_refinement_20260802/refined.json`。

その後、ショット終端の候補と次ショット開始0.25秒以内の候補を、単なる時間近接ではなくショット境界位置を条件として統合する`_deduplicate_cross_shot_fragments`を実装した。同一カメラ系の短い終端補完断片も別条件で統合する。この処理は4組だけを抑制し、自動候補は56件になった。

証拠は次の二段階へ分離した。

- `threeRoleEvidenceCount`: before/action/afterの三役画像が存在する件数。
- `completeEvidenceCount`: 同一画角のafterとは別に永続確認フレームもあり、河牌残存まで確認できる強い証拠件数。

30fps再走査が完全化できなくても、before/actionが増える場合は部分改善を保持するよう修正した。さらに画面切替候補には次ショットの最初の画像を`scope=cross_shot_context`、`supportsPersistentRiverChange=false`のafterとして付与した。最終結果は三役画像56/56、永続確認34/56、画面切替文脈に依存する未確定22/56である。

自動副露状態4件を前後打牌へ接続した結果、22件中1件は後続副露表示により`removed_by_call`と説明できた。河永続確認または副露回収理由まで解決した打牌は35/56件、未解決は21/56件。

2026-08-08に、2フレームの直接差分ではなく、単一フレームのslot占有観測を時系列化する`river_slot_occupancy.track_unresolved_river_slot_occupancy`とCLI `track-river-slot-occupancy`を追加した。入力の解決済み35件は変更せず、`unresolved_after_context`の21件だけを対象とする。candidate自身を状態へ適用した結果は証拠にせず、安定したbeforeの空slot観測、afterの占有slot観測、同slotへ介在する別イベントがないことを要求する。

初回出力は広い変化領域を単一牌slotとして扱い1件を占有増加としたが、画面幅約17%・高さ約14%の領域であり単一牌の根拠にならないため撤回した（BUG-041）。正規化slot幅・高さを各1%～12%へ制限した修正版の未修正自動出力は、slot占有増加0/21、未確定21/21である。内訳は単一牌slot geometryなし19件、独立したempty-to-occupied観測の不足または曖昧2件。したがって既存の未解決21件は減っておらず、この小項目は未達のままとする。

診断専用のレビュー済み手番時刻との事後比較は、順序対応56/56件すべてが2秒以内、平均絶対差0.587秒、最大1.75秒だった。この比較は`usableForGoalDecision=false`を明記した別成果物であり、手動判断を含む参照なのでDone判定には使用しない。

- 自動成果物: `tmp/full_sample/action_scan_8fps/automatic_discard_motions_cross_shot.json`
- 30fps再走査: `tmp/full_sample/discard_motion_refinement_cross_shot_20260802/refined.json`
- 診断比較: `tmp/full_sample/discard_motion_refinement_cross_shot_20260802/reviewed_timeline_diagnostic.json`
- slot占有状態列: `tmp/full_sample/discard_motion_refinement_cross_shot_20260808/river_slot_occupancy_v2.json`
- observed claim manifest: `tmp/full_sample/discard_motion_refinement_cross_shot_20260808/river_slot_occupancy_v2_claim.json`

## 小項目（素案・未フォルダ化）

- [x] 対局者識別と独立して、河への物理動作候補を自動生成する
- [x] 候補ごとに打牌前・動作・後の証拠参照を出力する
- [x] ショット境界位置を用いて、同一動作の画面切替断片4組を自動統合する
- [x] レビュー済み時刻との比較を生成処理から分離し、診断専用・ゴール判定不可として機械可読化する
- [x] 全56候補でbefore/action/after画像を揃える。画面切替afterは`cross_shot_context`として永続確認と区別する
- [x] 完全化できない30fps再走査でも、before/actionが増えた部分証拠4件を捨てずに保持する
- [ ] 画面切替をまたぐ候補について、河状態・副露表示を接続し、河牌残存または回収理由を自動確定する（副露で1件解決、全体35/56解決、残り21件）
- [ ] 残り21件へ単一フレームのslot占有状態列を適用したが、占有増加0/21、未確定21/21。単一牌slot geometryなし19件、独立したempty-to-occupied観測の不足または曖昧2件。同一カメラクラス再訪差分と全体ECCは0/21のため確定根拠へ採用しない
- [ ] 未見局で過検出・欠落0を確認し、56件一致が当該サンプルへの過適合でないことを確認する
- [ ] 画角・座席別の河ROIを追跡する
- [ ] 同一状態の再表示を自動統合する（現状の目視統合を自動化する）

## Codexへの指示（2026-08-08発行）

対象: 東1局の`discard_motion_refinement_cross_shot_20260802`系列で未解決の21件（画面切替により同一画角の永続確認フレームがない候補）。

### 前提（すでに失敗した2方式、再試行不要）

- `later_river_confirmation.find_later_same_camera_river_changes`（同一カメラクラス再訪差分）: 0/21
- `later_river_confirmation.register_to_reference`（`cv2.findTransformECC`による全体位置合わせ）: 0/21

どちらも「2枚のフレームを直接比較・位置合わせする」方式である点が共通する失敗要因と見られる。

### 実装してほしい方針

2枚のフレーム比較ではなく、河の牌位置（slot）ごとの占有状態を時系列で追跡する。

1. `river_tracking.py`の`RiverLayout`/`river_tile_patch_boxes`を土台に、河ROI内の離散的な牌slot位置を定義する。
2. 対象candidateの前後にある、すでに確定済みの打牌・副露イベント（`completeEvidenceCount`が立っている35件、および副露接続で解決済みの1件）を時系列順に適用し、各slotの占有状態を逐次更新する。
3. 対象slotの占有数が、この未解決candidateの時刻を境に1つ増えることを、直接の前後フレーム比較ではなく上記の逐次適用から確認する。
4. 21件それぞれについて「slot占有増加で確定」「なお未確定」のいずれかを判定し、新しい成果物として保存する（既存の0/21だった成果物を上書きしない）。

### 制約

- 対象は東1局サンプルのみ。他局・他動画・未見動画は対象外。
- すでに解決済みの35/56（`completeEvidenceCount`または`removed_by_call`）を再判定・変更しない。
- 21件全部が解決する前提を置かない。実際に確定できた件数だけを報告する。
- 手動レビュー・目視判定を確定根拠に使わない（`manualLabelsUsed=false`を維持）。

### 完了時に更新するもの

- 新しい自動成果物（パスは任意、`refined.json`は上書きしない）
- 本ファイル（`打牌検出/CHECKLIST.md`）の「現状」と「小項目」を実際の解決件数（X/21）で更新する。「全件解決した」と書けるのは実際に21/21のときだけ。

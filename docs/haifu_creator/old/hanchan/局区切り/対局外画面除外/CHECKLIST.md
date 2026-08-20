# 対局外画面を局と誤認しない

最終更新: 2026-07-31（実コード確認済み）
対応課題: `PIPELINE-003`（[BUG-002](../../../BUG_KNOWLEDGE_BASE.md#bug-002-試合前画面を東1局として採用し局番号をずらす)）

## 完了条件

4人パネル・チーム色帯・点棒領域を必須化し、年度別画面profileと接続した粗走査で局番号のずれを解消する。

## 実装

`scene_scan.analyze_frame`が`player_panel_score_rois`（点棒領域）と`player_panel_accent_rois`（チーム色帯）の両方を検査し、`panel_score >= minimum_panel_presence_score`（既定0.80）かつ`minimum_player_panel_accent_fraction`（既定0.20、[season_profile.py:202](../../../../src/mleague_haihu_creator/season_profile.py#L202)）を満たすフレームだけを`panel_valid`とする（[scene_scan.py:226-271](../../../../src/mleague_haihu_creator/scene_scan.py#L226-L271)）。`panel_valid`でないフレームからは局・本場signatureを生成しない。BUG-002以前は点棒領域の明暗・輪郭だけを見ており、この色帯条件がなかったため、試合前画面や単独選手成績画面も4人パネルとして通っていた。

## 現状

修正済み。既使用動画の診断回帰で東1局開始218.6秒、東2局開始460.983333秒に補正され、誤った239.433秒境界は消えた。ただし打牌候補は36件（2/17/17/0）と別の欠落が残り、4人全員が軽量ゲートを通過することと、次の完全未使用動画での独立評価完走が必要。

## 小項目

- [ ] 4人パネル・チーム色帯・点棒領域が揃わない画面を局候補から除外する（`analyze_frame`の`panel_valid`判定、実装済み）
- [ ] 試合前画面・単独選手成績画面のsignatureを局signatureと区別する（同上、実装済み・回帰テスト追加済み）
- [ ] 次の完全未使用動画で局番号ずれが再発しないことを独立評価する（未実施）

Codex実装確認後、`minimum_panel_presence_score`等の閾値が未見動画でも妥当か確認する。

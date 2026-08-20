# 年度・画角の差分を吸収できる

最終更新: 2026-07-31（実コード確認済み）
対応課題: `ARCH-011`, `SEASON-001`（依存: `ARCH-011`）

## 完了条件

SeasonProfileの責務、適合試験、未知形式停止条件が定義されること。

## 実装（`src/mleague_haihu_creator/season_profile.py`）

`SeasonProfile`は`series_ids`（公式大会ID）、`schedule_url_template`、`RuleProfile`（本場・カン上限等のルール差分）、`BroadcastVisionProfile`（ROI・閾値）を1つにまとめた構造。`_PROFILES`辞書には`"2025-26"`のみ登録されている（[season_profile.py:142-212](../../../../src/mleague_haihu_creator/season_profile.py#L142-L212)）。`get_season_profile(season)`は未登録シーズン文字列に対して`ConfigurationError("season profile ... is not defined; do not reuse another season implicitly")`を送出する（[season_profile.py:215-222](../../../../src/mleague_haihu_creator/season_profile.py#L215-L222)）。

## 現状

「指定されたシーズン文字列が未登録なら安全に停止する」という**設定選択レベル**の未知形式停止は実装済み。一方でSEASON-001が要求する「新年度の画面変更を検知する回帰fixture」——同じ`"2025-26"`を指定したまま放送側のROI・配色が変わった場合に検知する仕組み——は別問題であり未実装（`BroadcastVisionProfile`の閾値はプロファイル内に静的に埋め込まれているだけで、実際の映像との適合を自動チェックする仕組みはない）。2026-27シーズン用の`SeasonProfile`定義もまだない。

## 小項目

- [ ] 2026-27シーズン用の`SeasonProfile`（`series_ids`, `RuleProfile`, `BroadcastVisionProfile`）を新規定義する
- [ ] 未登録シーズン文字列の指定時に安全に停止する（実装済み: `get_season_profile`の`ConfigurationError`）
- [ ] 同一シーズン内で放送ROI・配色が実際と乖離した場合に検知する回帰fixtureを整備する（未着手）
- [ ] 公式HTML構造（`schedule_target_pattern`等）の変更を検知する回帰fixtureを整備する（未着手）

Codex実装確認後、各小項目を実際の関数・ファイルへ紐づけてTICKET.md化する。

# レビュー結果を入力して該当工程から再開できる

最終更新: 2026-07-31（素案・コード未突合）
対応課題: `REVIEW-001`（依存: `ARCH-007`。ステータス: `open`）, `REVIEW-002`（依存: `REVIEW-001`。ステータス: `open`, P2）

## 完了条件

- `REVIEW-001`: 候補採用、レビュアー、時刻、コメントが記録され再実行可能。
- `REVIEW-002`: 時系列・重要度順に前後画像と確認観点を閲覧・確定できるUIがある。

## 現状（ISSUE_TRACKER記載の転記、コード未確認）

両方とも未着手。`src/mleague_haihu_creator/review.py`に`ReviewItem`/`ReviewImage`（`status`は常に`open`、`resolution`は常に`None`）があり、`attempt_boundary.py`・`hand_recognition.py`・`kan_evidence.py`・`result_observation.py`等9モジュールがレビュー候補の生成に使っているが、採用結果の記録や該当工程からの再開機構は未実装。CLAUDE.mdの手動確認ルール（目視は診断限定、自動成果物への手動補正は禁止）と矛盾しない形で設計する必要がある。

## 小項目（素案・未フォルダ化）

- [ ] レビュー結果（採用・却下・コメント）の入力形式を定義する
- [ ] 入力結果から該当工程を再実行できる仕組みを作る
- [ ] レビューUIを実装する

Codex実装確認後、各小項目を実際の関数・ファイルへ紐づけてTICKET.md化する。

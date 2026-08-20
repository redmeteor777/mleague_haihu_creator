# 検証済み復元結果から互換rawを生成できる

最終更新: 2026-08-09（ISSUE_TRACKER.mdおよび実コードと突合済み）
対応課題: `EXPORT-001`（P1, 依存: `RECON-001`。ステータス: `blocked`）

## 完了条件

`mleague_analyzer`実パーサーへ投入でき、freeze後の事後rawと一致すること。

## 現状（実コード確認済み）

`mleague_analyzer`互換の局・行動エンコーダーと`candidate.json`組み立てライブラリは`src/mleague_haihu_creator/game_export.py`の`build_compatible_game`・`build_evidence_sidecar`・`write_game_exports`として実装済みで、`src/mleague_haihu_creator/export_pipeline.py`の`export_reconstructed_game`がこれをオーケストレーションする。`export` CLIは`src/mleague_haihu_creator/cli.py`の`_cmd_export`（`--spec`/`--reconstructed`/`--validation`/`--output-dir`を受け取る）として実装済みで、`tests/test_game_export.py`・`tests/test_export_pipeline.py`・`tests/test_cli_export.py`にテストがある（IMPLEMENTATION_CHECKLIST.mdの記載とも一致。[../../../IMPLEMENTATION_CHECKLIST.md](../../../IMPLEMENTATION_CHECKLIST.md) 10節参照）。ただし`RECON-001`（1局分の全イベント列復元、ISSUE_TRACKER.md上`in_progress`）がまだ閉じていないため`EXPORT-001`は`blocked`のまま。出力rawを実パーサーへ投入する結合テストと、全局接続・最終点・順位までの1試合raw出力は未着手。

## 小項目（素案・未フォルダ化）

- [ ] `RECON-001`完了後、検証済み復元結果から`candidate.json`を生成する
- [ ] 出力rawを`mleague_analyzer`実パーサーへ投入する結合テストを作る
- [ ] 全局接続、最終点、順位まで含む1試合rawを出力する

Codex実装確認後、各小項目を実際の関数・ファイルへ紐づけてTICKET.md化する。

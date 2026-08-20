# 4氏名・4チーム・4点数が揃わない場合にゲートを閉じる

最終更新: 2026-08-02
対応課題: `ID-003`（親: [../CHECKLIST.md](../CHECKLIST.md)）

## 仕様

`extract_opening_participants` CLI（`extract-opening-participants`コマンド）が氏名OCR・チーム割当・点数OCRの結果を統合し、4氏名・4チーム・4点数・席順がすべて一意に解決した場合のみ`gatePassed=true`を返す。1件でも未解決なら`gatePassed=false`とし、OCR生値・根拠画像・未解決理由を成果物へ保持したまま下流（打牌候補生成等）へ進まない。

## 完了条件

未見動画に対しても、1席でも未解決な場合に必ず後続処理が停止し、失敗が例外ではなく構造化された`gatePassed=false`として報告される。

## 現状

既使用動画で`gatePassed: true`を確認。`validate_participant_artifact`を追加し、生成側の`gatePassed`だけを信用せず、4席順、4氏名、正規4チーム、4点数、全席resolved、チーム割当margin、手動ラベル不使用を再検査する。

通常`run`は`--participants`を必須化し、失敗時は`participant-gate`で復元前に終了する。`detect-automatic-discards`も同じ成果物を必須化し、失敗時は画像アクセス前に`status=failed`を返す。欠損入力・曖昧なチーム割当・下流停止を自動テスト済み。

## 課題・残課題

- 完全未使用動画での評価が未実施。
- 未使用動画でも固定閾値を変更せず、解決または構造化失敗になることを確認する。

## 関連ファイル

- `src/mleague_haihu_creator/participant_panel.py`（`extract_opening_participants`）
- `src/mleague_haihu_creator/cli.py`（`extract-opening-participants`コマンド定義）
- `src/mleague_haihu_creator/workflow.py`（通常パイプラインの必須ゲート）
- `src/mleague_haihu_creator/automatic_river_scan.py`（自動打牌候補生成の必須ゲート）
- `tests/test_participant_panel.py`
- `tests/test_workflow.py`
- `tests/test_automatic_river_scan.py`

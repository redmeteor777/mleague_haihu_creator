# 一時成果物整理記録（2026-08-18）

## 実施対象

- `C:\tmp\` 直下の旧pytest・アドホック診断成果物一式
- プロジェクト内 `tmp/` の今回セッション放棄済み群

## 除外対象

- `tmp/` から文書・manifestが参照する成果物
- `video_catalog_20260816_*`、`non_obs_source_asset_purge*`、`hand_band_resort_staging` 等、別チケット由来の資材
- `tmp/pytest_runs/` 配下の現行実行成果物

## プロジェクト内で削除した群

- `tmp/edge_inspect/`
- `tmp/edge_inspect2/`
- `tmp/left_edge_investigation_20260817/`
- `tmp/right_edge_investigation_20260817/`
- `tmp/baseline_vs_edge_comparison_artifact.json`
- `tmp/gt_zoom/`
- `tmp/gt_zoom_seg/`
- `tmp/gt_sample_selection.json`
- `tmp/gt_zoom_index.json`
- `tmp/gt_zoom_seg_index.json`

## 今後の出力規約

1. 一時成果物はプロジェクト内 `tmp/<目的>/<run-id>/` に限定する。
2. pytestのbasetempは `tmp/pytest_runs/<run-id>/basetemp` に限定する。
3. claim、凍結成果物、評価根拠はmanifestと参照文書を確認してから削除可否を判断する。
4. 未引用の診断成果物は `tmp/_quarantine/<YYYYMMDD>/` に隔離し、担当者確認後に削除する。
5. プロジェクト外の `C:\tmp`、ユーザー一時領域、デスクトップ直下を成果物出力先にしない。
6. 長時間処理はrun-id、生成コマンド、入力、出力、保持期限をmanifestへ記録する。

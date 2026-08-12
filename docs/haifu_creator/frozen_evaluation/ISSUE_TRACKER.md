# 凍結通し評価・課題管理

この課題表は[PLAN.md](PLAN.md)に定めた次回評価専用である。既存の全体課題表とは分離して管理する。

## 課題

| ID | 優先度 | ステータス | 課題 | 完了条件 |
|---|---|---|---|---|
| `FROZEN-EVAL-001` | P0 | review | 教師集合の来歴をモデルartifactから証明できない | 学習画像のパス、ラベル、SHA-256、`sourceVideo`をsnapshot化し、fingerprintをモデルartifactへ保存する |
| `FROZEN-EVAL-002` | P0 | review | 評価器と本番モデルの構成不一致を実行前に停止できない | 特徴量識別子、前処理、モデル設定、固定artifactを自動照合し、不一致時に動画走査前で停止する |
| `FROZEN-EVAL-003` | P0 | review | 評価対象動画の教師混入を実行前に停止できない | 教師snapshotの`sourceVideo`に対象動画が0件であることを自動assertする |
| `FROZEN-EVAL-004` | P0 | open | 自動成果物と診断情報の境界をファイル単位で固定できない | freeze前後のSHA-256を照合し、診断処理による自動成果物の変更を拒否する |
| `FROZEN-EVAL-005` | P0 | open | 今回固有のモデル、成果物、ログ、一時ファイルが複数箇所へ散在する可能性がある | 全書込み先を単一run rootへ強制し、終了時にrun root外への散在出力が0件であることを確認する |
| `FROZEN-EVAL-006` | P1 | open | 4m個別ポリシーは既存レビュー結果から作られ、独立動画で未検証である | 通し評価から除外し、別実験でstandard/recovery別の分子・分母を測定する |

## 無効化・削除済み成果物

| 対象 | 状態 | 理由 |
|---|---|---|
| `training_data/tile_classifier_evaluation` | 削除済み | 本番`StandardScaler + HOG・色 + RBF SVM C=6`と異なる`HOG_RBF_SVM C=10`で生成した |
| `training_data/tile_classifier_experiment_20260729` | 削除済み | 本番と異なる分類器構成で生成した |

上記成果物の数値を、本番精度、未使用動画精度、通し評価結果またはゴール達成根拠として再引用してはならない。

`review`は実装と単体テストが完了し、実データを使う実行前ゲートでの確認待ちを表す。実動画または実教師集合を読み込むまでは`closed`へ変更しない。

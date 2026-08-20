# 手牌・河・副露の牌種が認識できる

最終更新: 2026-08-13（手牌長分類のフォルダ・入力仕様の正本を明記）

## 目的・完了条件

手牌・ツモ牌・打牌（河）・副露で公開された面子の牌種を、未見映像に対してtop-1/top-3の基準を満たして認識できること。

## PLAN.mdの6段階評価との対応

[../../frozen_evaluation/PLAN.md](../../frozen_evaluation/PLAN.md) 2節の6段階評価、および`src/mleague_haihu_creator/pipeline_stage_evaluation.py`が実装するステージと、本大項目の中項目は次のように対応する。各中項目にコード確認済みの精度指標を紐づけてある。

| 段階 | 中項目 | 精度指標 |
|---|---|---|
| 1. 牌切り出し（`tileExtraction`） | [手牌領域切り出し](./手牌領域切り出し/CHECKLIST.md) | `expectedCountSplitCoverage` |
| 2. 単牌分類（`tileClassification`） | [牌種分類器](./牌種分類器/CHECKLIST.md) | `top1Accuracy` / `top3Accuracy` |
| 3. 手牌構築（`handConstruction`） | [手牌構築](./手牌構築/CHECKLIST.md) | `top1MultisetExactRate`等 |
| （河牌） | [河牌認識](./河牌認識/CHECKLIST.md) | `discard.tileClassifiers[*].top1EndToEndRate`（producer未特定） |
| （副露牌種） | [副露牌種認識](./副露牌種認識/CHECKLIST.md) | 未確認 |

## 対応するISSUE_TRACKER課題

- `HAND-001` 壁・河・下段表示・部分牌列を手牌全体から除外する（依存: `SCAN-001`）
- `HAND-002` 同一手番内で安定牌列を選択する（依存: `EVENT-001`, `HAND-001`）
- `TILE-001` 実牌向け牌種分類器を成立させる（依存: `HAND-001`, `EVAL-002`）
- `TILE-002` 教師候補切出しの牌種依存バイアスを除去する（依存: `HAND-001`, `TILE-001`）
- `TILE-003` 高信頼仕分けの牌種・抽出品質依存誤判定を抑止する（依存: `TILE-001`, `TILE-002`, `EVAL-002`）
- `RIVER-001` 河牌patchの切出し・方向補正・牌種分類を改善する（依存: `DISC-001`, `TILE-001`）
- `CALL-003` 正立化した副露面子から面子数・牌種・横向き牌を認識する（依存: `CALL-002`, `TILE-001`）
- `KAN-001` 暗槓・加槓・大明槓を実映像から牌種・人物まで確定する（依存: `CALL-003`, `CALL-004`）

## 中項目

- [ ] [手牌領域を壁・河・下段表示と区別して切り出せる](./手牌領域切り出し/CHECKLIST.md) — `HAND-001`
- [ ] [手牌画像の品質と枚数帯を分類できる](./手牌長分類/CHECKLIST.md) — `HAND-001`, `HAND-002`
- [ ] [分類済みの単牌候補から手牌（多重集合）を組み立てられる](./手牌構築/CHECKLIST.md) — `HAND-002`
- [ ] [未見映像で機能する牌種分類器を確立する](./牌種分類器/CHECKLIST.md) — `TILE-001`, `TILE-002`, `TILE-003`
- [ ] [河に捨てられた牌の牌種を認識できる](./河牌認識/CHECKLIST.md) — `RIVER-001`
- [ ] [副露・槓で公開された面子の牌種を認識できる](./副露牌種認識/CHECKLIST.md) — `CALL-003`, `KAN-001`

手牌長分類の確定教師データ、未分類候補、自動仕分け結果のフォルダ構造、および学習・推論に渡す画像の契約は[手牌長分類/CHECKLIST.md](./手牌長分類/CHECKLIST.md)を正本とする。`tmp/hand_label_material/sort_by_count/`や過去の診断出力パスは移行前資産または実験記録であり、現在の配置仕様を定義しない。

`frozen_evaluation/`配下の凍結モデル（`hog_colour_tile_classifier`, 37クラス, `StandardScaler + SVC`）は`牌種分類器`中項目の現行実装候補である。詳細は[../../frozen_evaluation/PLAN.md](../../frozen_evaluation/PLAN.md)を参照する。

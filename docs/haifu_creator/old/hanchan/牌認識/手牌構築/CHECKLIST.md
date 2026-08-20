# 分類済みの単牌候補から手牌（多重集合）を組み立てられる

最終更新: 2026-08-01（実コード確認済み）
対応課題: `HAND-002`（依存: `EVENT-001`, `HAND-001`）

PLAN.mdの6段階評価でいう**手牌構築**（牌切り出し・単牌分類の次、捨て牌構築の前）に対応する。画像から手牌ROIを切り出す処理自体は[../手牌領域切り出し/](../手牌領域切り出し/)が扱い、本チケットの対象外。

## 完了条件

- 打牌前・ツモ後・打牌後を区別し、論理フェーズと観測枚数を分離する（`HAND-002`原文）。
- 複数フレームから安定した13/14枚（または副露後の可変枚数）の手牌多重集合を1つに確定する。

## 実装（`src/mleague_haihu_creator/hand_recognition.py`）

- `build_hand_candidates` — 位置別top-k予測からビームで手牌候補を組み立てる際、正規化牌種の出現数が4を超える組み合わせを棄却する（[hand_recognition.py:139-173](../../../../src/mleague_haihu_creator/hand_recognition.py#L139-L173)）。
- `retain_candidates_per_visible_count` — 枚数（1/4/7/10/13/14等）ごとに予約枠（quota）を設けてグローバル上限を適用し、短い偽牌列が他の枚数の候補を全滅させないようにする（[hand_recognition.py:176-212](../../../../src/mleague_haihu_creator/hand_recognition.py#L176-L212)）。

## 精度指標（`pipeline_stage_evaluation.py`の`handConstruction`）

- `top1MultisetExactRate` — 手牌候補の1位が正解の多重集合と完全一致する率
- `top3ContainsExactRate` — 上位3候補内に正解が含まれる率
- `anyCandidateContainsExactRate` — 全候補中に正解が含まれる率
- 分母は`visibleTiles`が付いたGround Truth観測数（`hand_evaluated`）、比較は牌の順序を無視した多重集合（`comparisonIgnoresTileOrder: true`）（[pipeline_stage_evaluation.py:199-217](../../../../src/mleague_haihu_creator/pipeline_stage_evaluation.py#L199-L217)）

## 現状

東1局実突合で手牌完全一致0/40（`IMPLEMENTATION_CHECKLIST.md`記載）。`HAND-002`（打牌前・ツモ後・打牌後のフェーズ区別）自体は未解決で、動作途中を手番候補として扱ってしまう問題が残っている。

## 小項目

- [x] 位置別候補から同一牌5枚超を除外したビーム候補を生成する（`build_hand_candidates`）
- [x] 枚数別quotaで候補上限を管理する（`retain_candidates_per_visible_count`）
- [ ] 同一手番内で打牌前・ツモ後・打牌後のフェーズを区別する
- [ ] 安定した13/14枚（または副露後の可変枚数）の牌列を選択する
- [ ] `top1MultisetExactRate`等を未見映像で継続測定する

Codex実装確認後、フェーズ区別（`HAND-002`本体）の実装箇所を特定する。

## 手牌長分類との接続方針（2026-08-12）

枚数帯6値の単一分類器を、品質分類、13–14/短手牌、短手牌内訳の階層分類へ変更した試作を実装した。詳細、教師分布、診断値、exclude再撮影方針は[手牌長分類](../手牌長分類/CHECKLIST.md)を参照する。本番`recognize_hand_frames()`への結線は未実装。

1. **副露済み推定への転用**: 枚数帯予測は副露イベントの代替ではなく、先行走査で得た副露在庫との整合制約として使う。
2. **手番内の最低サンプリング保証**: 手牌枚数と牌姿を認識できるフレームを確保できなければ、同一手番内を追加サンプリングする。excludeはこの再撮影を起動する品質ゲートとして使う。
3. **枚数仮説の限定**: 13–14なら`(13, 14)`、10–11なら`(10, 11)`、7–8なら`(7, 8)`、4–5なら`(4, 5)`を下流へ渡す。1–2、b_side、低confidenceはレビューまたは全仮説fallbackとする。

# 河に捨てられた牌の牌種を認識できる

最終更新: 2026-08-09（同一42件でテンプレート方式とHOG/colour SVMを診断比較）
対応課題: `RIVER-001`（依存: `DISC-001`, `TILE-001`）

## 完了条件

打牌イベントの正解牌を規定top-kへ保持し、手牌差分と接続できる状態にする。

## 実装（`src/mleague_haihu_creator/river_tracking.py`）

`classify_river_tile_candidate`が実際の分類エントリーポイント。検出済みの新規河牌candidateに対し、向き不明を前提に`quarter_turns=(0,1,2,3)`の4方向すべてでpatchを切り出し、汎用の`TileClassifier`プロトコルへ渡して牌種ごとの最良スコアを取る（[river_tracking.py:413-440](../../../../src/mleague_haihu_creator/river_tracking.py#L413-L440)）。呼び出し元は、単発・連続河観測CLIと`automatic_discard_tile_evaluation.classify_automatic_discard_tiles`。後者が`TileGlyphTemplateClassifier`、`TileNormalizedGlyphClassifier`、`TileTemplateClassifier`の3方式を渡し、旧42件評価を生成していた。

`TileClassifier`のscore方向は実装間で統一されていない。テンプレート3方式は小さいdistanceを良い予測として返すが、`TileHogColourSvmClassifier`は大きいprobabilityを良い予測として返す。4方向統合は最小scoreを採るため、SVMを直接渡すと最も確率の低い向きを選ぶ。今回の診断実験では本番経路を変えず、`1 - probability`へ変換するadapterを使用した（BUG-043）。

## 精度指標のスキーマ（`pipeline_stage_evaluation.py`の`discard.tileClassifiers`）

`evaluate-pipeline-stages`は`--discard-tile-evaluation <discard_tile_evaluation.json>`を受け取り、`metrics`をそのまま`discard.tileClassifiers`（分類器名→指標）として転記する。`top1EndToEndRate`が全分類器で1.0のときのみ`discard`ステージが`pass`になる（[pipeline_stage_evaluation.py:252-274](../../../../src/mleague_haihu_creator/pipeline_stage_evaluation.py#L252-L274)）。予測生成元は`automatic_discard_tile_evaluation.classify_automatic_discard_tiles`、raw事後比較は`compare_discard_tile_predictions_with_raw`、CLIは`classify-automatic-discard-tiles`と`compare-automatic-discard-tiles`である。旧成果物は`tmp/automatic_evaluation_20260726/east1_automatic_discard_tile_predictions_v1*.json`。

## 現状

東1局56打牌のうち、同一の自動変化矩形・安定after画像を持つ42件を対象に診断比較した。rawは予測生成後の事後比較だけに使用した。

- `glyph_template`: top-1 3/42、top-3 5/42（旧基準値を再現）
- `normalized_glyph`: top-1 3/42、top-3 3/42
- `face_template`: top-1 3/42、top-3 3/42
- `hog_colour_svm`: top-1 0/42、top-3 2/42
- 評価不能: 14/56（`changeCandidate`または安定afterなし）

各`discardIndex`について正解牌、各分類器のtop-k牌列、top-1/top-3/top-10正誤を成果物へ保存した。本番経路は変更していない。評価動画がSVM教師集合から除外されている来歴は旧モデルartifactにないため、未見精度ではなく当該42件限定の診断値である。

- 予測: `tmp/discard_tile_classifier_experiment_20260809/east1_predictions.json`
- raw事後比較: `tmp/discard_tile_classifier_experiment_20260809/east1_raw_evaluation.json`
- 評価成果物SHA-256: `B495AC13EA2D0D1CC04A0A6772C1585A74B0D0DFF940419F63C7442068B023A2`
- accuracy claim: `tmp/discard_tile_classifier_experiment_20260809/claim_{glyph,svm}_top{1,3}_accuracy.json`

## 仮説（未検証・要確認）

「低精度の主因がテンプレート分類器の選択であり、手牌用`TileHogColourSvmClassifier`への単純差し替えで改善する」という仮説は、当該42件では棄却された。SVMはtop-1・top-3とも最良テンプレート方式を下回った。現状のボトルネックは分類器選択だけではなく、変化矩形が正しい1牌patchになっていないこと、河特有の向き・距離・照明と手牌教師patchのdomain差を含む。次は分類器の本番差し替えではなく、同一射影への河slot正規化と1牌輪郭抽出を優先する。

## 小項目

- [ ] 打牌動作の変化矩形を牌面patchとして直接使わず、河を同一射影へ正規化して新規slotの1牌輪郭を抽出する
- [x] 同一42件・同一patch・同一raw位置比較で、現行テンプレート3方式と`TileHogColourSvmClassifier`を診断比較する（SVM top-1 0/42、top-3 2/42で単純差し替え仮説を棄却。本番経路は未変更）
- [ ] 正しい1牌patchに対するtop-1・top-3精度を再測定し、採用閾値を決定する
- [ ] 河牌の牌種候補を手牌差分の打牌候補と整合させる
- [x] `discard_tile_evaluation.json`相当の生成元を`automatic_discard_tile_evaluation.py`とCLI `classify-automatic-discard-tiles` / `compare-automatic-discard-tiles`に特定する

2026-08-09の診断比較により、呼び出し箇所と旧評価生成元を特定し、単純なSVM差し替え仮説は当該42件で棄却した。本番分類器の変更は行わない。

## Codexへの指示（2026-08-09発行）

対象: `classify_river_tile_candidate`の分類器差し替え仮説の検証。本番経路の変更ではなく、まず診断用の比較実験を行う。

### 手順

1. `classify_river_tile_candidate`（[river_tracking.py:413](../../../../src/mleague_haihu_creator/river_tracking.py#L413)）が現在どこから呼ばれ、どの`TileClassifier`実装（テンプレート方式の具体的なクラス・関数）が渡されているかを特定する。
2. ISSUE_TRACKER記載の「東1局56打牌のうち自動変化矩形がある42件、raw非参照の汎用テンプレート3方式でtop-1 3/42・最良top-3 5/42」という基準値を実際に再現した評価スクリプト・成果物を特定する（`discard_tile_evaluation.json`の生成元）。見つからない場合は、同じ42件・同じraw比較方法で新規に評価コードを書いてよいが、既存の基準値（3/42, 5/42）と比較可能な形にする。
3. 同じ42件に対し、`classify_river_tile_candidate`へ渡す分類器を`TileHogColourSvmClassifier`（凍結評価で使っている37クラスモデル）に差し替えて分類し、同じraw比較方法でtop-1・top-3を測定する。
4. 結果を報告する。改善しなかった場合もそのまま報告する（「効果なし」も有効な結果）。

### 制約

- rawとの比較は診断目的（原因調査・改善方針検討）としてのみ使用する。CLAUDE.mdの手動確認ルールに沿い、この比較結果を自動処理の入力や生成物へフィードバックしない。
- 今回は比較実験のみ。分類器を本番経路（`automatic_river_scan.py`等の実際の打牌検出パイプライン）へ実際に切り替えるかどうかは、この実験結果を見てから別途判断する。今回のスコープでは本番コードを変更しない。
- 42件のうちどのcandidateがどちらの分類器で正解/不正解だったかも記録する（総数一致だけでなく、位置単位の差分が追えるようにする）。

### 完了時に更新するもの

- 新しい評価成果物（テンプレート方式 vs `TileHogColourSvmClassifier`の比較結果）
- 本ファイルの「現状」「仮説」節を実測値で更新し、仮説が支持されたか棄却されたかを明記する。

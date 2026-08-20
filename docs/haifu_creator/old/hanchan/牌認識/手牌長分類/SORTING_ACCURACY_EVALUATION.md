# 手牌長自動仕分けの精度確認手順

## 1. 目的

手牌長自動仕分けについて、次の3つを混同せず確認する。

1. 自動仕分け成果物の件数・ファイル対応・入力不変性
2. Claudeによる目視診断
3. 独立したGround Truthを用いる正式な精度評価

本書は、特に`tmp/hand_band_auto_sort/<run_id>/`へ出力された自動仕分け結果をClaudeへ確認させる際の正本とする。

## 2. 絶対に区別する評価状態

### 2.1 機械的整合確認

プログラム出力だけで、次を確認する。

- `predictions.json.records`件数
- `high_confidence/`と`needs_review/`配下の実ファイル数
- 各レコードの`outputImage`が一意に存在すること
- `sourceImage`と`sourceSha256`が一致すること
- 入力元ファイルが処理前後で変化していないこと
- scratchが正常終了時に削除されていること

これは処理件数とファイル整合の確認であり、仕分け精度ではない。

### 2.2 AIエージェントによる目視診断

AIエージェントが画像を見て予測の妥当性を確認した結果は、原因調査・誤判定傾向の把握・改善方針の検討にだけ使う。

Claudeの目視結果から、次を報告してはならない。

- 正式な精度
- 適合率・再現率・F1
- 本番投入可否
- ゴール達成
- 教師データの確定

Claudeの結果には必ず`diagnosticOnly: true`、`goalDecisionEligible: false`を付ける。

### 2.3 正式な精度評価

保存済みの未修正自動予測と、予測を変更せず別途凍結したGround Truthをプログラムで比較する。

正式な精度として扱うには、少なくとも次が必要である。

- 評価対象集合を予測内容の確認前に固定する
- 自動予測を未修正のまま保存する
- Ground Truthの作成者、作成日時、対象集合および判定基準を記録する
- Ground Truth確定時に予測ラベルを見せない
- 評価対象を都合よく除外しない
- 判定不能数を`not_evaluable`として別計上する
- 比較をプログラムで行う
- 証拠ゲートを通す

## 3. 今回の21,684件をどう扱うか

対象runは次である。

```text
tmp/hand_band_auto_sort/20260813145408/
```

この集合には、現行モデルの学習に使用された画像または同じ旧教師資産が含まれ得る。したがって、この集合でGround Truthを確定して比較しても、呼べるのは次のいずれかに限る。

- 旧資産上の事後診断
- 学習集合を含み得る集合での再代入評価
- 新基準への移行候補の確認

次の名称では報告しない。

- 未見データ精度
- 検証データ精度
- テストデータ精度
- 本番精度
- 汎化性能

既存の`label_agreement_summary.json`は旧ラベルと予測の突合である。旧ラベルは新基準導入前の人手ラベルであり、学習にも利用され得るため、正式精度ではない。

## 4. Claudeに実施させる診断確認

### 4.1 確認対象

診断は次の2群に分ける。

#### A. 旧ラベルと予測が不一致の全件

`label_agreement_summary.json`で比較可能な7クラスについて、不一致となった全レコードを確認する。今回のrunでは`predictions.json`から次の条件で機械抽出する。

```text
oldLabel in {
  count_13_14,
  count_10_11,
  count_7_8,
  count_4_5,
  count_1_2,
  not_a_hand,
  exclude
}
AND oldLabel != destinationBand
```

`b_side`と`skip_ambiguous`は旧ラベルと予測クラスの意味が対応しないため、この不一致判定には含めない。

#### B. 旧ラベルと予測が一致したレコードの層化サンプル

一致レコードにも、旧ラベルとモデルが同時に誤っている可能性がある。そのため、不一致だけを見て終わらない。

次の層ごとに、ファイルパスのSHA-256昇順で先頭100件、100件未満なら全件を抽出する。

```text
destinationGroup × destinationBand
```

対象group:

- `high_confidence`
- `needs_review`

対象band:

- `count_13_14`
- `count_10_11`
- `count_7_8`
- `count_4_5`
- `count_1_2`
- `not_a_hand`
- `exclude`
- `unresolved`

サンプル抽出規則は確認前に固定し、画像を見てから差し替えない。

### 4.2 ブラインド化

Claudeへ見せる画像は、予測出力フォルダではなく`sourceImage`から取得する。画像名はランダムではなく、再現可能な連番または`sourceSha256`とする。

Claudeへ画像と同時に次を見せてはならない。

- `oldLabel`
- `predictedBand`
- `destinationBand`
- `destinationGroup`
- `pathConfidence`
- 各段階の確率
- 元のフォルダ名

判定完了後に、別プログラムで予測情報と結合する。これにより予測結果へ引っ張られる確認バイアスを減らす。

### 4.3 Claudeが付ける診断ラベル

各画像について、次を記録する。

```json
{
  "reviewId": "<sourceSha256または匿名ID>",
  "diagnosticLabel": "count_13_14|count_10_11|count_7_8|count_4_5|count_1_2|not_a_hand|exclude|b_side|ambiguous",
  "reasonCodes": [],
  "comment": "",
  "reviewerType": "ai_visual_diagnostic",
  "diagnosticOnly": true,
  "goalDecisionEligible": false
}
```

推奨`reasonCodes`:

- `hand_or_uniform_occlusion`
- `tile_row_partially_out_of_frame`
- `winning_or_meld_reveal`
- `gap_during_discard_or_meld`
- `not_a_hand_scene`
- `angle_b`
- `tile_count_clear`
- `tile_count_ambiguous`
- `wrong_roi`
- `other`

`ambiguous`を無理に既存クラスへ割り当てない。

### 4.4 Claude診断の集計

Claude診断では、次だけを集計する。

- 確認件数
- 診断ラベル別件数
- 予測と診断ラベルの一致・不一致件数
- `ambiguous`件数
- 誤判定と疑われる遷移の内訳
- reasonCode別件数
- 代表例の`sourceSha256`

割合を出す場合も「Claude診断サンプル内の参考比率」と明記する。「精度」という語は使わない。

## 5. 正式な精度評価の実施方法

### 5.1 評価集合

正式評価には、学習へ一度も使用していない凍結集合を使う。

プロジェクトの動画分割方針に従う場合は、次を維持する。

- レギュラーシーズン: 学習
- セミファイナル: 検証
- ファイナル16半荘: 最終テスト

最終テスト集合は、モデル、閾値、ROI、分類基準を確定するまで開封しない。一度結果を見て改修へ使った集合は、以後は開発既知データとして扱い、最終テストへ戻さない。

### 5.2 Ground Truthのクラス

正本の13分類でGround Truthを作る。

```text
count_13_14_a / count_10_11_a / count_7_8_a / count_4_5_a / count_1_2_a
count_13_14_b / count_10_11_b / count_7_8_b / count_4_5_b / count_1_2_b
exclude_a / exclude_b
not_a_hand
ambiguous
```

現行モデルはA/Bを区別しないため、現行7クラス評価では比較時だけ次へ畳み込む。

```text
count_*_a, count_*_b -> count_*
exclude_a, exclude_b -> exclude
not_a_hand          -> not_a_hand
ambiguous           -> not_evaluable
```

この変換は評価開始前に固定し、結果を見て変更しない。

### 5.3 評価単位と分母

評価単位は`predictions.json.records`の1レコード、すなわち1枚の元スナップショットとする。

- Ground Truthが7クラスへ畳み込み可能: `evaluable`
- Ground Truthが`ambiguous`: `not_evaluable`
- 自動予測が`unresolved`でGround Truthがevaluable: 不正解
- `needs_review`でも`predictedBand`がある: その予測クラスを評価対象に含める
- ファイル欠損・処理例外: 自動処理失敗として別計上し、黙って分母から除外しない

### 5.4 必須指標

最低限、次を機械集計する。

- 全体Top-1 accuracy: `correct / evaluable`
- `not_evaluable`
- 自動処理失敗数
- 7クラスのconfusion matrix
- クラス別precision / recall / F1 / support
- macro-F1
- weighted-F1
- `high_confidence`のcoverage: `high_confidence / 全自動予測`
- `high_confidence`内accuracy
- `needs_review`内accuracy
- band別かつconfidence区分別の件数

`count_1_2`が0件の場合は、0%ではなくsupport 0・評価不能として扱う。

### 5.5 来歴として必ず保存する項目

評価成果物には最低限、次を保存する。

```json
{
  "predictionArtifactPath": "...",
  "predictionArtifactSha256": "...",
  "groundTruthPath": "...",
  "groundTruthSha256": "...",
  "groundTruthFrozenAt": "...",
  "groundTruthCreatedBy": "...",
  "targetSetFrozenBeforeReview": true,
  "automaticPredictionsModified": false,
  "trainingOverlapCount": 0,
  "manualGroundTruthUsed": true,
  "aiVisualJudgementUsedAsGroundTruth": false,
  "automaticEvaluationEligible": true,
  "goalDecisionEligible": false
}
```

最終テストの受入条件まで事前定義され、すべて満たす場合だけ`goalDecisionEligible`をtrueにできる。

## 6. Claudeへの作業指示テンプレート

```text
対象:
tmp/hand_band_auto_sort/<run_id>/predictions.json

目的:
手牌長自動仕分けの誤判定傾向を診断する。正式な精度評価や教師データ確定は行わない。

必須ルール:
1. docs/haifu_creator/hanchan/牌認識/手牌長分類/SORTING_ACCURACY_EVALUATION.mdを全文読む。
2. predictions.json、label_agreement_summary.json、source_integrity.jsonを読み、元の自動出力は変更しない。
3. 旧ラベルと予測が不一致の比較可能7クラス全件を対象にする。
4. 一致レコードもdestinationGroup×destinationBandごとに、sourceRelativePathのSHA-256昇順で最大100件を抽出する。
5. 確認画像はsourceImageから匿名ID付きで用意し、判定時には旧ラベル・予測・confidenceを見ない。
6. AI目視結果はdiagnosticOnly=true、goalDecisionEligible=falseとして別JSONへ保存する。
7. ambiguousを無理に既存クラスへ割り当てない。
8. 元画像、自動予測、既存教師フォルダを移動・改名・削除しない。
9. 結果は「Claude診断サンプル内の参考比率」として報告し、「精度」「検証済み」「Done」と呼ばない。
10. 実装・追加調査へ勝手に進まず、診断結果と誤り傾向だけを報告する。

出力先:
tmp/hand_band_auto_sort/<run_id>/claude_diagnostic/

出力:
- review_set.json
- blinded_review.json
- diagnostic_comparison.json
- summary.md
```

## 7. 禁止事項

- 予測フォルダを直接見ながら正解ラベルを付ける
- Claudeの目視ラベルを正式Ground Truthまたは教師データとして採用する
- 自動予測JSONを目視結果で上書きする
- 正しかった画像だけを分母へ入れる
- `skip_ambiguous`や`needs_review`を説明なく除外する
- 学習済み画像上の結果を未見データ精度と呼ぶ
- 旧ラベル一致率を正式精度と呼ぶ
- 目視した印象だけで本番投入可否を決める

## 8. 今回の確認で期待する成果

Claudeへ任せる今回の確認で得るものは、次に限定する。

- 旧ラベルとモデル予測が食い違う原因候補
- 一致レコードにも共通誤りがないかの診断
- `exclude`、枚数帯、アングルB、ROI誤検出ごとの傾向
- 次に人が優先確認すべき画像の`sourceSha256`一覧

正式な汎化精度は、別途、未学習かつ事前凍結したセミファイナルまたはファイナルの評価集合で測定する。

# 牌譜生成パイプライン段階別評価

## 目的

最終牌譜の一致・不一致だけで評価せず、最初に破綻した工程を次の6段階から特定する。

1. 牌切り出し
2. 単牌分類
3. 手牌構築
4. 捨て牌構築
5. 手番特定
6. 牌譜復元

各段階は`evaluated`、`partially_evaluated`、`not_evaluable`で評価可能性を明示する。正解情報がないものを0%として扱わない。

## 学習済み分類器

教師画像から本番用HOG＋色特徴RBF SVMを生成する。

```powershell
$env:PYTHONPATH='src'
python -m mleague_haihu_creator train-hand-tile-classifier `
  --root training_data\tile_candidates\train `
  --output models\hand_tile_hog_colour_svm.joblib
```

手牌認識では、生成済みモデルを明示して使用する。

```powershell
python -m mleague_haihu_creator recognize `
  --shots <shot_index.json> `
  --round-id <round_id> `
  --classifier hog-colour-svm `
  --model models\hand_tile_hog_colour_svm.joblib `
  --diagnostic-dir tmp\pipeline_evaluation\hand_tile_crops `
  --output <recognition.json>
```

モデル生成後に追加された教師画像は自動反映されない。評価時はモデルを固定し、評価終了後に対象動画の画像を教師データへ追加する。

`--diagnostic-dir`には、分類器へ実際に渡した単牌RGB配列をそのまま保存する。再切り出し画像ではない。ファイル名は`000001_3m1m2m.png`のように、通番とTop-1～Top-3を表す。

同じディレクトリの`predictions.jsonl`には、次を保持する。

- 通番と画像名
- 画像SHA-256
- `observationRef`
- 元フレームとフレーム番号
- 想定手牌枚数
- 牌位置
- Top-1～Top-3の牌種とスコア
- 手動正解ラベル用の空欄

これにより、画像が単牌として正しく切り出されているかと、その画像に対する分類結果を1対1で再鑑できる。診断画像と手動ラベルは自動出力の補正には使用しない。

## 段階別レポート

```powershell
python -m mleague_haihu_creator evaluate-pipeline-stages `
  --recognition <recognition.json> `
  --grouped-events <grouped_events.json> `
  --automatic-discards <automatic_discards.json> `
  --discard-actor-evaluation <discard_actor_evaluation.json> `
  --discard-tile-evaluation <discard_tile_evaluation.json> `
  --reconstructed <reconstructed.json> `
  --ground-truth <diagnostic_ground_truth.json> `
  --output <pipeline_stage_evaluation.json>
```

存在しないartifactの引数は省略できる。その段階は`not_evaluable`となり、生成件数だけを事実として保持する。

## 手牌診断用Ground Truth

Ground Truthは自動生成結果を凍結した後の比較にのみ使用する。生成処理への補正入力には使用しない。

```json
{
  "schemaVersion": 1,
  "artifactType": "pipeline_diagnostic_ground_truth",
  "handObservations": [
    {
      "observationRef": "shot-0001",
      "visibleTileCount": 14,
      "splitValid": true,
      "visibleTiles": [11, 11, 13, 14, 15, 22, 23, 24, 31, 32, 33, 41, 41, 47],
      "positionTiles": [11, 11, 13, 14, 15, 22, 23, 24, 31, 32, 33, 41, 41, 47]
    }
  ]
}
```

- `visibleTiles`は順序を無視した手牌多重集合の評価に使用する。
- `splitValid`は、期待枚数の単牌cropが見切れ・複数牌混在なしで切り出されているかの比較に使用する。省略時は期待枚数の分割候補が存在するかだけを評価する。
- `positionTiles`は自動分割された各位置の分類評価に使用する。位置対応を確認できない場合は省略し、単牌分類を`not_evaluable`または`partially_evaluated`とする。
- 期待枚数に対応する自動分割候補が存在しない場合は、分類失敗ではなく切り出し失敗として計上する。

## 解釈

- `tileExtraction`失敗: ROI、牌列検出、単牌分割を改善する。
- `tileClassification`失敗: 前処理、分類器または教師データを改善する。
- 単牌分類成功かつ`handConstruction`失敗: 複数フレーム統合、枚数推定、ツモ牌分離を改善する。
- 河の枚数・牌種が正しく`turnIdentification`失敗: 人物識別、副露補正、手番遷移を改善する。
- 観測段階が正しく`haifuReconstruction`失敗: 復元・検証・出力処理を改善する。

`firstUnresolvedOrFailedStage`は最初の未評価、部分評価または失敗工程を示す。これは改善候補の案内であり、後段の失敗原因を自動的に断定するものではない。

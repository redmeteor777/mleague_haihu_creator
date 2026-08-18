# 手牌長教師データ・自動仕分けリアルタイム監視

## 1. 目的

次を定期的に再集計し、ターミナルへ表示する。

- 確定教師データ13フォルダの現在枚数
- 全`tmp/hand_band_auto_sort/<run_id>/`をマージした自動仕分けフォルダの現在残数
- 自動仕分け先から教師データへ移動された画像の旧7クラス単位の診断的一致率
- 削除・所在不明、コピー残り、教師ラベル競合および複数run重複

実装は[`tools/monitor_hand_band_sorting.py`](../../../../../tools/monitor_hand_band_sorting.py)に置く。

2%刻みの現行`hierarchical_predictions.json`を、縦軸=確信度帯、横軸=枚数帯
（A/B合算）で監視する場合は、次の専用スクリプトを使う。

```powershell
python tools\monitor_hand_band_confidence_matrix.py
```

既定では`tmp/hand_band_auto_sort/`配下のうち、
`hierarchical_predictions.json`を持つ名前順で最新のrunだけを対象とする。
runを固定する場合は次のように指定する。

```powershell
python tools\monitor_hand_band_confidence_matrix.py `
  --run-root tmp\hand_band_auto_sort\20260815173407
```

表示は1つの表にまとめる。行は確信度帯、列は次の8分類である。

```text
13-14 / 10-11 / 7-8 / 4-5 / 1-2 / exclude / not-hand / unresolved
```

各セルは`残枚数|移動済み診断一致率%`で表示する。たとえば`49|87.5`は、
そのフォルダに49枚残り、教師フォルダへ移動済みの判定可能画像に対する
診断的一致率が87.5%であることを表す。移動済み判定可能画像がなければ`49|-`となる。

全8分類を合計して予測レコードが0件の確信度帯は、ターミナル表示だけ省略する。
JSON snapshotにはゼロ件帯も残す。

`count_*_a`と`count_*_b`は同じ枚数列へ合算する。
`exclude`、`not_a_hand`、`unresolved`は枚数ではないが、1画面で確認できるよう同じ横一列へ併記する。
移動済み画像だけを人手確定先と事後比較する値なので、未見データ精度や本番精度には使用しない。
`--once`、`--interval`、`--no-clear`、`--json-output`は既存監視と同じ意味で使える。

## 2. 起動方法

プロジェクトルートで実行する。

```powershell
python tools\monitor_hand_band_sorting.py
```

既定では5秒待機して再集計し、同じターミナル表示を更新する。停止は`Ctrl+C`。

一度だけ集計する場合:

```powershell
python tools\monitor_hand_band_sorting.py --once
```

更新間隔を10秒にする場合:

```powershell
python tools\monitor_hand_band_sorting.py --interval 10
```

画面を消去せず、各回の結果をログとして積み上げる場合:

```powershell
python tools\monitor_hand_band_sorting.py --no-clear --interval 10
```

同時に最新snapshotをJSONへ保存する場合:

```powershell
python tools\monitor_hand_band_sorting.py `
  --json-output tmp\hand_band_monitor\latest.json
```

常駐実行は前景で行う。バックグラウンドへdetachしない。

## 3. 教師データ枚数

次の正本13フォルダを再帰走査し、画像ファイルを数える。

```text
training_data/hand_band/
  count_13_14_a/ count_10_11_a/ count_7_8_a/ count_4_5_a/ count_1_2_a/
  count_13_14_b/ count_10_11_b/ count_7_8_b/ count_4_5_b/ count_1_2_b/
  exclude_a/ exclude_b/
  not_a_hand/
```

正本にないディレクトリが存在する場合は`Unknown training directories`へ表示し、暗黙に教師データへ含めない。

## 4. 自動仕分け残数

`tmp/hand_band_auto_sort/`直下にある全runフォルダについて、次を物理ファイルから合算する。

```text
high_confidence/<band>/
needs_review/<band>/
```

bandは`PREDICTION_BANDS`（旧7クラス相当）と`unresolved`である。`--angle-strategy`をA/B対応（`nameplate`・`roi_cascade`・`participant_roi_cascade`・`participant_nameplate`）で実行したrunの`predictions.json`は`destinationBand`が`count_10_11_a`等の12クラス＋`not_a_hand`＋`unresolved`（`ANGLE_DESTINATION_BANDS`）になり、この一覧に含まれない。本監視ツールは現時点でこの命名をbandとして受け付けず、該当runを読むと`_analyse_records`が`unknown prediction destination`で例外終了する（未解決、詳細と修正方針は[BUG_KNOWLEDGE_BASE.md](../../../BUG_KNOWLEDGE_BASE.md)のBUG-058を参照）。

`predictions.json`がないrunは、移動追跡の来歴を持たないため予測集計から除外し、run名を警告表示する。物理画像があれば残数には計上される。

## 5. 移動済み判定

各`predictions.json.records`について次を確認する。

1. レコードの`outputImage`が現在も存在するか
2. `sourceSha256`と同じSHA-256を持つ画像が教師フォルダに存在するか

状態は次のように分ける。

| 状態 | 条件 | 正誤分母 |
|---|---|---|
| `remaining` | 自動仕分け先に存在し、教師にはない | 含めない |
| `movedEvaluable` | 自動仕分け先から消え、教師側に一意な旧7クラス対応で存在 | 含める |
| `copiedToTrainingButStillPresent` | 自動仕分け先と教師側の両方に存在 | 含めない |
| `removedButNotInTraining` | 自動仕分け先にも教師側にも存在しない | 含めない |
| `trainingLabelConflict` | 同じSHAが旧7クラス上で異なる複数教師ラベルに存在 | 含めない |

ファイル名ではなくSHA-256で追跡するため、教師フォルダへ移動する際に改名されても対応できる。

## 6. A/Bラベルの比較方法

自動仕分けモデル自体は`participant_nameplate`等のA/B対応`--angle-strategy`実行時にA/Bを予測する（`docs/haifu_creator/hanchan/牌認識/手牌領域切り出し/CHECKLIST.md`「A/B画角判定の実装順」参照）。ただし本監視ツールが折り畳むのは**教師フォルダ側のラベル**（`collapse_training_label()`、`_analyse_records`内の`sha_labels`比較）だけであり、`predictions.json`の`destinationBand`自体（4節参照）は畳み込まない。

```text
教師ラベル（畳み込み対象）:
count_*_a / count_*_b -> count_*
exclude_a / exclude_b -> exclude
not_a_hand            -> not_a_hand

destinationBand（畳み込まない・PREDICTION_BANDS外なら例外）:
count_*_a / count_*_b はそのまま。PREDICTION_BANDSに存在しないため4節の例外が発生する。
```

したがって、この監視値はアングルA/B識別精度を評価しないだけでなく、A/B対応`--angle-strategy`で生成したrunをそのまま監視対象にできない。角度非対応（`angle_aware=False`、旧`nameplate`以前）runの旧7クラス`destinationBand`に対してのみ動作する。

## 7. 診断的一致率

各元自動仕分けフォルダについて、次を計算する。

```text
movedAccuracy = correct / movedEvaluable
```

表示単位は次である。

```text
destinationGroup / destinationBand
```

例:

```text
high_confidence/count_10_11
needs_review/exclude
```

これは、人手で教師フォルダへ移動された結果との事後比較である。学習画像を含み得るうえ、人が確認して移動した画像だけが分母となるため、未見データ精度・本番精度・正式なモデル精度とは呼ばない。

## 8. 複数runのマージ

全runの`predictions.json.records`をレコード単位でマージする。同じ画像が複数runに含まれる場合も、各runの予測結果としてそれぞれ計上する。

二重加重を把握できるよう、次を併記する。

- `Prediction records`: 全runの総レコード数
- `unique SHA`: `sourceSha256`単位のユニーク画像数
- `duplicate records across runs`: 両者の差

モデル間比較を目的とする複数runが混在した場合、レコード単位の総合一致率だけでモデル性能を判断しない。run別比較が必要な場合は別評価成果物を作る。

## 9. 表示列

| 列 | 意味 |
|---|---|
| `moved` | 正誤判定可能な移動済み件数 |
| `ok` | 教師ラベルを旧7クラスへ畳み込んだ結果と予測が一致 |
| `ng` | 同結果と予測が不一致 |
| `acc` | `ok / moved`。診断的一致率 |
| `remain` | 自動仕分け先に残っている件数 |
| `lost` | 自動仕分け先から消え、教師側にもない件数 |
| `copy` | 自動仕分け先と教師側の両方に存在する件数 |
| `conf` | 同一SHAが異なる旧7クラス教師ラベルに存在する件数 |

`lost`または`conf`が1件以上なら、正誤率より先に所在・教師ラベルを確認する。

## 10. 性能と更新反映

初回走査では教師画像のSHA-256索引を作るため時間がかかる。常駐中はファイルサイズと最終更新時刻が変わらない画像のSHA、および変更されていない`predictions.json`の解析結果をキャッシュする。

次は次周期に自動反映される。

- 教師フォルダへの画像追加・移動・削除
- 自動仕分けフォルダからの画像移動・削除
- 新しいrunと`predictions.json`の追加
- 既存`predictions.json`の更新

監視スクリプトは画像の移動・分類・削除を行わず、読み取りとターミナル表示だけを行う。`--json-output`指定時だけ、指定したJSONを更新する。

# 手牌画像の品質と枚数帯を分類できる

最終更新: 2026-08-12（階層分類器の試作、事後診断、本番結線監査を反映）

対応課題: `HAND-001`, `HAND-002`

## 目的

手牌候補画像を次の順に分類し、本番の牌分割で試す枚数仮説を絞る。

1. `有効な手牌 / not_a_hand / exclude`
2. 有効な手牌を`13–14枚 / 短い手牌`に分類する
3. 短い手牌を`10–11 / 7–8 / 4–5`へ分類する

本機能が出すのは正確な1枚数ではなく枚数帯である。たとえば`count_10_11`なら、下流の`recognize_hand_frames()`へ`expected_tile_counts=(10, 11)`を渡すための前段ゲートとして使う。

`count_1_2`は教師0件のため現行モデルでは予測できない。4副露または手牌アングルB（`b_side`）は安全側に倒して`needs_review`とする。

## 仮実装

- 学習: [`tools/train_hierarchical_hand_band_classifier.py`](../../../../../tools/train_hierarchical_hand_band_classifier.py)
- 推論: [`tools/classify_hand_candidates_hierarchical.py`](../../../../../tools/classify_hand_candidates_hierarchical.py)
- モデル: `tmp/hand_band_classifier/hierarchical_hand_band_classifier_20260811.joblib`
- モデルSHA-256: `23c1802cc27b95c5a805805974e516865f59bb9cacd74cff615bd5ac9b6b72a4`

同じ手牌行特徴量から、品質3クラス、13–14/短手牌の二値、短手牌3クラスの3モデルを学習する。各画像について、通過した全段階の確率、選択クラス、経路内の最小確率（`pathConfidence`）をJSONへ残す。`pathConfidence >= 0.95`を`high_confidence`、未満を`needs_review`へ送る。

学習時の人手分類済み教師は6,566件だった。

| 教師クラス | 件数 |
|---|---:|
| 13–14 | 1,684 |
| 10–11 | 1,372 |
| 7–8 | 829 |
| 4–5 | 118 |
| 1–2 | 0 |
| not_a_hand | 759 |
| exclude | 1,804 |

`b_side`、`skip_ambiguous`、`_unsorted`は教師に使用していない。

## 12,191候補への試行

`tmp/post_meld_hand_candidates/20260811_catalog16/hierarchical_predictions.json`へ未修正の予測を保存した（SHA-256: `cd61414c7d88e395941976f33eaaa6191c4d75a94de4480b843b9e48bbd30ae8`）。

| 予測クラス | high | needs_review |
|---|---:|---:|
| 13–14 | 2,575 | 4,672 |
| 10–11 | 194 | 490 |
| 7–8 | 4 | 76 |
| 4–5 | 1 | 28 |
| 1–2 | 0 | 0 |
| not_a_hand | 42 | 256 |
| exclude | 720 | 3,133 |
| 合計 | 3,536 | 8,655 |

同一12,191件で0.95以上となった候補は、旧単一6クラス方式1,960件、階層方式3,536件だった。これは自動処理候補の範囲比較であり、精度改善の証拠ではない。

## 予測後の人手仕分けとの診断比較

2026-08-12時点で、予測12,191件のうち1,431件が`count_* / not_a_hand / exclude`へ人手仕分けされ、事後比較可能だった。`skip_ambiguous=7,976`、`b_side=209`、自動仕分けフォルダに残った未レビュー13–14 high 2,575件は評価不能として分母から除外した。所在不明・重複は0件。

全クラス一致は1,304/1,431（91.13%）だった。ただし、これは予測後の手動仕分けであり、独立かつ事前凍結されたGround Truthではない。skipを除いた選択済み部分集合でもあるため、全候補の正式精度または本番投入可否の根拠には使わない。

### exclude診断

| 対象 | TP / exclude予測 | 適合率 | TP / 実際のexclude | 再現率 |
|---|---:|---:|---:|---:|
| high由来 | 690/720 | 95.83% | 690/690 | 100% |
| needs_review由来 | 376/467 | 80.51% | 376/379 | 99.21% |
| 合計 | 1,066/1,187 | 89.81% | 1,066/1,069 | 99.72% |

high excludeの誤判定30件は、13–14が23件、7–8が6件、10–11が1件だった。needs_review excludeの誤判定91件は、13–14が66件、7–8が20件、10–11が5件だった。

## excludeの運用方針

excludeは最終的な手牌長ラベルではなく、より明瞭な画像を取り直す品質ゲートとして使う。

1. exclude判定を受けた画像は破棄せず、同一手番内の周辺時刻から別フレームを取得する
2. 別フレームを品質分類へ再投入する
3. 有効な手牌になれば枚数帯分類へ進む
4. 上限回数まですべてexcludeなら`needs_review`へ送る
5. 元画像、再取得画像、時刻差、試行回数、各段階のproba、最終採用理由を成果物へ残す

この用途では多少の13–14巻き込みを許容する。誤って情報を捨てるのではなく再撮影へ回すためである。無限再試行を防ぐため、試行回数は有限とする。

## 本番結線状態

監査結果は`tmp/hierarchical_hand_length_wiring_audit.json`（SHA-256: `5d80b93dd5e2df92592c182b44fd5eb2735676ccc0895faf92c61cdc98e800f9`）。claim verifierは`observed`としてPASSした。

- `src/mleague_haihu_creator/`から階層分類器への参照: 0件
- 枚数帯から`expected_tile_counts`への変換: 未接続
- exclude時の周辺フレーム再取得: 未実装
- 本番成果物への段階別proba・再試行履歴保存: 未実装
- 現行モデル: `productionInputEligible=false`

したがって、手牌長分類の部品は仮実装済みだが、本番パイプラインには未接続である。

## 小項目

- [x] 品質、13–14/短手牌、短手牌内訳の階層モデルを試作する
- [x] 各段階のprobaと経路confidenceをJSONへ保存する
- [ ] （診断実施済み・正式評価未検証）12,191候補へ適用し、同一候補で旧単一モデルとのcoverageを比較する
- [ ] （診断実施済み・正式評価未検証）予測後の人手仕分けとの診断比較を行い、評価不能件数を分離する
- [x] excludeを再撮影ゲートとして扱う運用方針を決める
- [ ] 推論インターフェースを`src/`へ移す
- [ ] 枚数帯を`expected_tile_counts`へ変換して`recognize_hand_frames()`へ渡す
- [ ] exclude時の有限回再撮影を実装する
- [ ] `count_1_2`と`b_side`を安全にレビューへ送る
- [ ] 機能フラグOFFを既定として診断接続する
- [ ] 独立・事前凍結Ground Truthで枚数帯別精度とcoverageを評価する

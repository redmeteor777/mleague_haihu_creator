# 手牌画像の品質と枚数帯を分類できる

最終更新: 2026-08-15（現行13フォルダ学習・A/B対応推論・旧サンプル資産削除を反映）

対応課題: `HAND-001`, `HAND-002`

## 目的

手牌候補画像を次の順に分類し、本番の牌分割で試す枚数仮説を絞る。

1. `有効な手牌 / not_a_hand / exclude`
2. 有効な手牌を`13–14枚 / 短い手牌`に分類する
3. 短い手牌を`10–11 / 7–8 / 4–5`へ分類する

本機能が出すのは正確な1枚数ではなく枚数帯である。たとえば`count_10_11`なら、下流の`recognize_hand_frames()`へ`expected_tile_counts=(10, 11)`を渡すための前段ゲートとして使う。

`count_1_2`は教師0件のため現行モデルでは予測できない。4副露または手牌アングルB（`b_side`）は安全側に倒して`needs_review`とする。

## この文書が管理する正本

手牌長分類について、次の情報は本書を正本（SSOT）とする。

- 確定教師データのクラス名と配置先
- 未分類候補と自動仕分け結果の配置先
- 学習時と推論時にモデルへ渡す画像の契約
- アングルA/Bをどの段階で分岐・合流させるか

他文書に旧7クラスの`tmp/hand_label_material/sort_by_count/`や過去の診断出力パスが記載されていても、それらは移行前資産または当時の実験記録であり、現在のフォルダ仕様を定義しない。

## 入力画像の契約

### 教師フォルダへ格納する画像

`training_data/hand_band/`の13クラスフォルダへ格納する単位は、放送画面から得た**元の手牌候補スナップショット**である。現行資産では原則として`480x270`の画像を指すが、解像度そのものをクラス条件にはしない。

次の画像を教師フォルダへ格納してはならない。

- 人が手牌部分だけを切り抜いた画像
- プログラムが生成した品質判定用ROIまたは枚数判定用ROI
- 元画像、旧ROI、新ROIを横に並べた診断用比較画像
- コンタクトシート、注釈線または見出しを合成した画像

理由は、学習時と推論時に同じ前処理を必ず通すためである。ROIは教師データそのものではなく、元スナップショットから共通前処理が都度生成する中間データとして扱う。

### 共通前処理

学習と推論は、どちらも`src/mleague_haihu_creator/hand_band.py`の`build_hand_band_model_input_from_path()`を入口とする。入口へ渡すのは上記の元スナップショットであり、内部で次の2入力を別々に生成する。

1. `quality_row_rgb`: `valid_hand / not_a_hand / exclude`を判定するための広い手牌候補ROI
2. `length_row_rgb`: 枚数帯を判定するため、画角別探索帯、左右ガード、透視補正および手牌行検出を適用したROI

`not_a_hand`および`exclude`の学習では品質段だけを使い、枚数帯ROIを必須としない。正常系10クラスでは品質段と枚数帯段の両方を使う。

アングルA/Bの分岐は、画角依存のROIを生成する前に行い、判定したアングルを最終クラス名まで保持する。分岐判定そのものの設計は[../手牌領域切り出し/ANGLE_ROUTER_DESIGN.md](../手牌領域切り出し/ANGLE_ROUTER_DESIGN.md)を参照する。対局者・確認済み左利き属性・物理ネームプレートを統合する共通上位ルータは自動仕分けの`participant_nameplate`経路まで実装済みである。A/Bそれぞれの画角別プロファイルから正規化ROIを生成した後、共通の品質・枚数帯分類へ合流する。物理ネームプレートを確定できない場合は`not_a_hand`へ送り、枚数帯モデルのA/B両ROI比較で強制決定しない。本番牌譜パイプラインへの接続と独立実画像評価は未実装である。

### 自動仕分けへ渡す画像

自動仕分けの入力も、教師と同じ元スナップショットである。現行CLIの`--input-dir`は、その直下にある画像ファイルだけを読み、サブフォルダを再帰走査しない。出力先へ移す画像もROIではなく同じ元スナップショットとし、予測クラス、各段の確率、`pathConfidence`および出力先はJSONへ保存する。

## 教師データの仕分け基準（2026-08-13）

本節は手牌長類推モデル（本チェックリストが扱う階層分類器）の教師データ仕分け基準を定める。牌種類推モデル（[../牌種分類器/CHECKLIST.md](../牌種分類器/CHECKLIST.md)が扱う別モデル）の教師データ仕分け基準は対象外。

### 正常系教師データ

次をすべて満たす画像を正常系教師データとする。

- 手牌が明瞭かつ全体を俯瞰できること
- 手牌と選手の手・ユニフォーム等がかぶっていないこと
- 和了、副露による倒牌を含む場面でないこと
- 副露、打牌などにより手牌の中にスキマがないこと

正常系教師データは、アングルA／アングルBそれぞれについて枚数帯（13–14／10–11／7–8／4–5／1–2）で分類し、次の10フォルダへ仕分ける。

| アングル | 13–14枚 | 10–11枚 | 7–8枚 | 4–5枚 | 1–2枚 |
|---|---|---|---|---|---|
| A | `count_13_14_a` | `count_10_11_a` | `count_7_8_a` | `count_4_5_a` | `count_1_2_a` |
| B | `count_13_14_b` | `count_10_11_b` | `count_7_8_b` | `count_4_5_b` | `count_1_2_b` |

### 除外系教師データ

次のいずれかを満たす画像を除外系教師データとする。

- 手牌が不明瞭であること
- 手牌と選手の手・ユニフォーム等がかぶっていること
- 和了・副露により倒牌を含む場面であること
- 副露・打牌などにより手牌の中にスキマがあること

除外系教師データは、アングルA／アングルBそれぞれについて次の2フォルダへ仕分ける。

| アングル | フォルダ |
|---|---|
| A | `exclude_a` |
| B | `exclude_b` |

### 手牌対象外系教師データ

正常系・除外系のいずれにも該当しない画像（手牌そのものが画面に映っていない等）を手牌対象外系教師データとする。アングルによる分類は行わず、`not_a_hand`の1フォルダへ仕分ける。

### 確定教師データの配置先（2026-08-13決定）

確定済みの教師データ（上記13分類）は、今後`training_data/hand_band/`直下にフラットに配置する。`tmp/`配下は一時ファイル・中間成果物専用（`CLAUDE.md`「一時ファイル・テスト出力先の限定」）であり、確定教師データの恒久置き場ではないため、既存の`training_data/tile_candidates/`（牌種類推モデルの教師データ）と同階層に並べる。

```text
training_data/hand_band/
  count_13_14_a/  count_10_11_a/  count_7_8_a/  count_4_5_a/  count_1_2_a/   # 正常系・アングルA
  count_13_14_b/  count_10_11_b/  count_7_8_b/  count_4_5_b/  count_1_2_b/   # 正常系・アングルB
  exclude_a/  exclude_b/                                                     # 除外系
  not_a_hand/                                                                # 手牌対象外系
```

分類未確定の候補（現行の`tmp/hand_label_material/sort_by_count/skip_ambiguous/`・`_unsorted/`）は、上記13分類のいずれかへ仕分けられるまでは引き続き`tmp/`配下の一時置き場に置く。仕分けが確定した時点で`training_data/hand_band/`へ移動する。

### 自動仕分け（予測）データの出力先（2026-08-13決定）

モデルによる自動仕分け結果（人手未レビュー、確定教師データではない）は、実行ごとに独立したタイムスタンプ付きフォルダへ出力する。同日中に複数回バッチ実行しても互いを上書きしないよう、秒まで含める。

```text
tmp/hand_band_auto_sort/<YYYYMMDDHHmmss>/
  high_confidence/<クラスフォルダ>/   # pathConfidence >= 0.95
  needs_review/<クラスフォルダ>/      # pathConfidence < 0.95
```

確信度分布を人手確認する再仕分けでは、`--confidence-bin-width-percent 2`を指定し、次の構造を使用できる。区間は下端を含み上端を含まない。確信度`1.0`は`confidence_98_100`、確信度を算出できない候補は`confidence_unavailable`へ送る。

```text
tmp/hand_band_auto_sort/<YYYYMMDDHHmmss>/
  confidence_00_02/<クラスフォルダ>/
  confidence_02_04/<クラスフォルダ>/
  ...
  confidence_98_100/<クラスフォルダ>/
  confidence_unavailable/<クラスフォルダ>/
```

`<クラスフォルダ>`は教師データ相当のフォルダ構成（[確定教師データの配置先](#確定教師データの配置先2026-08-13決定)の13フォルダ）と同じ名前を使う。現行の診断用推論ツールはA/B画角をルーティングし、正常系5帯と`exclude`を`_a`/`_b`サフィックス付きで出力し、手牌対象外は共通の`not_a_hand`へ出力する。対局者台帳を解決できない場合など、画角を安全に確定できない入力は`unresolved`へ送る。

自動仕分け結果は`tmp/`配下にとどまる限り教師データではない。人手レビューで13分類のいずれかに確定した画像だけを`training_data/hand_band/`へ移す。

### 自動仕分け残置物の待避先（2026-08-16決定）

`training_data/hand_band/`直下に、上記13分類とは別に`skip/`フォルダを置く。`skip/`は確定教師データの13分類に含まれず、`tools/train_hierarchical_hand_band_classifier.py`の`TRAINING_FOLDER_TO_BASE_CLASS`にも含まれないため、学習には一切使用されない。

用途は、`tmp/hand_band_auto_sort/<run_id>/`配下の自動仕分け結果のうち、教師データとして確定させないが`tmp/`のライフサイクル（整理・削除対象）を超えて保持したい残置物を貯める恒久的な待避先である。`skip/`へ移動した画像は自動予測の未修正出力のままであり、人手レビューによる確定教師データへの昇格を意味しない。今後の自動仕分け実行でも、教師データへ確定しない残置物は同様に`skip/`へ蓄積する運用とする。

- 2026-08-16: `tmp/hand_band_auto_sort/20260816002550/`配下の`exclude_a`予測（自動仕分け未修正、レビュー未実施）を`skip/`へ移動した。

### 現行データとの関係（棚卸Phase 1完了・実移行は未着手）

`tmp/hand_label_material/sort_by_count/`（21,684件）の棚卸を実施した。

- Manifest: `tmp/hand_band_inventory_20260813101105/manifest.json`（旧ラベル別内訳: `count_13_14` 1,773 / `count_10_11` 1,574 / `count_7_8` 858 / `count_4_5` 143 / `count_1_2` 0 / `not_a_hand` 776 / `exclude` 2,873 / `b_side` 766 / `skip_ambiguous` 12,921。完全重複0グループ、近接重複候補390グループ21,657件、デコード不能0件、寸法違反（480x270以外）0件）
- 仮仕分けscaffold: `tmp/hand_band_migration_20260813101145/staging/`（コピー21,684/21,684、混入除外0、完全重複抑止0。バケット内訳は`staging_summary.json`参照。`count_13_14`→`count_13_14_a`等、`b_side`→`b_side_pending_count_review`、`skip_ambiguous`→`pending_review`へ機械的に仮配置。`_b`系枚数帯フォルダと`exclude_b`は空）
- 元資産（`tmp/hand_label_material/sort_by_count/`）は無変更（`source_integrity.json`でSHA-256突合、21,684件中変化0件）
- 検証: 単体テスト追加済み、`python -m pytest`全513件成功（このタスクをきっかけに発覚したpytest一時ディレクトリのクロスセッションACL問題はBUG-049へ記載し、恒久修正済み）

**未着手（別チケット）**: `tmp/hand_band_migration_20260813101145/staging/`配下のアングルA/B確認・exclude基準の再確認（人手判断）、確認済みデータの`training_data/hand_band/`への投入、旧`tmp/hand_label_material/sort_by_count/`のアーカイブまたは削除。

### 現行ツールとの接続状況（2026-08-15更新）

`tools/train_hierarchical_hand_band_classifier.py`の既定入力は`training_data/hand_band/`であり、本書で定めた13フォルダを検証して読み込む。`_a`/`_b`の各フォルダは、画角別ROIを生成したうえで共通の基底クラス（`count_13_14`等）へ対応付けて学習する。

`tools/classify_hand_candidates_hierarchical.py`は、A/B画角別ROI、参加選手によるB候補ゲート、画角サフィックス付き出力先を扱える。自動仕分け出力は`tmp/hand_band_auto_sort/<YYYYMMDDHHmmss>/`を使用する。

ただし、このツール経路は本番の半荘解析パイプラインへ未接続である。現時点で成立しているのは、教師データからの学習と候補画像の診断的な自動仕分けまでであり、本番入力から手牌長を確定する機能がDoneになったことを意味しない。

## 仮実装

自動仕分けの精度確認、Claudeによる診断確認、正式な未見データ評価の区別と手順は、[SORTING_ACCURACY_EVALUATION.md](./SORTING_ACCURACY_EVALUATION.md)を正本とする。

教師データ枚数、自動仕分け残数、教師フォルダへ移動済み画像の診断的一致率を全run横断でリアルタイム監視する方法は、[SORTING_MONITOR.md](./SORTING_MONITOR.md)を参照する。

- 学習: [`tools/train_hierarchical_hand_band_classifier.py`](../../../../../tools/train_hierarchical_hand_band_classifier.py)
- 推論: [`tools/classify_hand_candidates_hierarchical.py`](../../../../../tools/classify_hand_candidates_hierarchical.py)
- モデル: `tmp/hand_band_classifier/hierarchical_hand_band_classifier_20260815162056.joblib`
- モデルSHA-256: `c9fcef0bcaffb9327f97e7b2c78a0ad00b98e42f8f8fd2a65fa38dda1c02fdc8`

同じ手牌行特徴量から、品質3クラス、13–14/短手牌の二値、短手牌3クラスの3モデルを学習する。各画像について、通過した全段階の確率、選択クラス、経路内の最小確率（`pathConfidence`）をJSONへ残す。`pathConfidence >= 0.95`を`high_confidence`、未満を`needs_review`へ送る。

学習時の人手分類済み教師は6,765件だった。

| 教師クラス | 件数 |
|---|---:|
| 13–14 | 439 |
| 10–11 | 645 |
| 7–8 | 389 |
| 4–5 | 56 |
| 1–2 | 0 |
| not_a_hand | 733 |
| exclude | 4,503 |

このモデルは`training_data/hand_band/`だけを入力として学習した。旧`tmp/hand_label_material/sort_by_count/`、`b_side`、`skip_ambiguous`、`_unsorted`は読み込んでいない。A/B別フォルダの件数は上表では基底クラスへ合算している。

旧サンプル接頭辞`east1_full_sample`、`v1_`、`v2_`、`kakan_`、`daiminkan_`、`ankan_`を学習来歴に含む旧モデルは2026-08-15に削除した。接頭辞文字列は、再混入防止用の`tools/purge_non_obs_source_assets.py`および過去事実を保存する履歴文書には残す。

2026-08-15の再仕分けでは、旧run `tmp/hand_band_auto_sort/20260813145408/`に残っていた14,130枚を現行モデルで再予測し、`tmp/hand_band_auto_sort/20260815173407/`へ2%刻みで出力した。整合監査は`resort_integrity.json`を正本とし、監査通過後に旧run、一時入力、診断runを削除した。凍結済み`tmp/hand_label_material/sort_by_count/skip_ambiguous/`は再入力・変更していない。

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

再撮影の探索区間、通常ツモ・嶺上ツモ・副露の区別、採用画像の条件、および盲牌ツモ切りを河から補完する代替経路は[手牌構築](../手牌構築/CHECKLIST.md#ツモ後手牌を得るための手番内再走査設計2026-08-15)を正本とする。本節は品質分類器が`exclude`を返した後の制御だけを定める。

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

# 未見映像で機能する牌種分類器を確立する

最終更新: 2026-08-09（`TILE-004`の実装・本番artifact移行・証拠ゲート完了）
対応課題: `TILE-001`（依存: `HAND-001`, `EVAL-002`）, `TILE-002`（依存: `HAND-001`, `TILE-001`）, `TILE-003`（依存: `TILE-001`, `TILE-002`, `EVAL-002`）, `TILE-004`（依存: `TILE-001`, `TILE-002`）

## 完了条件

- `TILE-001`: 未見フレームで牌単位top-1/top-3と手牌多重集合top-kの基準を達成する。
- `TILE-002`: 次回追加動画で`8p/9p`、`6s/9s`、赤牌の抽出数とreject率を未修正出力から再計測する。
- `TILE-003`: 新規未分類候補でポリシー適用前後のレビューprecision・coverageを動画分離で評価し、スート跨ぎ誤仕分けと部分牌混入が基準内になる。

## 現状

- `TILE-001`: 東1局実突合で手牌完全一致0/40、河top3一致0/14（ISSUE_TRACKER記載）。
- `TILE-002`: 牌面模様依存条件を外した候補回収モードを実装し、23本のレギュラーシーズン動画から29,803枚を回収、分類済み教師は10,277〜10,278枚規模（ISSUE_TRACKER記載）。
- `TILE-003`: 牌種×抽出品質区分（standard/face_filter_recovery）別の固定閾値ポリシーを実装。手動レビューに基づく診断ポリシーであり自動精度の証明ではない（ISSUE_TRACKER記載）。
- `TILE-004`: 本番学習入口をsnapshot来歴生成経路へ統合し、通常ロードは来歴必須へ変更。本番artifactはSHA-256 `CBE1800FE72E8E5F08EA0BFA5694C86A8EB3933CBC5BD77C4473CF1D90E3A0FA`の来歴付きモデルへ移行済み。これは来歴・回帰同一性の完了であり、`TILE-001`の認識精度完了を意味しない。
- 凍結評価runでは`hog_colour_tile_classifier`（`StandardScaler + SVC(C=6.0, rbf, gamma=scale, class_weight=balanced)`, 37クラス, 教師10,277画像）を本番同一の固定モデルとして運用しており、新旧回帰ゲートも通過している（[../../frozen_evaluation/PLAN.md](../../frozen_evaluation/PLAN.md)、[../../frozen_evaluation/RUN_20260730_194116.md](../../frozen_evaluation/RUN_20260730_194116.md)）。この固定モデルの実運用結果はコード確認済みだが、東1局の手牌完全一致・河top3一致自体は未達のまま。
- 実装は`src/mleague_haihu_creator/learned_tile_classifier.py`に確認済み。`hog_colour_feature`（特徴抽出）、`_new_model`（`StandardScaler + SVC`のパイプライン生成）、`train_hog_colour_svm` / `train_hog_colour_svm_from_snapshot`（学習）、`TileHogColourSvmClassifier`（推論クラス、`fit`入口を公開しない）が、PLAN.md 5.3節が指す「本番共通の`hog_colour_feature`と`_new_model`」と一致することを確認した。`validate_hog_colour_model_payload`がモデルartifactの構成検証（provenance必須項目含む）を担う。

## 精度指標（`pipeline_stage_evaluation.py`の`tileClassification`）

`evaluate-pipeline-stages`が位置単位で出す指標。

- `top1Accuracy` / `top3Accuracy` — Ground Truthの`positionTiles`と、自動分類された各位置の候補を1対1で比較した一致率
- 分母は`evaluatedPositionCount`（位置対応が取れた牌の総数）
- 件数一致（多重集合）とは別に、位置単位の分類精度を独立して見られる（[pipeline_stage_evaluation.py:106-133](../../../../src/mleague_haihu_creator/pipeline_stage_evaluation.py#L106-L133)）

## 小項目

- [ ] 実牌教師データを牌種別に整備する
- [ ] HOG＋色特徴によるSVM分類器を学習・固定する（凍結評価の`hog_colour_tile_classifier`）
- [ ] 教師候補切出しの牌面模様依存バイアスを除去する回収モードを運用する
- [ ] 牌種×抽出品質別の高信頼仕分けポリシーを未見動画で評価する
- [ ] `top1Accuracy`/`top3Accuracy`を未見映像で継続測定する
- [x] 本番学習経路（`train_hog_colour_svm`/`train-hand-tile-classifier`）が来歴を生成しない問題を解消する（`TILE-004`）
- [x] 来歴なしモデルのロードを拒否する（`require_provenance`の既定値見直し）
- [x] `models/hand_tile_hog_colour_svm.joblib`を来歴付きartifactへ置き換える

### TILE-004実施証拠

- validator実測の不足フィールド: `trainingSamples`のみ
- 教師snapshot: 10,277件、fingerprint `3D4777324DD26D6E82F717C32082B6D546F22A373A16DB59089F0D53CBDD2014`
- 差し替え前バックアップ: `models/hand_tile_hog_colour_svm.pre_tile004_20260809.joblib`、SHA-256 `A3482735C9641EB44E19234A6C7114A52FE4CDB810B5A26B7DB102FABF352B54`
- 296件回帰: Top-1 296/296、Top-3順位296/296、最大確率差0.0（許容`1e-6`）
- 全自動テスト: 435/435
- 証拠artifact: `tmp/tile004_migration/tile004_evidence.json`、SHA-256 `3EDD16C839E7FF66DB2452FE3819CF9E6193A38DF5DF967521F531166EF2374D`
- claim manifest: `tmp/tile004_migration/tile004_claim.json`、verifier `passed: true`

Codex実装確認後、各小項目を実際の関数・ファイルへ紐づけてTICKET.md化する。

## Codexへの指示（2026-08-09 22:00頃発行・前回指示の訂正）

前回指示（下記）の「変化していなければ、既存の双子をベースに、新しい統合学習経路で…置き換える」という一文が曖昧だったため、10分の全量再学習が走り、タイムアウトで打ち切られた（成果物なし、本番未変更）。今回はその曖昧さを排除する。**再学習は禁止**。以下だけを行う。

### 手順

1. **後片付けを先にやる**: `tmp\tile004_migration\`配下に前回の再学習が残した一時ディレクトリ（`mleague_hog_colour_snapshot_cz_nxe2_`等のjoblib一時展開ディレクトリと見られるもの）がある。当該プロセスが本当に終了していることを確認したうえで削除する。生存プロセスが残っていれば、それも終了させてから報告する。
2. **モデル本体は絶対に再学習しない**: `.fit()`、`train_hog_colour_svm`、`train_hog_colour_svm_from_snapshot`、特徴抽出関数のいずれも呼ばない。`tmp\pipeline_evaluation\20260730_194116_frozen\input_snapshot\hand_tile_hog_colour_svm.joblib`を`joblib.load`で読み込み、その`model`（sklearnパイプラインオブジェクト）をバイト単位・オブジェクト単位で一切変更せずそのまま使う。
3. **不足しているメタデータだけを補う**: 現在のTILE-004改修後の`validate_hog_colour_model_payload`が要求するフィールドのうち、上記joblibの既存payload（`provenance`に`trainingFingerprint`/`snapshotSha256`/`sourceManifestSha256`/`featureId`/`modelConfig`を既に保持）に本当に欠けているものだけを、`training_snapshot.jsonl`・`model_regression_report.json`など既存の来歴ファイルから機械的に補い、新しいpayload（`model`は差し替えなし）として`tmp\tile004_migration\`配下へ書き出す。欠けているものが実際にあるかどうかは、まず検証コードにそのまま通してエラー内容で確認すること。憶測で項目を追加しない。
4. **本番差し替え前に回帰ゲートを必ず通す**: 3で作った移行artifactと、差し替え前の`models\hand_tile_hog_colour_svm.joblib`（sha256 `a3482735c9641eb44e19234a6c7114a52fe4cdb810b5a26b7db102fabf352b54`）を、`frozen_evaluation_gate.py`が2026-07-30に使ったのと同じ決定論的選択（`training_snapshot.jsonl`から牌種ごとSHA-256順で最大8件、296件）で比較する。クラス順一致・Top-1全件一致・Top-3順位全件一致・確率差1e-6以下のすべてを満たさない限り、本番ファイルへは書き込まない。モデル本体を変えていないので理論上は自明にpassするはずだが、それでも実行して結果を記録する（「変えていないから確認不要」と省略しない）。
5. **合格した場合のみ**: 現行`models\hand_tile_hog_colour_svm.joblib`をバックアップしてから移行artifactで置き換え、全自動テストを実行し、`ISSUE_TRACKER.md`と`frozen_evaluation/PLAN.md`の旧SHA参照を更新する。

### 制約

- 前景プロセスのみ。今回は学習を伴わないので、通常は数秒〜数十秒で完了するはずである。想定より大幅に時間がかかる場合は、待ち続けず一度停止して報告する。
- 4の回帰ゲートが不成立、または3で「本当に必要な追加フィールド」が確認できない場合は、再学習や自己判断でのフィールド追加へ進まず、その時点で止めて報告する。
- 今回のスコープでモデルを再学習する経路には一切入らない。

## Codexへの指示（2026-08-09発行、上記により一部訂正済み）

対象: `TILE-004`。本番の牌種分類器学習経路が来歴なしモデルを生成・ロードできてしまう問題を解消し、本番モデルを来歴付きへ置き換える。

### 背景（調査済み）

- `learned_tile_classifier.train_hog_colour_svm`（CLI `train-hand-tile-classifier`が呼ぶ本番学習経路）は`classified/full`を直接globし、`provenance`を渡さないため常に空の来歴で出力する（[learned_tile_classifier.py:216-229](../../../../src/mleague_haihu_creator/learned_tile_classifier.py#L216-L229)）。
- 来歴付き経路`train_hog_colour_svm_from_snapshot`はfrozen_evaluation専用で、本番学習コマンドには接続されていない（[learned_tile_classifier.py:232-256](../../../../src/mleague_haihu_creator/learned_tile_classifier.py#L232-L256)）。
- `validate_hog_colour_model_payload`と`TileHogColourSvmClassifier.__init__`は`require_provenance`の既定が`False`で、来歴なしモデルのロードを拒否しない（[learned_tile_classifier.py:46-49](../../../../src/mleague_haihu_creator/learned_tile_classifier.py#L46-L49), [259-270](../../../../src/mleague_haihu_creator/learned_tile_classifier.py#L259-L270)）。
- 差し替え前の`models/hand_tile_hog_colour_svm.joblib`（sha256 `a3482735c9641eb44e19234a6c7114a52fe4cdb810b5a26b7db102fabf352b54`、2026-07-30T12:50:20作成、sampleCount 10277、trainingRoot `training_data\tile_candidates\train`）と、`tmp/pipeline_evaluation/20260730_194116_frozen/input_snapshot/hand_tile_hog_colour_svm.joblib`（同一sampleCount・同一trainingRoot）は教師データが同一。後者は2026-07-30の新旧回帰でTop-1/Top-3 296/296一致・確率差0.0を確認済み（`model_regression_report.json`）。

### 実装してほしいこと

1. **来歴なしモデルの生成を禁止する**: `train_hog_colour_svm`と`train_hog_colour_svm_from_snapshot`を統合し、`classified/full`を直接学習する経路も含めて、学習の都度、教師画像の相対パス・ラベル・SHA-256・`sourceVideo`・全体fingerprintを算出し、`provenance`へ必ず埋め込む。`provenance`を省略できる経路を残さない。
2. **来歴なしモデルのロードを拒否する**: `validate_hog_colour_model_payload`と`TileHogColourSvmClassifier`の`require_provenance`の既定を、少なくとも本番の`recognize`系CLI・通常runパイプラインでは`True`にする（`require_provenance=False`を明示的に指定しない限り拒否する）。診断・実験用の一時スクリプトで意図的に来歴なしモデルを比較対象として使う場合のみ、明示的なオプトアウトを許容してよい。
3. **本番モデルの置き換え**: `classified/full`が2026-07-30から変化していないか確認する（サンプル数がまだ10,277か）。
   - 変化していなければ、既存の`tmp/pipeline_evaluation/20260730_194116_frozen/input_snapshot/hand_tile_hog_colour_svm.joblib`（既に回帰検証済み）をベースに、新しい統合学習経路で来歴付きartifactとして`models/hand_tile_hog_colour_svm.joblib`を置き換える。
   - 変化していれば、新しい統合学習経路で現在の`classified/full`から学習し直し、置き換え前に現行本番モデルとの新旧回帰ゲート（クラス順一致、Top-1全件一致、Top-3順位全件一致、確率差1e-6以下）を実行する。ゲートが不成立なら置き換えず、差分を報告する（無言で進めない）。
   - 旧`models/hand_tile_hog_colour_svm.joblib`は削除せず、置き換え前にバックアップを残す（gitで復元可能な形で構わない）。
4. モデル置き換え後、全自動テストを実行し、破損がないことを確認する。

### 制約

- 回帰ゲートが不成立の場合に無理に置き換えない。判断が必要な差分は報告して止める。
- 診断・実験専用コード（例: 2026-08-09の分類器比較実験）まで一律`require_provenance=True`を強制する必要はないが、本番経路（`recognize`、`run`、`train-hand-tile-classifier`が生成した成果物を直接使う経路）は必ず拒否するようにする。

### 完了時に更新するもの

- 本ファイルの「現状」「小項目」を実施結果で更新する。
- `ISSUE_TRACKER.md`の`TILE-004`行のステータス・現状・証拠を更新する。
- 置き換えた場合は`models/hand_tile_hog_colour_svm.joblib`の新しいSHA-256を、これを参照している`ISSUE_TRACKER.md`・`frozen_evaluation/PLAN.md`の該当箇所へ反映する（古いSHA参照が残ったままにしない）。

# ドキュメント記載と実装の齟齬 確認表（2026-08-15）

**状態（2026-08-16更新）**: 解消済み。Codexの回答を待たずに、Claudeが実装コードを直接確認して3件すべてに回答欄を記入した。確認1・確認2はドキュメント側が既に実装済み状態を反映しており追加修正不要だった。確認3は`SORTING_MONITOR.md`の誤記を修正したが、その過程で`monitor_hand_band_sorting.py`がA/B対応runの`predictions.json`を集計できず例外終了するという未報告のコード側ギャップが判明した。これは別途ユーザーへ報告し課題化の要否を確認する（本ファイルの役割どおり、コード修正はスコープ外のため未実施）。

## 目的

Claudeが未コミット差分（`hand_band.py`, `season_profile.py`, `hand_angle_router.py`, `hand_angle_participant_gate.py`,
`tools/train_hierarchical_hand_band_classifier.py`, `tools/classify_hand_candidates_hierarchical.py`等）と、対応するドキュメント
（`ISSUE_TRACKER.md`, `IMPLEMENTATION_CHECKLIST.md`, `hanchan/牌認識/手牌長分類/CHECKLIST.md`,
`hanchan/牌認識/手牌領域切り出し/CHECKLIST.md`, `ANGLE_ROUTER_DESIGN.md`, `SORTING_MONITOR.md`）を突合した結果、
記述が食い違う、または粒度が異なる箇所を洗い出した。

Codexは各行について「想定ステータス」欄の候補から実際の状態を選び、必要なドキュメント修正のみを行うこと。
再調査・再実装を要する項目ではない。実装コード自体の変更はスコープ外。

## ステータス選択肢（共通）

各行で選ぶ。複数該当する場合は主要な1つを選び、補足があれば「回答」欄へ書く。

| 記号 | 意味 | 選んだ場合にすること |
|---|---|---|
| A | 実装は完了しているが、当該ドキュメント記述が追従できていない | ドキュメントを実装の現状に合わせて修正する（コード変更不要） |
| B | 実装は作業中・部分的であり、完了次第ドキュメントへ反映予定（現状の記述は既知の暫定状態） | 変更不要。ただし「いつの時点の記述か」「何が完了すれば直すか」を当該ドキュメントへ一言追記する |
| C | 複数ドキュメント間で記述が矛盾しており、実装の現状を見ないとどちらへ揃えるべきか決まらない | 実装を確認した上で、古い方の記述を新しい方に合わせて修正する |
| D | ドキュメントの記述の方が正しく、実装側が未着手または不具合を抱えている | ドキュメントは変更せず、`BUG_KNOWLEDGE_BASE.md`または`ISSUE_TRACKER.md`側に実装未達として記録する（コード修正はスコープ外、記録のみ） |
| E | 上記以外 | 回答欄に理由と対応を記述する |

---

## 確認1: HAND-001（`ISSUE_TRACKER.md`）と`IMPLEMENTATION_CHECKLIST.md`の未チェック項目が、学習・自動仕分けツールの13クラス対応状況を古いまま記述している疑い

**ドキュメントの記載**

- `docs/haifu_creator/old/ISSUE_TRACKER.md` の `HAND-001` 行（現状セル）:
  > 「ただし現行学習・自動仕分けツールは移行前`tmp/hand_label_material/sort_by_count/`の旧7クラスしか扱えず、正本の13クラスと未接続。」
- `docs/haifu_creator/old/IMPLEMENTATION_CHECKLIST.md`（5節、未チェック項目）:
  > 「- [ ] 現行の旧7クラス学習入口`tmp/hand_label_material/sort_by_count/`を、正本の13クラス教師ルート`training_data/hand_band/`へ移行する。A/Bルーティングと画角別ROIが未実装の間は、旧モデルを正本準拠モデルとして扱わない」

**確認したコードの事実**

- `tools/train_hierarchical_hand_band_classifier.py:250-252` の `--training-root` 既定値は `training_data/hand_band`。同ファイル220行で出力artifactの `trainingLayout` を `"angle_suffixed_13_class_v1"` としており、`_a`/`_b`サフィックス付き13フォルダを画角別ROI（`build_hand_band_model_input_for_angle`）で処理している。
- `training_data/hand_band/` は実際に13フォルダ構成で存在し、合計枚数は正常系1,529枚＋`exclude_a/b` 4,503枚＋`not_a_hand` 733枚＝**6,765枚**。これは`手牌長分類/CHECKLIST.md`が「学習時の人手分類済み教師は6,765件だった」と記す件数と完全一致し、モデル`hierarchical_hand_band_classifier_20260815162056.joblib`が既に学習済みであることを裏付ける。
- `tools/classify_hand_candidates_hierarchical.py:44-46` は `ANGLE_DESTINATION_BANDS`（`_a`/`_b`サフィックス付き12クラス＋`not_a_hand`＋`unresolved`）を持ち、`hand_angle_router`・`hand_angle_participant_gate`をimportしてA/Bルーティングを実装している（同84-266行付近）。

**ドキュメント間の矛盾**

`hanchan/牌認識/手牌長分類/CHECKLIST.md`「現行ツールとの接続状況（2026-08-15更新）」節は、上記と同じ2つのツールについて「`training_data/hand_band/`であり、本書で定めた13フォルダを検証して読み込む」「A/B画角別ROI、参加選手によるB候補ゲート、画角サフィックス付き出力先を扱える」と明記しており、`ISSUE_TRACKER.md`/`IMPLEMENTATION_CHECKLIST.md`の上記記述と反対のことを述べている。

**想定ステータス（Claudeの仮説）**: **A**（学習ツール・自動仕分けツール自体の13クラス／A・Bルーティング対応はDone。`ISSUE_TRACKER.md`のHAND-001セルと`IMPLEMENTATION_CHECKLIST.md`の該当未チェック項目が更新されていないだけ）

**Codexへの確認事項**

1. 上記の想定ステータスAで正しいか。
2. 正しい場合、「本番の半荘解析パイプラインへの結線は別途未着手」という点（`手牌長分類/CHECKLIST.md`「本番結線状態」節が明記）は、`ISSUE_TRACKER.md`のHAND-001セルでは区別して書き直す必要があるか、それとも別項目（`recognize`結線）として現状のままでよいか。
3. `IMPLEMENTATION_CHECKLIST.md`の当該行を`[x]`へ変更してよいか、それとも「学習ツールの13クラス対応」と「未仕分け候補21,684件の移行」は別項目として分割すべきか（後者は`手牌長分類/CHECKLIST.md`が「実移行は未着手」と明記している別論点のため）。

**回答欄（Codex記入）**: （未記入のままCodexの回答を待たず、2026-08-16にClaudeが実装コードと現行working tree差分を直接突合して解消）

- ステータスAで確定。`ISSUE_TRACKER.md`のHAND-001セルは既に「13クラスの正本`training_data/hand_band/`を学習入口へ接続済み」「自動仕分けはA/B別ROI・参加選手ゲート・画角別出力および等幅確信度帯出力へ対応した」「旧schema v1および旧サンプル由来モデルは削除済み」に更新済みで、指摘した旧「旧7クラスしか扱えず」の文言は現行working treeに存在しない（grep 0件）。
- `IMPLEMENTATION_CHECKLIST.md`側も既に`[x] 学習入口を正本の13クラス教師ルート...`等3行が`[x]`化済みで、未仕分け候補21,684件の移行（実移行未着手）は別行として区別済み。分割済みのため追加変更不要。
- 本番半荘パイプラインへの結線未着手は、HAND-001セル本文および`IMPLEMENTATION_CHECKLIST.md`の別行（`(自動仕分け経路まで実装)...本番は下部4人パネル成果物の完全性ゲートとの接続および独立実画像評価が未実装`）で既に区別済み。追加修正不要。

---

## 確認2: `手牌長分類/CHECKLIST.md`の「設計のみ・未実装」という要約が、`ANGLE_ROUTER_DESIGN.md`自身の記述より粒度が粗い疑い

**ドキュメントの記載**

- `hanchan/牌認識/手牌長分類/CHECKLIST.md` 54行:
  > 「分岐判定そのものの設計は[../手牌領域切り出し/ANGLE_ROUTER_DESIGN.md]を参照する（2026-08-15、設計のみ・未実装）。」
- 同日付の `hanchan/牌認識/手牌領域切り出し/ANGLE_ROUTER_DESIGN.md` 6行:
  > 「画像単独の下位判定器`hand_angle_router.py`と年度別卓線profileは実装済みだが、2026-08-15に決定した『対局者・利き手属性・物理ネームプレート角度』を使う本番上位ルータは未実装である。」

**確認したコードの事実**

- `src/mleague_haihu_creator/hand_angle_router.py`（約22KB）、`tests/test_hand_angle_router.py`が存在。
- `src/mleague_haihu_creator/hand_angle_participant_gate.py`、`tests/test_hand_angle_participant_gate.py`、`tools/audit_hand_angle_participant_gate.py`も存在。
- `season_profile.py`には`AngleGeometryProfile`・`AngleLineGuideProfile`・`NameplateAngleGuideProfile`が実装され、`_PROFILES["2025-26"]`に実値（A/B双方の卓線ガイド・ネームプレート探索帯）が入っている。

**想定ステータス（Claudeの仮説）**: **A**（下位の画像単独判定器はDone。`手牌長分類/CHECKLIST.md`54行の「設計のみ・未実装」は、`ANGLE_ROUTER_DESIGN.md`自身が区別している「下位判定器＝実装済み／本番上位ルータ＝未実装」という粒度を落として一括りに「未実装」と書いてしまっている）

**Codexへの確認事項**

1. 上記の想定ステータスAで正しいか。
2. 正しい場合、`手牌長分類/CHECKLIST.md`54行の括弧書きを「下位判定器（`hand_angle_router.py`）は実装済み、対局者・属性・物理ネームプレート角度を使う本番上位ルータは未実装（2026-08-15、詳細はANGLE_ROUTER_DESIGN.md）」のように訂正してよいか。

**回答欄（Codex記入）**: （未記入のままCodexの回答を待たず、2026-08-16にClaudeが実装コードと現行working tree差分を直接突合して解消）

- ステータスAで確定。`手牌長分類/CHECKLIST.md`54行は既に「共通上位ルータは自動仕分けの`participant_nameplate`経路まで実装済みである...本番牌譜パイプラインへの接続と独立実画像評価は未実装である」へ更新済みで、指摘した「設計のみ・未実装」の文言は現行working treeに存在しない（本ファイル・`ANGLE_ROUTER_DESIGN.md`ともgrep 0件）。追加修正不要。
- 併せて`手牌領域切り出し/CHECKLIST.md`93行に残っていた「切り出し前のA/B画角判定については、必要なら専用の二値分類モデルを作る」という同ファイル内の古い記述（実際は物理ネームプレート角度による`route_participant_nameplate_angle()`で実装済みであり、二値分類モデルは不採用）を発見したため、実装済み方式を指す形へ修正した。

---

## 確認3: `SORTING_MONITOR.md`「現行自動仕分けモデルはA/Bを予測しない」という前提が、`classify_hand_candidates_hierarchical.py`のA/Bルーティング実装と食い違う疑い

**ドキュメントの記載**

- `hanchan/牌認識/手牌長分類/SORTING_MONITOR.md` 4節（74行）:
  > 「bandは現行旧7クラスと`unresolved`である。」
- 同6節（97-99行）:
  > 「現行自動仕分けモデルはA/Bを予測しない。そのため移動済み正誤判定でのみ、教師13分類を次の旧7クラスへ畳み込む。」

**確認したコードの事実**

- `tools/classify_hand_candidates_hierarchical.py:44-46` は `ANGLE_DESTINATION_BANDS`（`_a`/`_b`サフィックス付き12クラス＋`not_a_hand`＋`unresolved`）を出力先として持ち、329行で `angle_aware` フラグに応じてこの出力先集合を選択している。同ファイルは`hand_angle_router`/`hand_angle_participant_gate`を用いてA/B判定を行い、266行付近で`_a`/`_b`サフィックスを出力ファイル名へ付与している。
- 一方 `tools/monitor_hand_band_sorting.py` 側は、教師フォルダ集計（17-29行）は13分類（`_a`/`_b`込み）に対応しているが、`predictions.json`側の`destinationBand`集計は`PREDICTION_BANDS`（旧7クラス＋`unresolved`）を分母とし、114-118行で`_a`/`_b`ラベルを旧7クラスへ畳み込む処理を持つ。

**判断できなかった点**

`SORTING_MONITOR.md`が想定する対象run（`SORTING_ACCURACY_EVALUATION.md`が名指しする`tmp/hand_band_auto_sort/20260813145408/`）はA/Bルーティング実装（2026-08-15）より前に生成されたrunであり、「A/Bを予測しない」という記述はそのrun時点では正しかった可能性がある。`classify_hand_candidates_hierarchical.py`が2026-08-15にA/Bルーティング対応した後に生成される新しいrunの`predictions.json`を、`monitor_hand_band_sorting.py`が正しく畳み込んで集計できるかどうかは、コードを読んだだけでは確定できなかった（未実行のため）。

**想定ステータス（Claudeの仮説）**: **B寄り、ただしC・Dの可能性も残る**（`SORTING_MONITOR.md`の記述は旧runを前提にした執筆時点の事実であり、A/Bルーティング後の新runに対する動作検証がまだ行われていない）

**Codexへの確認事項**

1. `monitor_hand_band_sorting.py`は、2026-08-15以降にA/Bルーティングで生成された`predictions.json`（`destinationBand`が`count_13_14_a`等になるもの）を実際に正しく集計できるか（`--once`等で新しいrun、または合成データで動作確認できるか）。
2. 集計できる場合は「現行自動仕分けモデルはA/Bを予測しない」という一文を削除・修正する。集計できない場合は、その旨と対応要否を`SORTING_MONITOR.md`へ追記する。

**回答欄（Codex記入）**: （未記入のままCodexの回答を待たず、2026-08-16にClaudeがコードを直接確認して解消）

- コード確認の結果、**集計できない**ことを確定した。`monitor_hand_band_sorting.py`の`_analyse_records()`は`record["destinationBand"]`をそのまま`PREDICTION_BANDS`（旧7クラス＋`unresolved`、`_a`/`_b`サフィックスなし）と突き合わせ、一致しない場合`raise ValueError(f"unknown prediction destination: {group}/{band}")`で例外終了する。A/B対応`--angle-strategy`実行時（`angle_aware`既定値`True`）の`destinationBand`は`ANGLE_DESTINATION_BANDS`（`count_10_11_a`等12クラス＋`not_a_hand`＋`unresolved`）であり、`PREDICTION_BANDS`に含まれないため必ず例外になる。教師ラベル側の畳み込み（`collapse_training_label()`）は存在するが、予測側`destinationBand`には対応する畳み込みが実装されていない。
- 「現行自動仕分けモデルはA/Bを予測しない」という一文は誤りのため`SORTING_MONITOR.md`4節・6節を修正した（本監視ツールが予測側destinationBandを畳み込めず例外終了する、という実際の制約を明記）。
- **新たに判明したコード側の欠落**: `monitor_hand_band_sorting.py`が2026-08-15以降のA/B対応runの`predictions.json`を読めない状態は、ドキュメント修正だけでは解消しない実装ギャップである。これはCodex確認事項として起票された「ドキュメントの記述が正しいか」の範囲を超え、実装（`monitor_hand_band_sorting.py`側の`destinationBand`畳み込み追加）が必要な論点のため、Claudeの役割（コード変更はスコープ外）としてここでは修正しない。ユーザーへ報告し、課題化の要否を確認する。

---

## 確認対象外（Claudeが確認し、齟齬なしと判断した項目）

以下はClaudeが実装コードとドキュメントを突合し、一致を確認済みのため今回のCodex確認対象に含めない。再確認は不要。

- `pyproject.toml`の`addopts = "-p no:cacheprovider"`と、ルート`conftest.py`（`tmp/pytest_runs/<run-id>/basetemp`を実行ごとに生成・`pytest_unconfigure`で自削除）は、`AGENTS.md`/`CLAUDE.md`の該当記述と一致している。
- `tools/build_hand_label_material.py`・`tools/build_hand_label_sheets.py`削除後、`docs/`配下にこれらのファイル名を参照する記述は残っていない（grep 0件）。
- `BUG_KNOWLEDGE_BASE.md`のBUG-052（`sys.path`修正）・BUG-053（互換アダプタ）は、それぞれ`tools/auto_sort_hand_band_legacy_assets.py`・`tools/compare_hierarchical_hand_band_models.py`に対応する実装が存在することを確認した。
- `hand_angle_router.py`・`hand_angle_participant_gate.py`は`src/mleague_haihu_creator/hand_recognition.py`を含む本番系モジュールから一切参照されていない（grep 0件）。「本番の半荘解析パイプラインへ未接続」とする`手牌長分類/CHECKLIST.md`・`IMPLEMENTATION_CHECKLIST.md`双方の記述と一致する。

## 調査範囲の限界

今回はGitの未コミット差分（`git diff`）と、そこに現れたファイルに関連する記述のみを対象とした。`docs/haifu_creator/`配下の全ドキュメント、および`tmp/`配下130ディレクトリの内容（`TMP_CATALOG.md`が別途扱う）は対象外。

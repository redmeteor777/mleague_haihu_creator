# コードベース監査（2026-08-19）

最終更新: 2026-08-19

## 0. 本書の位置づけと方法

本書は、ユーザー依頼により実施した以下10観点の棚卸し結果をまとめた**新規**文書である。

1. dead code / 未使用関数・クラス候補の列挙
2. TODO / FIXME / HACK / deprecated記述の棚卸し
3. docsから参照されているが存在しないファイル・関数・CLIの探索
4. 同じ仕様が複数文書に重複記載されている箇所の探索
5. ISSUE_TRACKERとIMPLEMENTATION_CHECKLISTの矛盾候補
6. BUG_KNOWLEDGE_BASEの「未解決」と現在コードの関係候補
7. pyprojectと実importの依存関係差分
8. テストされていない公開関数・主要分岐の候補抽出
9. 重複実装・似た関数の候補抽出
10. 古そうなコメント/docstring候補の列挙

**既存ドキュメント・実装は一切変更していない。** 本書はプロジェクト全体を対象にした読み取り専用の静的監査結果であり、[docs/DOCUMENT_GOVERNANCE.md](../DOCUMENT_GOVERNANCE.md)が定める正本群（`AGENTS.md`、`ISSUE_TRACKER.md`、`IMPLEMENTATION_CHECKLIST.md`等）を置き換えるものではない。

### 方法

5つの独立した読み取り専用調査（AI基盤の自動調査、担当領域ごとに分割）を並列実施し、各調査は以下を守った。

- ファイルの編集・修正・実行環境の変更は行わない。
- dead code・重複・矛盾等の候補は、原則としてGrep/Readで実際に裏取りしたうえでのみ報告する（パターン一致だけで断定しない）。
- 確信度が持てない場合は「候補（要再確認）」として明示し、確定した結論として書かない。

対象範囲: `src/mleague_haihu_creator/`（84ファイル・約29,000行）、`tools/`（41ファイル）、`scripts/`（24ファイル）、`tests/`（111ファイル）、`docs/`配下86 Markdownファイル、`pyproject.toml`。

### 総括

| # | 観点 | 件数目安 | 特筆事項 |
|---|---|---:|---|
| 1 | dead code候補（src） | 4件（+関連1件） | いずれも高確信度、うち1件は意図的保持と明記済み |
| 1 | dead code候補（tools/scripts） | 32件（高29・中3） | 65ファイル中32件が無参照 |
| 2 | TODO/FIXME/HACK/非推奨 | src 3件（同一文言）、tools/scripts 0件 | 全体的にTODO文化がほぼ存在しない |
| 3 | docs参照切れ | 約50件 | ほぼ単一原因（hanchan/配下の相対パス誤り）に集約 |
| 4 | 文書間重複記載 | 4件 | ISSUE_TRACKERとBUG_KNOWLEDGE_BASEの大規模重複が中心 |
| 5 | ISSUE_TRACKER/IMPLEMENTATION_CHECKLIST矛盾 | 2件 | 更新日時・テスト件数の逆転、TILE-005/006領域の未反映 |
| 6 | BUG_KNOWLEDGE_BASE未解決とコードの乖離候補 | 4件 | 3件はコードと記述一致を確認、1件は要再確認 |
| 7 | pyproject/import差分 | 未宣言0件、未使用疑い1件（`tzdata`、実質誤検知） | 実質的な差分なし |
| 8 | テスト未カバー候補 | 505件中162件が無参照、うち78件は分岐あり | `validate_round`の約2/3の分岐が未カバー |
| 9 | 重複実装候補 | src 10クラスタ、tools/scripts 7クラスタ | `_read_rgb`系は6箇所で完全一致 |
| 10 | 古そうなコメント/docstring候補 | src 2件、tools/scripts 2件 | 「未結線」表記が結線後も残存等 |

---

## 1. dead code / 未使用関数・クラス候補

### 1-1. `src/mleague_haihu_creator/` 内

全827個の非dunder定義をAST抽出し、リポジトリ全体（309追跡ファイル）で使用箇所を確認した。

| 箇所 | 名前 | 状況 | 確信度 |
|---|---|---|---|
| `automatic_river_scan.py:1641` | `_attach_automatic_plate_classes` | リポジトリ内に呼び出し箇所なし。docstringは「診断用に保持」と書くが実際には診断経路からも呼ばれていない | 高 |
| `turn_timeline.py:686` | `load_json(path)` | 呼び出し箇所なし。`cli.py:813`等、他モジュールは同等処理を個別に再実装しており、本関数は使われないまま放置されている | 高 |
| `tile_faces.py:1262` | `split_hand_tiles_v2` | 呼び出し箇所なし。docstring自身が「TILE-006で較正・妥当性確認の結果、不採用として現状のまま記録目的で残す」と明記した意図的残置 | 高（削除の優先度は低い、記録目的の残置と明記済みのため） |
| `tile_faces.py:1134` | `detect_verified_tile_span` | 上記`split_hand_tiles_v2`からのみ呼ばれる、すなわちdead codeからしか呼ばれないcascading dead code | 高 |
| `tile_faces.py:1499` | `split_hand_tiles_via_template_matching` | 呼び出し箇所なし。[BUG-062](./BUG_KNOWLEDGE_BASE.md#bug-062-detect_row_geometryのslope_rangeが角度aの符号のみを許容し角度bの牌行検出を構造的に排除していた)にも「未結線のまま」と明記されている | 高 |

`schedule.py`の`_ScheduleHTMLParser.handle_starttag`/`handle_endtag`/`handle_data`は、`HTMLParser.feed()`からのフレームワーク内部dispatchで実際には使用されているため、dead code候補からは除外した（参考記載のみ）。

### 1-2. `tools/`・`scripts/` 内（65ファイル中32件が無参照）

一時的な調査・仕分け・証拠生成用スクリプトが蓄積しやすいディレクトリであり、想定どおり多数の無参照スクリプトが見つかった。

**高確信度（リポジトリ内のどこからも参照なし。import・doc記載・テスト・自己参照のいずれもなし）— 29件**

- `scripts/append_tile_candidate_set.py`
- `scripts/audit_round_motion_regression.py`
- `scripts/auto_sort_high_confidence_hand_tiles.py`
- `scripts/build_confidence_band_tile_review.py`
- `scripts/build_low_confidence_tile_review.py`
- `scripts/build_three_band_tile_triage.py`（`exclude_near_duplicate_review_candidates.py`をimportするが、このクラスタ自体が外部から無参照）
- `scripts/build_tile_review_policy.py`
- `scripts/commit_copy_review_queue.py`
- `scripts/evaluate_hand_tile_classifier.py`
- `scripts/evaluate_resnet_tile_classifier.py`
- `scripts/exclude_near_duplicate_review_candidates.py`
- `scripts/reject_remaining_review_band.py`
- `scripts/reject_remaining_unclassified.py`
- `scripts/build_river_count_gate_evidence.py`
- `scripts/build_river_count_wiring_evidence.py`
- `scripts/build_tile004_evidence.py`
- `scripts/build_turn_rotation_gate_evidence.py`
- `scripts/build_workflow_review_status_evidence.py`
- `tools/audit_raw_corpus.py`（ハードコードされた外部パス`D:\mleague_analyzer_bucket\...`を参照）
- `tools/compare_hand_roi_evaluations.py`
- `tools/diagnose_hand_split_and_classify.py`（自称「Diagnostic pilot」）
- `tools/evaluate_opening_predictions.py`
- `tools/export_tile_calibration.py`
- `tools/flatten_snapshot_hand_gate_review.py`
- `tools/inspect_hand_rows.py`
- `tools/inspect_rectified_rows.py`
- `tools/inspect_temporal_tile_predictions.py`
- `tools/inspect_tile_predictions.py`
- `tools/inspect_tile_segments.py`
- `tools/run_east1_quota_recognition.py`（特定調査用の1回限りの再実行スクリプトの様相）
- `tools/verify_hand_band_resort.py`
- `tools/verify_hand_band_shared_component.py`
- `tools/detect_hand_row_angle_b.py`

**中確信度（docsから説明目的での言及はあるが、実行指示・import・テストはなし）— 3件**

- `tools/audit_hand_angle_participant_gate.py` — `CODEX_DOC_SYNC_CONFIRMATION_20260815.md:77`が存在確認のみ言及
- `tools/inspect_first_turn.py` — `CLAUDE_DESIGN_REVIEW.md:190`が診断用スクリプトとして言及
- `tools/purge_non_obs_source_assets.py` — `hanchan/牌認識/手牌長分類/CHECKLIST.md:193`が用途説明のみ言及

一方、`build_video_baseline.py`、`classify_hand_candidates_hierarchical.py`、`evaluate_east1_artifacts.py`（`reference_round_evaluation.py`からimport）、`train_hand_band_classifier.py`等、現行docsから実行手順として案内されている・importされている・テストされている約26ファイルは生存を確認済み（orphanではない）。

---

## 2. TODO / FIXME / HACK / deprecated棚卸し

- `src/mleague_haihu_creator/`：`TODO`/`FIXME`/`HACK`/`XXX`は0件。`deprecated`系は3件あるが、いずれも同一のCLIヘルプ文字列。
  - `cli.py:2259`（`river`サブコマンド）
  - `cli.py:2325`（`river_sequence`サブコマンド）
  - `cli.py:2469`（`recognize`サブコマンド）
  - いずれも`--require-model-provenance`フラグに対する`help="deprecated; production model provenance is always required"`。現在は本番モデル来歴チェックが常時必須化されたため、後方互換のためだけに残っているフラグ。
- `tools/`・`scripts/`：`TODO`/`FIXME`/`HACK`/`XXX`/`deprecated`/`非推奨`/`廃止予定`いずれも0件。

全体として、このコードベースはTODOコメントをほぼ使わない運用になっている（懸念事項はコード内コメントではなく`ISSUE_TRACKER.md`/`BUG_KNOWLEDGE_BASE.md`側で管理する文化が徹底している様子がうかがえる）。

---

## 3. docsから参照されているが存在しないファイル・関数・CLIの探索

86個のMarkdownファイル全件と`AGENTS.md`/`README.md`/`CLAUDE.md`を対象に、ファイルパス・関数名・CLIサブコマンド/フラグの参照切れを確認した。

**全体所見**: ISSUE_TRACKER、IMPLEMENTATION_CHECKLIST、BD/DD、BUG_KNOWLEDGE_BASE、hanchan配下のCHECKLIST群等、現行文書が引用する関数名・CLIサブコマンド・ソースファイルパスは、TILE-005/TILE-006の関数リネーム経緯（`detect_row_geometry_multi_angle`等）を含め、抜き取り検証した範囲では**ほぼすべて現行コードと一致**していた。壊れた参照は、原因を辿るとほぼ単一の系統的ミスに集約される。

### 3-1.（active・広範囲）`hanchan/**/CHECKLIST.md`の相対パス誤り — 約45箇所

`docs/haifu_creator/hanchan/<大項目>/<中項目>/CHECKLIST.md`はリポジトリルートから5階層下にあり、`src/`や`tests/`、`docs/haifu_creator/`直下の文書へリンクするには`../../../../`（4階層分）が必要である。ところが以下のファイルでは`../`が1つ不足しており、リンク先が実際には存在しないパス（例: `docs/src/mleague_haihu_creator/scene_scan.py`）に解決される。**リンク切れであり、引用先のファイル自体は実在する**（パスを1段修正すれば解決する）。

- `hanchan/半荘復元/半荘通し実行/CHECKLIST.md:8`
- `hanchan/局区切り/対局外画面除外/CHECKLIST.md:12`
- `hanchan/局区切り/局境界検出/CHECKLIST.md:15,16`
- `hanchan/局区切り/年度画角対応/CHECKLIST.md:12`（×2）
- `hanchan/牌認識/手牌構築/CHECKLIST.md:15,16,23`
- `hanchan/牌認識/手牌領域切り出し/CHECKLIST.md:18,22,42,62`
- `hanchan/牌認識/河牌認識/CHECKLIST.md:12,18,57`
- `hanchan/牌認識/牌種分類器/CHECKLIST.md:18,27,76,77,78`（一部×2）
- `hanchan/物理動作検出/動作数整合ゲート/CHECKLIST.md:14,18,21,22,23,69,113,142,148,180,184,227,228,229,230`（同一ファイル内に正しい5階層リンクも混在しており、行ごとに挙動が一貫していない。単一ファイルで最多の21箇所）

同一ディレクトリ内の一部ファイル（`牌認識/手牌長分類/CHECKLIST.md`、`SORTING_MONITOR.md`、`対局者特定/画面イベントの人物割当/CHECKLIST.md`）は正しくリンクされており、コピー時の貼り付けミスが一部ファイル・一部箇所にのみ混入したと見られる。引用元コードの内容自体（`file.py:L行`の指す先）は抜き取り確認した約15箇所すべて正しく、リンク経路のみの問題である。

### 3-2.（active）`CURRENT_IMPLEMENTATION_STATUS.md`の「現在の主要成果物」リストが消失

`docs/haifu_creator/CURRENT_IMPLEMENTATION_STATUS.md:233-242`（§7、2026-07-26付）が挙げる`tmp/automatic_evaluation_20260726/*.json`7件は、親ディレクトリごと`tmp/`配下に現存しない。2026-08-18の`tmp/`整理記録（[TMP_CLEANUP_20260818.md](./TMP_CLEANUP_20260818.md)）の削除リスト・除外リストのいずれにも記載がなく、それ以前の未記録の整理で失われたとみられる。本書§3の「できていること」根拠を、現状では原本artifactから追跡できない。

### 3-3.（active）教師データ中間フォルダの不在

`IMPLEMENTATION_CHECKLIST.md`§5が「29,803枚を`training_data/tile_candidates/obs_m_face_filter_recovery`へ回収」と記す一方、当該ディレクトリは現存せず、`training_data/tile_candidates/`には`train/`のみが存在する。`train/`へ統合済みの可能性が高いが、文書からは確認できない。要再確認候補。

### 3-4.（historical・低優先度）`tmp/`証拠画像リンクの陳腐化

`CHI_FINE_SCAN_REPORT.md`・`PON_FINE_SCAN_REPORT.md`・`RIVER_STATE_COUNT_EXPERIMENT.md`・`TURN_TIMELINE_FORMAT_REPORT.md`（いずれも[DOCUMENT_REVIEW_20260818.md](./DOCUMENT_REVIEW_20260818.md)で「歴史資料」指定済み）内の`../../tmp/...`形式リンクは、パスの数え方自体は正しいが、指し先の`tmp/`実行ディレクトリが現存しない。日付入り実行ログの経年劣化として想定内であり、優先度は低い。

### 3-5. 確認したが問題なしと判定したもの

- `CODEX_DOC_SYNC_CONFIRMATION_20260815.md:132`が言及する`tools/build_hand_label_material.py`等は実在しないが、文面自体が「削除済みで参照なし」と報告する内容であり、正しい記述。
- TILE-005/TILE-006のリネーム系関数（`trim_table_green_padding`、`detect_row_geometry_multi_angle`、`split_hand_tiles_via_template_matching`等）はすべて現行コードに実名で存在。
- CLIサブコマンド・フラグ（`recognize --hand-band-model`、`align-automatic-calls`、`evaluate-pipeline-stages`等）はすべて`cli.py`のargparse定義と一致。
- BD/DDのモジュール責務表（約44モジュール）はすべて実ファイルと一致。

---

## 4. 同じ仕様が複数文書に重複記載されている箇所の探索

### 4-1.（diverged・変数名不一致）河残置枚数の不変条件式

- 設計正本[DD_video_haifu_generation.md:637-658](./old/policy_20260820/DD_video_haifu_generation.md)は変数名`kanCount`を使用。
- [IMPLEMENTATION_CHECKLIST.md:73-90](./IMPLEMENTATION_CHECKLIST.md)は同じ式を全文再掲しつつ、変数名を`completedKanCount`としている。
- 意味は一致するが名称が食い違っており、DD→IMPLEMENTATION_CHECKLISTの順（ISSUE_TRACKER §13が推奨する読む順序）で参照する読者が同一概念だと気づけないリスクがある。

### 4-2.（diverged + ガバナンス逸脱候補）動作数不変条件（`turnStartCount`系）がDDに不在

- [IMPLEMENTATION_CHECKLIST.md:74-78](./IMPLEMENTATION_CHECKLIST.md)には`turnStartCount = normalDrawCount + chiPonCallCount + daiminkanStartCount`等、正式変数名でのフル定義が存在する。
- [ISSUE_TRACKER.md:74](./ISSUE_TRACKER.md)（`ARCH-002`）は同じ式を`turnStart = draw + chi/pon + daiminkanStart`という略記で言い換えている。
- [DD_video_haifu_generation.md](./old/policy_20260820/DD_video_haifu_generation.md)全文をgrepしたが、`turnStartCount`/`normalDrawCount`/`chiPonCallCount`/`daiminkanStartCount`はいずれも一致なし。ISSUE_TRACKER §1は「設計の正本はBD/DD」と明記しているにもかかわらず、実運用されているこの式の正式な記述はDDになく、進捗管理文書のIMPLEMENTATION_CHECKLISTのみに存在する。加えてISSUE_TRACKER自身は`ARCH-002`を「review」ステータスの未決課題としており、未決のはずの式がIMPLEMENTATION_CHECKLISTでは確定済みの体裁で使われている点も整合しない。

### 4-3.（大部分identical、一部diverged候補）`TILE-005`/`TILE-006`（ISSUE_TRACKER）と`BUG-060`/`BUG-062`（BUG_KNOWLEDGE_BASE）の全文重複

- [ISSUE_TRACKER.md:121](./ISSUE_TRACKER.md)（`TILE-005`）と[BUG_KNOWLEDGE_BASE.md:1273-1377](./BUG_KNOWLEDGE_BASE.md#bug-060-trim_table_green_paddingが牌列を断片化過剰除去する)（`BUG-060`）は、正答率推移「1.8%→9.6%→36.0%（18/50）」等を含めほぼ全文一致（identical）。
- [ISSUE_TRACKER.md:122](./ISSUE_TRACKER.md)（`TILE-006`）と[BUG_KNOWLEDGE_BASE.md:1483-1594](./BUG_KNOWLEDGE_BASE.md#bug-062-detect_row_geometryのslope_rangeが角度aの符号のみを許容し角度bの牌行検出を構造的に排除していた)（`BUG-062`）も、突き合わせた数値（`count_13_14_b`較正0/40→33/40、GT比較41.5%/55.9%等）はすべて一致。
- ただし以下2点は**ISSUE_TRACKER側にのみ**存在し、BUG-062本文に対応する記載が見当たらない（diverged候補、更新漏れの可能性があるため要確認）。
  - ISSUE_TRACKER側「牌幅妥当性プロキシ...現行本番93.2%（**559/600**） vs テンプレートマッチング89.3%（**536/600**）」— BUG_KNOWLEDGE_BASE側は割合のみで母数・分子の記載なし。
  - ISSUE_TRACKER側「**全583テスト通過**」— BUG_KNOWLEDGE_BASE側の最終値は「全581テスト通過」（BUG_KNOWLEDGE_BASE.md:1517）までしか記載なし。
- 両文書の役割分担（ISSUE_TRACKER=優先度・依存関係の一元管理、BUG_KNOWLEDGE_BASE=症状・原因・修正の詳細記録）を踏まえると、本来はリンク参照で足りるはずの内容が全文複製されており、更新のたびに二重メンテナンスのコストと数値乖離リスクを生んでいる（実際に3箇所で数値差異を確認）。

### 4-4.（diverged・同一文書内の自己矛盾）「自動テスト」件数の不一致

- [ISSUE_TRACKER.md:65](./ISSUE_TRACKER.md)（§3現在の基準値表、最終更新2026-08-17）: 「自動テスト | 310件成功」
- 同じファイル内の各課題行: TILE-005「全570件」、TILE-006「全581テスト通過」「全583テスト通過」、TILE-004「全自動テスト435件通過」（[ISSUE_TRACKER.md:121-123](./ISSUE_TRACKER.md)）
- [IMPLEMENTATION_CHECKLIST.md:534](./IMPLEMENTATION_CHECKLIST.md)（2026-07-31時点、ISSUE_TRACKERより時系列で前）は「全自動テスト359件」と記載しており、時系列的に後のはずのISSUE_TRACKERの「310件」より件数が多い。
- `tests/**/*.py`を`def test_`でgrepすると555件ヒットし、規模感としては310より570〜583に近い。
- §3の要約表の「310件成功」が更新漏れである可能性が高い。

---

## 5. ISSUE_TRACKERとIMPLEMENTATION_CHECKLISTの矛盾候補

### 5-1. 最終更新日の逆転とTILE-006系作業の未反映

- [ISSUE_TRACKER.md:3](./ISSUE_TRACKER.md)「最終更新: 2026-08-17」（本文には2026-08-18付け記載も含む）。
- [IMPLEMENTATION_CHECKLIST.md:3](./IMPLEMENTATION_CHECKLIST.md)「最終更新: 2026-07-31」だが本文には2026-08-02相当の節まで存在し、日付ヘッダ自体が更新されていない。
- IMPLEMENTATION_CHECKLIST §5（[IMPLEMENTATION_CHECKLIST.md:184-240](./IMPLEMENTATION_CHECKLIST.md)、手牌領域・牌種認識）には、ISSUE_TRACKERが`TILE-005`/`TILE-006`として詳述する`BUG-060`/`BUG-061`/`BUG-062`（牌列断片化修正、角度B行検出修正、Ground Truth比較）が一切登場せず、最も近い項目（`IMPLEMENTATION_CHECKLIST.md:230`）は未着手の体裁のまま、ISSUE_TRACKER側で判明済みのGround Truth数値（位置ベース25.6%/多重集合41.5% vs テンプレートマッチング30.8%/55.9%）を反映していない。
- IMPLEMENTATION_CHECKLIST自身が130行目で「実装進捗に合わせてBD・DD・本チェックリストを同期する」ことを進行中タスクとして自認しているが、今回確認した欠落幅（BUG-060/061/062、TILE-005/006の一連の作業がまるごと未反映）は具体的な追認事例として記録する価値がある。

### 5-2. テスト件数の時系列矛盾（§4-4と表裏の関係）

- IMPLEMENTATION_CHECKLIST（2026-07-31時点）: 「全自動テスト359件」
- ISSUE_TRACKER（2026-08-17時点、時系列で後のはず）: 「310件成功」
- 時系列的に後の文書の方が件数が少ないという逆転が生じている。ISSUE_TRACKER側の数値が更新漏れである可能性が高い。

---

## 6. BUG_KNOWLEDGE_BASEの「未解決」記載と現在コードの関係候補

いずれも「バグが実際に未解決かどうか」を断定するものではなく、記述と現状コードを軽く突き合わせたうえでの**再確認候補**である。

### 6-1. 要再確認: BUG-060パターン1（全列no-op、15.1%、本番未反映）

[BUG_KNOWLEDGE_BASE.md:1351-1354](./BUG_KNOWLEDGE_BASE.md)は「パターン1対応は本番未反映」と記す。`src/mleague_haihu_creator/tile_faces.py`に`trim_table_green_padding`（894行目）・`_bridge_short_false_runs`（879行目）は存在するが、パターン1対策プロトタイプが本番へ統合済みかどうかはファイル読解のみでは判別できなかった。`trim_table_green_padding()`が「非卓面色区間が1つも見つからない場合」に依然no-opで入力をそのまま返すか、直接確認する価値がある。

### 6-2. 記述とコード一致を確認: BUG-061/BUG-062「`split_hand_tiles_via_template_matching`は未結線のまま」

[BUG_KNOWLEDGE_BASE.md:1587](./BUG_KNOWLEDGE_BASE.md)の記述どおり、`hand_recognition.py`をgrepしても`split_hand_tiles_via_template_matching`の呼び出しは見当たらず（`detect_row_geometry_multi_angle`のみ結線済み）、現時点で記述とコードは一致している。ただし現在のブランチ（`tile-006-boundary-detection`）はこの領域を活発に変更中であり、本監査後すぐ状態が変わりうる点は留意。

### 6-3. 記述とコード一致を確認: BUG-058「手牌長監視ツールがA/B対応runを集計できない」（未解決のまま）

[BUG_KNOWLEDGE_BASE.md:1260](./BUG_KNOWLEDGE_BASE.md)「未解決。...コード修正はスコープ外」との記述どおり、`tools/monitor_hand_band_sorting.py:197-199`は`destinationBand`を`collapse_training_label()`で畳み込まずに`PREDICTION_BANDS`と直接比較し、不一致なら`ValueError`を送出する実装のままであることを確認した。`collapse_training_label`関数自体（113行目）は存在するが、`destinationBand`側では使われていない。ドキュメントの「未解決」はコード状態と一致している。

### 6-4. 要再確認: BUG-050「短手牌ROI未検出、修正後ROIを教師ラベルと再照合してから再学習・独立評価が必要」

[BUG_KNOWLEDGE_BASE.md:1191,1193](./BUG_KNOWLEDGE_BASE.md)（2026-08-13時点の数値、ROI取得129/150→左右ガード後132/150）に対し、[IMPLEMENTATION_CHECKLIST.md:416](./IMPLEMENTATION_CHECKLIST.md)は2026-08-15付けの後続変更（A優先カスケード）まで記載しているが、BUG-050エントリ自体はこの後続変更を追記していない。BUG-050の「未解決事項」節を最新コード状態（`route_participant_nameplate_angle`実装後）に照らして再確認する価値がある。

---

## 7. pyproject.tomlと実importの依存関係差分

`src/`・`tools/`・`scripts/`・`tests/`全体のimport文をAST解析し、`pyproject.toml`の宣言と突き合わせた。

- **未宣言のimportは0件。** 実際にimportされているサードパーティパッケージ（numpy, cv2/opencv, PIL, sklearn, scipy, joblib, requests, bs4, rapidocr_onnxruntime, pytest, torch, torchvision）はすべて`[project.dependencies]`または`optional-dependencies`（`vision-model`/`dev`）に宣言済み。
  - `requests`/`bs4`/`rapidocr_onnxruntime`は現状`scripts/build_video_catalog.py`および`src/mleague_haihu_creator/schedule.py`（`requests`）から使用されている。
- **宣言されているが直接importが見当たらないもの: `tzdata>=2024.1`のみ。** ただしこれは実質的に誤検知に近い。`schedule.py:9,17`が`from zoneinfo import ZoneInfo; ZoneInfo("Asia/Tokyo")`を使用しており、`zoneinfo`自体はWindows等でIANAタイムゾーンDBを同梱しないため、`tzdata`はPythonから`import`せずデータ供給のためだけに使われる標準的な構成である。**未使用ではなく間接使用と判断する。**
- `.venv`の`pip list`確認（Python 3.12.10）: 宣言済み依存関係はすべてインストール済み。`torch`/`torchvision`は`vision-model`extraのため未インストールで、これは意図どおり。

---

## 8. テストされていない公開関数・主要分岐の候補抽出

`src/mleague_haihu_creator/`内の公開関数・クラス・メソッド505件をAST抽出し、`tests/`内での名前参照有無を確認した。**名前ベースのヒューリスティックであり、実カバレッジ計測ではない**（間接的に呼ばれて実質テストされているが名前が現れないケースはこの手法では拾えない可能性がある）。

- 505件中162件が`tests/`内に一切参照なし。うち78件は分岐（if/for/while/try/except等）を持つ非自明な関数、84件は分岐のない単純なdataclass/例外クラス等。

### 高優先度候補（分岐ありで無参照）

| 箇所 | 名前 | 分岐数 | 備考 |
|---|---|---:|---|
| `reference_round_evaluation.py:316` | `evaluate_east1_artifacts` | 48 | リポジトリ最大級の未テスト関数（383行）。`tools/evaluate_east1_artifacts.py`から使用 |
| `training_candidate_extraction.py:1100` | `extract_hand_tile_training_candidates` | 26 | 同ファイル内の他4関数も同様に無参照 |
| `training_candidate_extraction.py:766` | `merge_diverse_tile_training_candidate_sets` | 18 | 同上 |
| `tile_faces.py:1134` | `detect_verified_tile_span` | 21 | §1の dead code候補と同一（テストされたコードから間接的にしか呼ばれない） |
| `scene_scan.py:620` | `scan_video` | 13 | `cli.py:184`の`scan`サブコマンド本体。直接テストなし |
| `tile_classifier.py`（67, 155, 217, 262, 304行目） | `TileGlyphTemplateClassifier`等5クラス | 各6〜13 | `TilePixelExemplarClassifier`のみテスト対象。他5クラスの`predict()`は無テスト |
| `meld_inventory.py:16` | `MeldSighting`（`caller_target_candidates()`等） | 20 | `build_meld_inventory`は使用済みだが、内部メソッド単体のテストなし |
| `schedule.py:164` | `fetch_schedule_html` | 6 | `cli.py:133`の`schedule`サブコマンド本体。実HTTP通信のため統合テストのみ想定されるが、モックを含め無テスト |

その他（`participant_panel.py:extract_opening_participants`、`video.py:probe_video`、`reconstruction_pipeline.py`の2クラス等）を含む全162件の一覧は本調査の生データ（各エージェントのスクラッチパッド出力）に保持している。

### 分岐カバレッジのスポットチェック（テスト対象だが一部分岐が未カバー）

- **`validation.py:55` `validate_round`**（304行、64分岐、リポジトリ最大級）: 抽出した約31種類の`ValidationIssue`コードのうち、テストで確認できたのは9種類のみ。**残り約20種類（`duplicate_round_id`、`invalid_score_delta`、`reach_missing_discard`、`invalid_meld_tiles`等）は`tests/`内に一切言及なし。** 最終出力の正当性を守る最重要ゲートの一つであり、優先的なレビュー候補。
- **`learned_tile_classifier.py:47` `validate_hog_colour_model_payload`**（本番モデル来歴のfail-closed検証、約15種の`ValueError`分岐）: テストされているのは2分岐のみ（「parameters differ」「provenance is required」）。**残り約13分岐（「tile label mapping differs」「provenance trainingSamples count differs」等、いずれも不正モデルを正しく拒否できるかを保証する分岐）が無テスト。**
- **`liability.py:66` `LiabilityTracker.record`**（17分岐）: 全体的にはよくテストされているが、「同一の役牌セットを二重に成立させることはできない」`ValueError`（79行目）のみ未テストと確認。

---

## 9. 重複実装・似た関数の候補抽出

### 9-1. `src/mleague_haihu_creator/` 内（10クラスタ）

| 関数/クラス名 | 重複箇所 | 状況 |
|---|---|---|
| `sha256_file` | `fact_check.py:13`／`frozen_evaluation.py:43`／`video.py:14` | 3箇所で類似実装。**`frozen_evaluation.py`版のみ大文字hex、他2箇所は小文字hex**という潜在的な不整合あり |
| `_read_rgb` / `_rgb` | `cli.py:1146`／`later_river_confirmation.py:15`／`river_action_scan.py:14`／`river_slot_occupancy.py:19`／`draw_motion.py:19`／`draw_pickup_evidence.py:18` | 6箇所すべて完全に同一の3行実装 |
| `normalize_tile` / `_normalize_tile` | `hand_continuity.py:11`／`raw_encoding.py:29`／`reference_round_evaluation.py:27`／`hand_recognition.py:34`／`meld_inventory.py:11` | 赤5正規化`{51:15,52:25,53:35}`が5箇所に同一コピー |
| `_box_iou` | `event_grouping.py:6`／`river_tracking.py:236` | `event_grouping.py`版のみ面積を0未満にクランプ。**実際の挙動差異あり**（不正なボックスで負の面積が生じうる） |
| `_light_face_mask` | `action_tracking.py:29`／`hand_vision.py:28` | 同名・同目的だがHSV基準とRGB基準で計算式自体が乖離。意図的な画角差か要確認 |
| `_table_felt_mask` / `_felt_mask` | `action_tracking.py:34`＝`river_tracking.py:303`（同一閾値）／`scene_scan.py:222`（同名だが別アルゴリズム） | 2箇所は完全コピー、1箇所は同名別実装 |
| `_signature` | `action_scan.py:43`／`round_observation.py:139` | 実質的に完全一致（画像を32×18へリサイズしHSVへ変換する簡易フィンガープリント） |
| `_cell_text` | `participant_panel.py:263`／`round_overlay_ocr.py:119` | ソートキーのみ異なるほぼ同一実装 |
| `_text_key` | `participant_panel.py:65`／`physical_nameplate_ocr.py:48` | 同目的・異なる正規化手順 |
| `_review` / `_issue` ファクトリパターン | `kan_evidence.py`／`manifest_assembly.py`／`result_observation.py`（`_review`）、`physical_timeline.py`／`validation.py`（`_issue`） | dataclass生成の定型パターンが計5箇所で個別実装 |

### 9-2. `tools/`・`scripts/` 内（7クラスタ）

- **牌レビューキュー生成クラスタ（5ファイル）**: `build_confidence_band_tile_review.py`、`build_high_confidence_tile_review.py`、`build_low_confidence_tile_review.py`、`build_three_band_tile_triage.py`、`exclude_near_duplicate_review_candidates.py`。いずれもHOG+色特徴でSVMを学習し閾値でバンド分割する同一パイプラインを実装。`build_three_band_tile_triage.py`が最も発展した版（review policy連携・近傍重複除外を追加）で、旧世代の単一/2バンド版を実質的に置き換えているが、旧版は削除されていない。
- **「reject remaining」ペア**: `reject_remaining_review_band.py`と`reject_remaining_unclassified.py`が`_read_jsonl`/`_write_jsonl`ヘルパー（15行程度）を完全同一コピーで保持。`exclude_near_duplicate_review_candidates.py`にも同じヘルパーが3箇所目として存在。
- **「証拠ゲート」生成クラスタ（5ファイル）**: `build_river_count_gate_evidence.py`、`build_river_count_wiring_evidence.py`、`build_tile004_evidence.py`、`build_turn_rotation_gate_evidence.py`、`build_workflow_review_status_evidence.py`。各ファイルの約半分が`_sha256()`/`_write_json()`/JUnit XML解析/claim JSONテンプレートの定型ボイラープレートで、チケットごとに再実装されている。
- **HOG特徴量の3通りの独自実装**: `build_high_confidence_tile_review.py`（10×6セル）、`auto_sort_high_confidence_hand_tiles.py`（12×8セル）が独自Sobel勾配ヒストグラムHOGを別グリッドで実装し、`tools/train_hand_band_classifier.py`は`cv2.HOGDescriptor`ベースの第3の実装を使用。
- **手牌行検査ペア**: `inspect_hand_rows.py`と`inspect_rectified_rows.py` — ほぼ同一のコンタクトシート生成ロジック。
- **牌予測検査ペア**: `inspect_tile_predictions.py`（単一フレーム）と`inspect_temporal_tile_predictions.py`（複数フレーム）— 同一の5分類器セットを使用、後者は前者の一般化版。
- **分類器評価ペア**: `evaluate_hand_tile_classifier.py`と`evaluate_resnet_tile_classifier.py` — マニフェスト読込→fold評価→レポート出力という同一の骨格を共有。

---

## 10. 古そうなコメント/docstring候補

### 10-1. `src/` 内

- `tile_faces.py:433-446` `detect_row_geometry_multi_angle`のdocstringが「Provisional: not wired into production」と書いているが、`hand_recognition.py:242,393`から本番の手牌認識経路（`_extract_predictions_by_count`）内で無条件に呼ばれている（コミット`696e3ae`で結線済み。[BUG_KNOWLEDGE_BASE.md:1489](./BUG_KNOWLEDGE_BASE.md)も結線済みと確認済み）。結線時にdocstring更新が漏れたとみられる。
- `automatic_river_scan.py:1647` `_attach_automatic_plate_classes`のdocstringが「診断用に保持」と書くが、§1で確認したとおり呼び出し箇所が皆無であり、診断経路としても現在は機能していない。

「old」に言及する他の2箇所（`hand_angle_router.py:358-359`、`tile_faces.py:747`）は確認の結果、現行の閾値が過去手法と異なる理由を説明する正確な履歴コメントであり、古い・矛盾したコメントには該当しないと判定した。

### 10-2. `tools/`・`scripts/` 内

- `tools/extract_post_meld_hand_candidates.py:365-380` — CLIデフォルトが特定の1回限りのパイロット実行に固定されたまま（`--video`が`D:\OBS\M\2026-07-20 09-18-39.mp4`、`--output-root`が`tmp/post_meld_hand_candidates/pilotmeld0720`、`OUTPUT_PREFIX="pilotmeld0720_"`）。同ディレクトリの`extract_hand_band_full_scan_candidates.py`が、この手法を「旧手法」として扱う設計になっている（旧実行済み区間をスキップする仕組みを持つ）ことと整合しない古い既定値。
- `tools/extract_post_meld_hand_candidates.py:139`・`tools/batch_extract_post_meld_candidates.py:139` — `--model`の既定値が旧・非階層型モデル（`tmp/hand_band_classifier/hand_band_classifier.joblib`、フラット6クラス）を指している。同じ`tools/`配下の`auto_sort_hand_band_legacy_assets.py`はこのクラス体系を`OLD_LABELS`と明示的に呼んでおり、現行の本番経路（`tools/predict_hand_bands_for_video.py`、docsから現行参照される階層型モデル）とは既に世代が異なる。

---

## 付記：本調査の限界

- 静的解析・grepベースの調査であり、実行時カバレッジ計測やモデル精度評価は行っていない。§8の「未テスト」判定は名前参照の有無によるヒューリスティックであり、間接呼び出しを完全には検出できない。
- §6のBUG_KNOWLEDGE_BASE突き合わせは、コードが記述と整合しているかの軽い確認にとどまり、バグの実際の解消状況を判定するものではない（[AGENTS.md](../../AGENTS.md)が定める証拠ゲート付き報告の対象外）。
- §3で個別列挙しなかった`BUG_KNOWLEDGE_BASE.md`内の`tmp/<run>/...`日付付き証拠パスは全件を確認しておらず、直近分のみ抜き取り確認済み（該当箇所は生存を確認済み）。
- 本書の各項目は「候補」であり、着手可否・優先順位はユーザー承認のうえ、必要に応じて`ISSUE_TRACKER.md`等の正本文書へ個別に起票してから判断すること（[AGENTS.md](../../AGENTS.md)の着手前確認ルールに従う）。

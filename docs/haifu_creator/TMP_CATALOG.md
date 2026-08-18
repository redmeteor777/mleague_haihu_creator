# tmp/ カタログと整理方針

最終更新: 2026-08-15
作成根拠: `du -sh`実測（`tmp/`合計12GB、130トップレベルディレクトリ）と、`docs/`配下Markdown全体への`tmp/<ディレクトリ名>`文字列一致によるgrep突合。

## 1. 分類基準

各ディレクトリを次の4区分へ機械的に分類した。

| 区分 | 判定基準 | 件数 | 合計サイズ |
|---|---|---:|---:|
| A. pytest残骸 | ディレクトリ名が`pytest_`・`pytest-`で始まる、または`pytest_tmp`・`pytest_runs` | 72 | 約0.02GB |
| B. 引用あり（証跡・現行ドキュメントから参照済み） | `docs/`配下いずれかのMarkdownが`tmp/<name>`という文字列を含む | 25 | 約10.29GB |
| C. 旧・無関係（別チケットの完了済み診断出力） | 名称・更新日からHAND-001系列と無関係と判定した13件（下記2.3節） | 13 | 約0.80GB |
| D. 最近・未引用（個別確認が必要） | 上記いずれにも該当しない20件 | 20 | 約0.12GB |

**重要な注意**: 「引用0件」は「不要」を意味しない。ドキュメントが具体的なパスを文中に書いていないだけで、直近の作業成果物であるケースが区分Dに複数含まれる（例: `pytest_acl_validation_20260813102000`はBUG-049本文で`証拠: tmp/pytest_acl_validation_20260813102000/validation.json`として引用されているはずだが、実際のファイル内容確認時点の文字列と本カタログ生成時のgrepパターンが厳密一致しなかった可能性がある。自動判定を機械的な一次スクリーニングとして使い、削除前に必ず個別確認する)。

## 2. 各区分の内訳

### 2.1 区分A: pytest残骸（削除候補、リスク低）

`pyproject.toml`から固定`--basetemp=tmp/pytest_tmp`が撤廃され、ルート`conftest.py`が実行ごとに`tmp/pytest_runs/<run-id>/basetemp`を生成・自己削除する方式へ移行済み（BUG-049再発防止、2026-08-13）。したがって`pytest_`・`pytest-`で始まる72ディレクトリは、この移行より前に作られた残骸であり、現行の仕組みはこれらを一切参照しない。`tmp/pytest_tmp`（0ファイル）自体も同様に旧方式の残骸。

代表例（全72件は本書末尾の生データ参照）: `pytest-workflow`, `pytest_full_20260802_01`〜`03`, `pytest_tile004_evidence`, `pytest_river_slot_occupancy_01`〜`03`等。

### 2.2 区分B: 引用あり（削除しない）

`hand_label_material`(1.9G)・`full_sample`(2.9G)・`post_meld_hand_candidates`(978M)・`hand_band_model_comparison_20260813`(1.2G)・`hand_band_migration_20260813101145`(849M)・`hand_band_auto_sort`(668M)・`pipeline_evaluation`(870M)・`hand_band_classifier`(329M)・`tile004_migration`(122M)・`automatic_evaluation_20260726`(351M)ほか。BUG_KNOWLEDGE_BASE.mdまたはいずれかのCHECKLIST.mdから具体的パスで参照されている。

### 2.3 区分C: 旧・無関係（削除候補、要最終確認）

HAND-001／手牌長分類系列とは異なる、別チケット（ネームプレート・参加者パネル等）の完了済み診断出力とみられるもの。

| ディレクトリ | サイズ | 最終更新 |
|---|---:|---|
| `diagnostic_player_panel_boundary_20260731` | 223M | 07-31 |
| `diagnostic_opening_participants_20260731` | 198M | 08-02 |
| `diagnostic_player_panel_20260731` | 139M | 07-31 |
| `hand001_diagnostic` | 140M | 08-09 |
| `call_samples` | 76M | 07-21 |
| `keyframe_benchmark` | 14M | 07-27 |
| `sample_162857` | 11M | 07-12 |
| `kan_audit` | 8.2M | 07-13 |
| `result_check` | 2.3M | 07-12 |
| `pon_audit` | 2.1M | 07-12 |
| `audit` | 532K | 07-12 |
| `frames` | 16K | 07-12 |
| `phase1` | 15K | 07-14 |

`hand001_diagnostic`は名称にHAND-001を含むが、`docs/`側に該当パスの引用がない。中身を開いて現行の`手牌領域切り出し`・`手牌長分類`いずれのチェックリストとも接続していないことを確認してから削除対象へ入れる（本書では未確認）。

### 2.4 区分D: 最近・未引用（個別確認が必要）

| ディレクトリ | サイズ | 最終更新 | 備考 |
|---|---:|---|---|
| `hand_band_auto_sort_scratch_20260813_legacy_assets` | 70M | 08-13 | **要調査**。`tools/auto_sort_hand_band_legacy_assets.py`の設計上、検証成功時にscratchは自動削除される契約だった。1,773ファイルが残っている＝検証が失敗して削除されなかったか、削除ステップ自体が未実行の可能性がある。削除前に、対応する`tmp/hand_band_auto_sort/`run側の`source_integrity.json`等で検証成功が記録されているか確認する必要がある。 |
| `hand_length_roi_comparison_150` | 14M | 08-13 | BUG-050系列の中間診断。同種の後続版（`hand_length_roi_evaluation_rectified_band`等、区分Bで引用済み）に置き換わっている可能性が高い。 |
| `hand_length_roi_evaluation_search_polygon` | 13M | 08-12 | 同上。 |
| `hand_length_roi_evaluation_side_guards` | 9.6M | 08-13 | 同上。 |
| `hand_length_roi_evaluation_side_guards_vectorized` | 9.5M | 08-13 | 同上。 |
| `hand_angle_b` | 5.1M | 08-11 | アングルB調査初期の成果物。`angle_investigation_report.md`等、後続文書に置き換わっている可能性。 |
| `hand_angle_router_ab_sample` | 3.7M | 08-15 | 直近のANGLE_ROUTER_DESIGN関連作業。現在進行中の可能性が高く削除しない。 |
| `hand_angle_router_stage1` | 500K | 08-15 | 同上。 |
| `hand_band_prediction` | 480K | 08-10 | 用途不明、個別確認要。 |
| `nameplate_angle_router` | 84K | 08-15 | 直近のネームプレート角度関連作業。削除しない。 |
| `report_claims` | 77K | 08-02 | 用途不明、個別確認要。 |
| `pipeline_split_band` | 68K | 08-09 | evidence.json系、小容量。 |
| `hand_label_material_evidence` | 68K | 08-09 | 同上。 |
| `hand_band_angle_retrain` | 68K | 08-15 | 直近作業、削除しない。 |
| `hand_band_monitor` | 32K | 08-15 | `tools/monitor_hand_band_sorting.py`の`--json-output`保存先。継続利用中の可能性が高い。 |
| `hand_label_band_truth_evidence` | 4.0K | 08-10 | evidence.json系、小容量。 |
| `hand_extraction_band_score_evidence` | 4.0K | 08-10 | 同上。 |
| `extraction_failure_investigation_evidence` | 4.0K | 08-10 | 同上。 |
| `presort_hand_label_evidence` | 4.0K | 08-09 | 同上。 |
| `hand_label_sheets_evidence` | 4.0K | 08-09 | 同上。 |

08-15更新の項目（`hand_angle_router_*`・`nameplate_angle_router`・`hand_band_angle_retrain`・`hand_band_monitor`）は直近の進行中作業であるため、本書では削除候補に含めない。

## 3. 整理方針（提案）

優先度順に3段階を提案する。実行はしていない。

1. **即実行してよい（リスク最小）**: 区分Aのpytest残骸72件（合計約0.02GB）を削除する。現行の仕組み（`conftest.py`）が一切参照しないことをコード上確認済み。
2. **個別確認後に実行**: 区分Dのうち、evidence.json等の小容量（4.0K〜68K）8件と、`hand_band_auto_sort_scratch_20260813_legacy_assets`（70M）。特に後者は、削除前に検証成否の記録を確認する（上記2.4節）。
3. **ユーザー最終確認の上で実行**: 区分Cの旧・無関係13件（合計0.80GB）。中身が本当に他チケットで使われていないかを、該当チケット（`ID-002`等）の現在のCHECKLISTから再確認してから削除する。

区分Bおよび08-15更新の直近作業（区分D内）は削除しない。

## 4. 生データ

全130件の実測値（サイズ・ファイル数・最終更新日・引用件数）は次を参照する。

`tmp/hand_label_material/`等の詳細な中身（`sort_by_count/`のフォルダ構成等）は本カタログの対象外。トップレベルディレクトリの棚卸のみを扱う。

| 引用件数 | サイズ | ファイル数 | 最終更新 | ディレクトリ |
|---:|---:|---:|---|---|
| 13 | 2.9G | 29802 | 2026-08-09 | `full_sample` |
| 7 | 1.9G | 125165 | 2026-08-11 | `hand_label_material` |
| 2 | 1.2G | 25849 | 2026-08-13 | `hand_band_model_comparison_20260813` |
| 1 | 978M | 23924 | 2026-08-11 | `post_meld_hand_candidates` |
| 1 | 870M | 29703 | 2026-07-31 | `pipeline_evaluation` |
| 1 | 849M | 21690 | 2026-08-13 | `hand_band_migration_20260813101145` |
| 5 | 668M | 16079 | 2026-08-15 | `hand_band_auto_sort` |
| 2 | 351M | 4664 | 2026-07-26 | `automatic_evaluation_20260726` |
| 1 | 329M | 6 | 2026-08-15 | `hand_band_classifier` |
| 0 | 223M | 2578 | 2026-07-31 | `diagnostic_player_panel_boundary_20260731` |
| 0 | 198M | 623 | 2026-08-02 | `diagnostic_opening_participants_20260731` |
| 1 | 169M | 7133 | 2026-08-12 | `snapshot_hand_gate_experiment` |
| 0 | 140M | 3442 | 2026-08-09 | `hand001_diagnostic` |
| 0 | 139M | 1513 | 2026-07-31 | `diagnostic_player_panel_20260731` |
| 4 | 122M | 6 | 2026-08-09 | `tile004_migration` |
| 0 | 76M | 1517 | 2026-07-21 | `call_samples` |
| 0 | 70M | 1773 | 2026-08-13 | `hand_band_auto_sort_scratch_20260813_legacy_assets` |
| 0 | 14M | 436 | 2026-07-27 | `keyframe_benchmark` |
| 0 | 14M | 156 | 2026-08-13 | `hand_length_roi_comparison_150` |
| 1 | 13M | 156 | 2026-08-13 | `hand_length_roi_side_guard_comparison_150` |
| 1 | 13M | 140 | 2026-08-12 | `hand_length_roi_evaluation_short_sample` |
| 0 | 13M | 139 | 2026-08-12 | `hand_length_roi_evaluation_search_polygon` |
| 0 | 11M | 4 | 2026-07-12 | `sample_162857` |
| 1 | 9.6M | 132 | 2026-08-13 | `hand_length_roi_evaluation_rectified_band` |
| 0 | 9.6M | 135 | 2026-08-13 | `hand_length_roi_evaluation_side_guards` |
| 0 | 9.5M | 135 | 2026-08-13 | `hand_length_roi_evaluation_side_guards_vectorized` |
| 1 | 8.9M | 2 | 2026-08-13 | `hand_band_inventory_20260813101105` |
| 0 | 8.2M | 11 | 2026-07-13 | `kan_audit` |
| 1 | 7.4M | 3 | 2026-08-15 | `nameplate_angle_full_evaluation` |
| 0 | 5.1M | 8 | 2026-08-11 | `hand_angle_b` |
| 0 | 3.7M | 12 | 2026-08-15 | `hand_angle_router_ab_sample` |
| 0 | 2.3M | 16 | 2026-07-12 | `result_check` |
| 0 | 2.1M | 5 | 2026-07-12 | `pon_audit` |
| 0 | 967K | 308 | 2026-08-10 | `pytest_band_truth_full_20260810` |
| 0 | 945K | 297 | 2026-08-09 | `pytest_hand_label_sheets_full_20260809` |
| 0 | 937K | 297 | 2026-08-09 | `pytest_presort_full_20260809` |
| 0 | 805K | 282 | 2026-08-09 | `pytest_tmp_hand_label_material_full` |
| 0 | 799K | 272 | 2026-08-09 | `pytest_tmp_pipeline_split_band_full` |
| 0 | 799K | 272 | 2026-08-09 | `pytest_tmp_hand_geometry_score_full` |
| 0 | 780K | 265 | 2026-08-09 | `pytest_tmp_workflow_review_status` |
| 0 | 780K | 265 | 2026-08-09 | `pytest_tmp_turn_rotation_full` |
| 0 | 723K | 249 | 2026-08-09 | `pytest_tmp_river_count_wiring` |
| 0 | 723K | 249 | 2026-08-09 | `pytest_tile004_final` |
| 0 | 723K | 249 | 2026-08-09 | `pytest_tile004_evidence_r2` |
| 0 | 722K | 248 | 2026-08-09 | `pytest_tile004_evidence` |
| 0 | 707K | 242 | 2026-08-09 | `pytest_full_discard_classifier_experiment_02` |
| 0 | 707K | 242 | 2026-08-09 | `pytest_full_discard_classifier_experiment_01` |
| 0 | 703K | 242 | 2026-08-09 | `pytest_full_river_slot_01` |
| 0 | 639K | 202 | 2026-08-02 | `pytest_full_20260802_01` |
| 0 | 635K | 202 | 2026-08-02 | `pytest_full_terminal_retract_01` |
| 0 | 635K | 202 | 2026-08-02 | `pytest_full_20260802_03` |
| 0 | 635K | 202 | 2026-08-02 | `pytest_full_20260802_02` |
| 0 | 532K | 1 | 2026-07-12 | `audit` |
| 0 | 500K | 9 | 2026-08-15 | `hand_angle_router_stage1` |
| 0 | 480K | 2 | 2026-08-10 | `hand_band_prediction` |
| 1 | 376K | 4 | 2026-08-13 | `hand_band_search_experiment` |
| 0 | 322K | 91 | 2026-07-26 | `pytest_training_candidates_full_20260726_2` |
| 1 | 320K | 6 | 2026-08-09 | `discard_tile_classifier_experiment_20260809` |
| 0 | 244K | 73 | 2026-07-20 | `pytest-followup-scenes-full` |
| 0 | 244K | 73 | 2026-07-20 | `pytest-final-20260720-1` |
| 0 | 244K | 73 | 2026-07-20 | `pytest-confidence-full` |
| 0 | 238K | 71 | 2026-07-20 | `pytest-full-final` |
| 0 | 229K | 66 | 2026-07-20 | `pytest-full-20260720` |
| 0 | 148K | 4 | 2026-08-13 | `pytest_acl_validation_20260813102000` |
| 0 | 140K | 15 | 2026-08-09 | `pytest_hand_label_sheets_target_20260809` |
| 0 | 138K | 38 | 2026-08-09 | `pytest_tmp_workflow_reviews` |
| 0 | 125K | 35 | 2026-07-20 | `pytest-output-gate` |
| 1 | 108K | 3 | 2026-08-15 | `nameplate_angle_sample` |
| 0 | 103K | 27 | 2026-07-20 | `pytest-workflow` |
| 1 | 100K | 3 | 2026-08-09 | `turn_rotation_gate` |
| 1 | 88K | 5 | 2026-08-13 | `hand_band_shared_component` |
| 0 | 88K | 23 | 2026-07-20 | `pytest-fact-check` |
| 0 | 84K | 4 | 2026-08-15 | `nameplate_angle_router` |
| 0 | 77K | 7 | 2026-08-02 | `report_claims` |
| 1 | 68K | 3 | 2026-08-09 | `workflow_review_status` |
| 1 | 68K | 3 | 2026-08-09 | `river_count_wiring` |
| 1 | 68K | 3 | 2026-08-09 | `river_count_gate` |
| 1 | 68K | 3 | 2026-08-09 | `hand_geometry_score` |
| 0 | 68K | 3 | 2026-08-09 | `pipeline_split_band` |
| 0 | 68K | 3 | 2026-08-09 | `hand_label_material_evidence` |
| 0 | 68K | 1 | 2026-08-15 | `hand_band_angle_retrain` |
| 0 | 64K | 40 | 2026-08-09 | `pytest_river_slot_occupancy_03` |
| 0 | 52K | 32 | 2026-08-09 | `pytest_river_slot_occupancy_02` |
| 0 | 49K | 14 | 2026-07-20 | `pytest-workflow3` |
| 0 | 49K | 14 | 2026-07-20 | `pytest-physical-beam` |
| 0 | 40K | 24 | 2026-08-09 | `pytest_river_slot_occupancy_01` |
| 0 | 32K | 4 | 2026-08-15 | `hand_band_monitor` |
| 0 | 26K | 11 | 2026-08-10 | `pytest_band_truth_target_20260810` |
| 0 | 24K | 7 | 2026-07-20 | `pytest-workflow2` |
| 0 | 19K | 7 | 2026-07-20 | `pytest-pixel-exemplar` |
| 0 | 16K | 2 | 2026-07-12 | `frames` |
| 0 | 15K | 4 | 2026-07-14 | `phase1` |
| 0 | 15K | 11 | 2026-08-09 | `pytest_tmp_hand_geometry_score` |
| 0 | 14K | 6 | 2026-07-20 | `pytest-alignment` |
| 0 | 14K | 6 | 2026-07-20 | `pytest-alignment3` |
| 0 | 14K | 6 | 2026-07-20 | `pytest-alignment2` |
| 0 | 14K | 3 | 2026-08-02 | `pytest_gate_20260802_01` |
| 0 | 14K | 10 | 2026-08-09 | `pytest_tmp_hand_label_material_unit` |
| 0 | 8.0K | 1 | 2026-08-02 | `pytest_participant_carry_01` |
| 0 | 6.0K | 2 | 2026-08-10 | `pytest_hand_band_score_target_20260810` |
| 0 | 6.0K | 2 | 2026-08-02 | `pytest_terminal_retract_01` |
| 0 | 6.0K | 2 | 2026-08-02 | `pytest_terminal_20260802_01` |
| 0 | 5.0K | 1 | 2026-07-20 | `pytest-recognition-frames` |
| 0 | 5.0K | 1 | 2026-07-20 | `pytest-hand-segments` |
| 0 | 4.0K | 1 | 2026-08-10 | `hand_label_band_truth_evidence` |
| 0 | 4.0K | 1 | 2026-08-10 | `hand_extraction_band_score_evidence` |
| 0 | 4.0K | 1 | 2026-08-10 | `extraction_failure_investigation_evidence` |
| 0 | 4.0K | 1 | 2026-08-09 | `presort_hand_label_evidence` |
| 0 | 4.0K | 1 | 2026-08-09 | `hand_label_sheets_evidence` |
| 1 | 0 | 0 | 2026-08-15 | `pytest_runs` |
| 1 | 0 | 0 | 2026-08-13 | `pytest_tmp` |
| 0 | 0 | 0 | 2026-08-10 | `pytest_hand_band_score_full_20260810` |
| 0 | 0 | 0 | 2026-08-10 | `pytest_extraction_failure_full_20260810` |
| 0 | 0 | 0 | 2026-08-09 | `pytest_tile004_target_r3` |
| 0 | 0 | 0 | 2026-08-09 | `pytest_tile004_target_r2` |
| 0 | 0 | 0 | 2026-08-09 | `pytest_tile004_full_r4` |
| 0 | 0 | 0 | 2026-08-09 | `pytest_river_count_gate_full` |
| 0 | 0 | 0 | 2026-08-09 | `pytest_presort_guard_full_20260809` |
| 0 | 0 | 0 | 2026-08-09 | `pytest_presort_evidence_full_20260809` |
| 0 | 0 | 0 | 2026-08-02 | `pytest_eval_20260802_02` |
| 0 | 0 | 0 | 2026-08-02 | `pytest_eval_20260802_01` |
| 0 | 0 | 0 | 2026-07-30 | `pytest_tile_policy` |
| 0 | 0 | 0 | 2026-07-30 | `pytest_frozen_review_final` |
| 0 | 0 | 0 | 2026-07-26 | `pytest_single_tile_final_20260726` |
| 0 | 0 | 0 | 2026-07-24 | `pytest-20260724-river-refine` |
| 0 | 0 | 0 | 2026-07-24 | `pytest-20260724-river-action` |
| 0 | 0 | 0 | 2026-07-24 | `pytest-20260724-river-action-v2` |
| 0 | 0 | 0 | 2026-07-24 | `pytest-20260724-identity-cut` |
| 0 | 0 | 0 | 2026-07-20 | `pytest-full-after-vision` |
| 0 | 0 | 0 | 2026-07-20 | `pytest-confidence-2` |

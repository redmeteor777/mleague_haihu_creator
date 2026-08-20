# 設計 vs 実装 照合調査（2026-08-19）

最終更新: 2026-08-19

## 0. 結論サマリー

[PIPELINE_PROCESSING_ORDER_REVIEW_20260819.md](./PIPELINE_PROCESSING_ORDER_REVIEW_20260819.md)で確認した「`run`は状態復元以降しか自動結線していない」という構造的ギャップを踏まえ、`src/mleague_haihu_creator/`配下の全81モジュール（`cli.py`・`__init__.py`・`__main__.py`を除く全ファイル）について、①実装成熟度（stub/partial/full）、②CLI配線、③自動`run`経路への配線、④テストの有無と性質、⑤設計文書との整合度を1件ずつ照合した。

**3つの質問への直接回答:**

1. **着手している箇所・していない箇所**: 81モジュールのうち**stub（未実装同然）は0件**。ほぼ全モジュールが単体では「設計文言どおりに機能するロジック」を持つ。つまり「未着手のコンポーネント」はごく少数（後述§6）で、大半は**「実装はされているが、互いに繋がっていない」**状態にある。
2. **パイプラインそのもののスケルトンの有無**: **後半（stage 5-10: 状態復元〜検証〜raw出力）には、コードとしての骨格が実在する。** `workflow.run_manifest_pipeline`が19モジュール中15モジュールを実際に呼び出す1本の自動処理チェーンを構成している。一方**前半（stage 0-4: 動画登録〜認識〜選手識別）には骨格が存在しない。** 個々の認識コンポーネント（対局識別・場面分割・選手識別・副露/河/動作検出・手牌/牌種認識、計59モジュール）はいずれも独立したCLIサブコマンドとして完結しているが、それらを束ねて後半の`run`へ供給する自動経路は、`participant_panel.validate_participant_artifact`（既存participants.jsonの再検証のみ）を除いて一切存在しない。
3. **現状の実装がどこまで設計を満たしているか**: 個々のコンポーネントの**アルゴリズムとしての設計忠実度は総じて高い**（BD/DDの数式・分岐・データ構造をほぼそのまま実装している例が大半）。しかし、①部品間の結線が多数の箇所で欠落しており（§4-1）、②後半の骨格自体も**実映像由来の入力を一度も通した証拠がなく**（全モジュールのテストが合成・手作りデータのみ、§4-4）、③認識精度そのものがDD要求水準に届いていないことをコード・ドキュメント双方が自己申告している（§4-3）。したがって、「設計を満たしているか」という問いには、**個別コンポーネント単位ではおおむね忠実、パイプライン全体としては未達**という二段構えの回答になる。

以下、§1で全体集計、§2でBDステージ別の詳細、§3でスケルトンの実態、§4で横断的な構造的問題、§5で着手/未着手マトリクス、§6で本調査の限界を述べる。既存ドキュメント・実装は変更していない。

---

## 1. 全体集計（81モジュール）

4つの調査グループ（対局識別・場面・選手識別／副露・河・動作検出／手牌・牌種認識／状態復元・局結果・検証・出力）ごとの内訳。

| グループ | 対象モジュール数 | full | partial | stub | not-applicable/不明 |
|---|---:|---:|---:|---:|---:|
| A: 対局識別・場面索引・選手識別（BD §9-10 / DD §6-11） | 22 | 17 | 5 | 0 | 0（个别にnot-applicable/不明の判定あり、後述） |
| B: 副露・カン・ドラ・河・打牌/ツモ動作検出（BD §12-13 / DD §13.2-14） | 21 | 19 | 2 | 0 | 0 |
| C: 手牌領域・牌分割・牌種分類（BD §11 / DD §12-13） | 16 | 15※ | 0※ | 0 | 0 |
| D: 状態復元・局結果・検証・raw出力（BD §12.1-19 / DD §15-26） | 22 | 11 | 9 | 0 | 1（domain.py） |
| **合計** | **81** | **62** | **16** | **0** | **1+α** |

※グループCは「full 15」と報告されたが、`tile_faces.py`（本番経路はfullだが設計要求精度に届かず、より高精度な代替実装が未採用のまま並存）と`hand_band.py`（推論APIはfullだが角度B対応版が本番から呼ばれない）の2件は実質的に部分的ギャップを抱えており、単純な二値分類では表現しきれない。詳細は§4-3参照。

**最大の所見: 81モジュール中、真のstub（関数はあるがpass同然・ハードコードのみ）は1件も見つからなかった。** このコードベースの課題は「コードが書かれていないこと」ではなく、「書かれた部品どうしが繋がっていないこと」「精度が設計要求に届いていないことを自覚しながら未解決のまま残っていること」の2点に集約される。

### 配線状況（自動`run`経路 = `workflow.run_manifest_pipeline`への到達）

| グループ | run経路へ到達するモジュール数 | 内容 |
|---|---:|---|
| A（22モジュール） | 1（`participant_panel.validate_participant_artifact`のみ） | 実際の抽出処理（OCR・クラスタリング・下部パネル読取等）は21モジュールすべて未到達 |
| B（21モジュール） | 1（`physical_timeline.py`のみ、ただし後述の理由で実質バイパス） | 副露・河・動作検出の実処理20モジュールは全て未到達 |
| C（16モジュール） | 0 | 手牌領域・牌分割・牌種分類は1つも自動`run`経路に乗っていない |
| D（22モジュール） | 15前後（`hand_continuity`, `turn_tracking`, `state_reconstruction`, `beam_search`, `reconstruction_pipeline`, `manifest_assembly`※, `liability`, `round_state`, `result_observation`, `validation`, `raw_encoding`, `game_export`, `export_pipeline`, `fact_check`, `workflow`, `review`, `artifacts`） | `manifest_assembly`は`assemble`という`run`の**前段**の別コマンドであり、`run`自体からは呼ばれない。`attempt_boundary.py`・`evaluation.py`・`domain.py`・`errors.py`は未到達または部分的。 |

---

## 2. BDステージ別の詳細

### 2-1. stage 0-2, 4（対局識別・場面索引・選手識別）— グループA

**着手済みで設計に忠実な例:**

- `video.py`（動画プローブ）、`schedule.py`（公式予定取得）、`identity.py`（対局識別）、`nameplate_classifier.py`（ネームプレート4クラス分類）、`participant_panel.py`（下部4選手パネルOCR＋独立ゲート）は、DD該当章の数式・フィールド名まで一致度の高い実装。
- `participant_panel.py`は本調査対象81モジュール中もっとも設計文書との一致度が高いと評価された。

**部分実装・未接続:**

- `season_profile.py`: 2025-26のみ登録済みで、BD §8.2が要求する「2026-27以降の新規プロファイル＋適合試験」の**適合試験フレームワーク自体が存在しない**（未知シーズンで安全停止する仕組みはある）。
- `scene_scan.py`: DD §8の粗分類（`ScanSceneClass`＝table/cutaway/non_match）は実装済みだが、BD §9が要求する9分類（手牌クローズアップ／スコアボード／局結果／半荘結果／リプレイ／CM等）への詳細分類器が**リポジトリ全体に存在しない**。
- `subject_tracking.py`と`round_observation.py`の間に設計原則の矛盾がある（§4-2で詳述）。
- `score_identity.py`（点棒表示による選手候補、DD §11）は単体としては設計どおり実装・テスト済みだが、**呼び出し元が皆無で完全に孤立**している。
- `hand_angle_participant_gate.py`/`hand_angle_router.py`/`hand_angle_upper_router.py`の3モジュールは対応するBD/DD章が見当たらず（画角A/B判定という別課題領域）、`tools/`配下スクリプトからのみ到達可能。`hand_band.py`（本番手牌認識）はこれらを一切importしない。

### 2-2. stage 3A/3B（副露先行走査・細走査）とstage 13章（河の利用）— グループB

**着手済みで設計に忠実な例:**

- `meld_overlay.py`（副露小窓検出・episode/content state統合）、`meld_inventory.py`（面子在庫スナップショット・加槓検出・`callerTargetCandidates`）、`river_tracking.py`（707行、河ROI・向き分類・重複統合）、`event_grouping.py`、`dora_overlay.py`、`visible_count_tracking.py`は、BD §12.0・§13、DD §13.2・§14の記述とほぼ1対1対応する。`river_tracking.py`は本調査中もっとも設計文言との対応が明確なモジュールと評価された。

**設計上完結しているが接続が切れている例（詳細は§4-1）:**

- `meld_overlay → meld_content → meld_tile_layout → kan_evidence`という副露・槓確定チェーンは、各段がほぼ設計通り実装されているにもかかわらず、3段目の`meld_tile_layout.py`が**リポジトリ内のどこからも呼ばれていない**ため、チェーン全体が一度も自動実行された形跡がない。
- `meld_inventory.py`（caller/target候補対を正しく持つ）と`call_bracketing.py`（単純な時間近接だけで種別未確定のまま前後を挟む簡易版）が並存し、互いに接続されていない（ISSUE_TRACKER `CALL-002`の「変換器の不在」と一致）。

**精度未達を自己申告したまま保持されている例:**

- `river_action_refinement.py`、`later_river_confirmation.py`、`draw_motion.py`、`draw_pickup_evidence.py`はいずれも出力に`"automaticallyPromotable": False`等を明示し、ISSUE_TRACKERの実測値（例: 30fps再走査で完全証拠を得たのは3/32）と符合する。コードは完成しているが、生成物は自己申告で本番証拠として不採用。

### 2-3. stage 3C核心（手牌領域・牌分割・牌種分類）— グループC

このグループは16モジュール全てが「full」水準の実装・専用テストを持つにもかかわらず、**自動`run`経路には1つも到達しない**（`workflow.py`→`reconstruction_pipeline.py`が import するのは`beam_search`/`state_reconstruction`/`physical_timeline`等のみで、手牌認識系は一切含まれない）。

最も重大な発見は`tile_faces.py`の状態である。

- 本番で使われる`split_hand_tiles`（牌1枚単位の分割）は、Ground Truth（21画像/195牌）評価で位置ベース25.6%・多重集合41.5%の精度にとどまる。
- これを改善するために実装・較正・評価まで完了した2つの代替（`split_hand_tiles_v2`、`split_hand_tiles_via_template_matching`）が同じファイル内に「Not wired into production」と明記されたまま存在し、後者はGround Truth評価で本番方式より高精度（多重集合55.9% vs 41.5%）であることが判明済みにもかかわらず、採否判断が保留されている。

これは「未着手」ではなく、**「設計が要求する精度に届かないことを開発者自身が計測・記録しており、より良い代替も用意されているが、本番への切り替え判断だけが止まっている」**状態である。

### 2-4. stage 5-10（状態復元・局結果・検証・raw出力）— グループD

このグループが唯一「複数モジュールを1つの自動チェーンとして実際に結線している」区間であり、`workflow.run_manifest_pipeline`が15前後のモジュールを実際に呼び出す。BD §14の状態仮説探索ハード制約をコード上で1項目ずつ照合した結果は次のとおり。

| BD §14の制約 | 実装状況 |
|---|---|
| 同一牌種5枚以上 | 実装済み |
| 手番外の通常ツモ | 実装済み |
| 不正な位置からのチー | 実装済み |
| 手牌に存在しない牌による副露 | 実装済み |
| 副露後に不要な通常ツモを挟む | 実装済み |
| **副露数と手牌枚数が一致しない** | **ビーム探索段階のハード制約としては未実装**（`validate`段階の事後検証のみ） |
| **リーチ後の不正な手出し** | **未実装**（`reach_declared`集合はあるが打牌分岐で参照されない） |
| 点数遷移が局結果と接続しない | 実装済み（`result_observation.py`） |
| 九種九牌等の途中流局除外 | 実装済み（型として構造的に排除） |
| 暗槓・加槓・大明槓の合計4回超 | 実装済み |
| **海底牌のツモ後にリーチを宣言する** | **機能はあるが未接続**（`TurnTracker.mark_agari_forfeit`/`is_last_live_wall_tile`を状態復元の実行系列が一度も呼ばない） |

11項目中3項目が未実装または未接続。加えて`liability.py`（パオ）は候補生成のみで、最終和了役との突合・支払分布計算が未実装。`attempt_boundary.py`（チョンボ再競技境界）はロジック完結済みだが、実映像から5種の判定信号を供給する認識器がどこにも存在せず、`workflow.py`にも未接続。

---

## 3. 「パイプラインのスケルトン」の実態

「パイプラインそのもののスケルトンの有無」という問いに一言で答えるなら、**「後半だけに実在する」**。

- `workflow.run_manifest_pipeline`は、participant-gate→reconstruct→validate→export→fact-check→finalizeという6ステージを、入力ハッシュ記録による再開性（BD 18.3）付きで実際にコードとして結線している。個々のステージ内部（ビーム探索・局結果解決・rawエンコード・事後比較）も、DD該当章の分岐・数式をかなり忠実に実装している。**これは「配管の絵に留まる設計」ではなく「実際に動くコードの鎖」である。**
- しかし、この鎖を実際に満たすべき入力（牌種を含む手牌候補、河牌候補、副露候補、選手座席）を映像から生成する59モジュール（グループA・B・Cの大半）は、**この鎖の外側で完結する独立したCLIツール群**に留まっている。`assemble`コマンドがこれらの出力をmanifestへ束ねる役割を担うが、`assemble`自体は`run`の前段として人が手動で実行するステップであり、`workflow.py`はこれをimportしない。
- グループDの調査が突き止めた最も重大な事実: **`reconstruct`ステップが、実際に映像認識から生成された（人手で書いていない）manifestを最初から最後まで一度でも消費できた実績を示す証拠が、コード内のどこにも存在しない。** `tests/`配下のstage5-10全モジュールのテストは、例外なく手作りの合成dict/JSON（東1局等の実データ由来ファイルへの参照なし）である。ISSUE_TRACKER記載の「東1局57/57」等の実映像評価数値は、これらのpytestスイート（自動テスト計約310〜580件、[CODEBASE_AUDIT_20260819.md §4-4](./CODEBASE_AUDIT_20260819.md)で件数不整合を既に指摘済み）とは別の、手動またはアドホックスクリプトによる評価の産物である。

したがって、BD/DDが定義する11ステージパイプラインは、**「後半6ステージ分の配管とロジックの箱」としては実在するが、その箱を満たす実データが今のところ一度も流れたことがない**、という意味で「合成入力テストに合格するスケルトン」の域を出ていない。これは前回レビュー（[PIPELINE_PROCESSING_ORDER_REVIEW_20260819.md](./PIPELINE_PROCESSING_ORDER_REVIEW_20260819.md) §6-4）が示した「東1局の手番骨格は一致しているがraw生成は0件」という状況を、モジュール単位の証拠で裏付けるものである。

---

## 4. 横断的な構造的問題

4グループの調査すべてに共通して繰り返し現れたパターンを4つに整理する。

### 4-1. 「設計通りに書かれた完成部品が、呼び出されない」パターン

単発の見落としではなく、コードベース全体に繰り返し現れる構造的な傾向として確認された。

| モジュール／関数 | 状態 |
|---|---|
| `meld_tile_layout.py`（副露牌の物理面判定→槓種シグナル変換） | 完成しているが呼び出し元がsrc内に0件 |
| `kan_evidence.resolve_kan_evidence`/`apply_resolved_kan_event` | 完成しているがCLI・run双方から未到達（ユニットテストのみ） |
| `score_identity.py`（点棒表示による選手候補） | 完成・テスト済みだが呼び出し元が皆無 |
| `tile_review_policy.py`（牌種別レビュー閾値ポリシー） | 完成しているが`cli.py`から未参照、`scripts/`のみ |
| `hand_band.build_hand_band_model_input_for_angle`（角度B対応） | 完成しているが`hand_recognition.py`は角度非対応版のみ呼ぶ |
| `TurnTracker.mark_agari_forfeit`/`is_last_live_wall_tile` | 完成しているが状態復元の実行系列から一度も呼ばれない |
| `attempt_boundary.py`（チョンボ再競技境界判定） | ロジック完結だが上流信号供給元がなく、`workflow.py`にも未接続 |

### 4-2. 同一の設計原則に対する矛盾した二重実装

`subject_tracking.resolve_subject`は「ネームプレート色だけでは`confirmed`に昇格させない」というBD §10.2の中核原則を正しく実装している（`confirmed`を返す分岐が存在しない）。ところが、同じ選手識別データを生成する`round_observation.segment_hand_shots`は、色候補の2フレーム合意＋信頼度0.80以上という条件だけで`HandShot.nameplate_status = "confirmed"`を独自に設定しており、`resolve_subject`を経由しない。同一パイプライン内で同じ設計原則に対して正反対の実装が並存しており、ISSUE_TRACKER `ARCH-005`が指す「`resolve_subject`とは別経路」という記述の実体そのものである。

### 4-3. 精度未達の自己申告

`tile_faces.py`（§2-3）を筆頭に、`river_action_refinement.py`、`later_river_confirmation.py`、`draw_motion.py`、`draw_pickup_evidence.py`、`river_slot_occupancy.py`、`action_scan.py`、`automatic_river_scan.py`など、認識精度を扱う多数のモジュールが、出力artifactへ`"automaticallyPromotable": False`・`"goalDecisionEligible": False`・`"diagnostic_candidates_only"`等のフラグを自ら明示している。これはBD 5.3「誤った自動確定を避ける」方針の誠実な実装である一方、**設計が要求する精度に届いていない箇所がコード上に広く分布している**ことの裏返しでもある。

### 4-4. テストが例外なく合成データのみ

4グループすべての調査で共通して報告された事実: **テスト対象となった全モジュールにおいて、pytestのテストは手作りの合成入力（東家/南家等の作為的な手牌タプル、13枚固定のダミー配牌、A/B/C/Dという仮名の選手等）のみで構成されており、実映像・実フレーム・実manifestから導出されたfixtureは`tests/`配下に一件も見つからなかった。** これは単体レベルの正しさ（ロジックが仕様どおり分岐するか）は検証できるが、実際の認識ノイズ・欠損・曖昧性に対する頑健性は自動テストでは何も保証されていないことを意味する。

---

## 5. 着手/未着手マトリクス

| 区分 | 該当例 |
|---|---|
| **完成・設計に忠実・自動run経路に接続済み** | `hand_continuity.py`、`turn_tracking.py`（一部機能未接続を除く）、`state_reconstruction.py`、`beam_search.py`（一部制約未接続を除く）、`reconstruction_pipeline.py`、`result_observation.py`、`round_state.py`、`validation.py`、`raw_encoding.py`、`game_export.py`、`export_pipeline.py`、`fact_check.py`、`workflow.py`、`physical_timeline.py`（ただし実質バイパス） |
| **完成・設計に忠実・CLI到達可能だがrun未接続** | `video.py`、`schedule.py`、`identity.py`、`scene_scan.py`（詳細分類器は除く）、`nameplate_classifier.py`、`participant_panel.py`、`meld_overlay.py`、`meld_inventory.py`、`meld_content.py`、`river_tracking.py`、`event_grouping.py`、`dora_overlay.py`、`hand_vision.py`、`tile_faces.py`（幾何検出部分）、`tile_classifier.py`、`hand_recognition.py`、`hand_band.py`（角度A限定） 等、59モジュールの大半 |
| **完成だが孤立（CLIからもrunからも実質未到達）** | `meld_tile_layout.py`、`kan_evidence.resolve_kan_evidence`、`score_identity.py`、`tile_review_policy.py`、`hand_angle_router.py`系3モジュール、`attempt_boundary.py`、`evaluation.py` |
| **部分実装（コアはあるが設計の一部条件が未実装）** | `season_profile.py`（適合試験framework）、`subject_tracking.py`（副露消費牌・チームロゴ未統合）、`beam_search.py`（3/11ハード制約未実装）、`liability.py`（確定・支払計算なし）、`manifest_assembly.py`（14枚候補未対応） |
| **精度未達を自己申告したまま保留** | `tile_faces.split_hand_tiles`（本番採用中、25.6-41.5%）とその2つの未採用代替、`river_action_refinement.py`、`draw_motion.py`、`draw_pickup_evidence.py`、`later_river_confirmation.py` |
| **設計文書に対応する記述が見当たらない（不明）** | `hand_angle_participant_gate.py`/`hand_angle_router.py`/`hand_angle_upper_router.py`、`round_overlay_ocr.py`（DD直接記述なしだがSCAN-001/PIPELINE-003に整合） |
| **BD/DDが要求するが実装がどこにも見当たらない（真の未着手）** | 動画からrawまでの単一自動オーケストレーション（stage0-4→run接続、`PIPELINE-001`）、BD §9の9分類SceneClass詳細分類器、SeasonProfileの適合試験framework、レビュー解決・書き戻しワークフロー（`review.py`は生成のみで解決API皆無、`REVIEW-001`）、`export_pipeline`が要求する`spec`（ドラ表示・開始点数・供託等）の自動生成経路 |

---

## 6. 本調査の限界

- 本書は4系統の並列静的コードレビュー（各担当モジュール群についてfile:line単位で裏取り済み）を統合した結果である。実際に`scan`→...→`assemble`→`run`を通しで実行して動作を確認したものではない。
- 「設計との整合」判定は、各エージェントがBD/DDの該当章を読み解いて行った評価であり、アルゴリズムの数学的な正しさや実映像での精度そのものを検証したものではない（それは既存の`ISSUE_TRACKER.md`・`BUG_KNOWLEDGE_BASE.md`が担う領域である）。
- グループCの「full 15/16」という内訳は、報告元エージェントの集計に軽微な過不足があり、本書では該当モジュール（`tile_faces.py`、`hand_band.py`）を文中で個別に注記する形で補正した（§1脚注）。
- 本書はコード修正・文書修正を一切行っていない。§4-1・§5で挙げた「未接続の完成部品」への対応要否は、既存の`ISSUE_TRACKER.md`（`PIPELINE-001`、`CALL-002`、`ARCH-005`、`CHOMBO-001`等）に照らし、着手前にユーザー承認を得たうえで判断すること。

## 7. 参照文書

- [BD_video_haifu_generation.md](./old/policy_20260820/BD_video_haifu_generation.md)
- [DD_video_haifu_generation.md](./old/policy_20260820/DD_video_haifu_generation.md)
- [ISSUE_TRACKER.md](./ISSUE_TRACKER.md)
- [PIPELINE_PROCESSING_ORDER_REVIEW_20260819.md](./PIPELINE_PROCESSING_ORDER_REVIEW_20260819.md)
- [CODEBASE_AUDIT_20260819.md](./CODEBASE_AUDIT_20260819.md)
- `src/mleague_haihu_creator/`配下81モジュール全体

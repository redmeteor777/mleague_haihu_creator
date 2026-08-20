# 牌譜生成パイプラインの処理順序 精査（2026-08-19）

最終更新: 2026-08-19

## 0. 結論サマリー

「動画からraw牌譜を生成するまでの処理順序」には、**設計文書が定める順序**と、**実際にコードとして自動結線されている順序**の間に構造的なギャップがある。

- BD（基本設計）は入力登録からraw確定出力までを1本の10ステージパイプライン（stage 0〜10）として定義している。
- 実装済みのCLIコマンド自体はBDの各ステージにほぼ対応する形で存在するが、**それらを1回のコマンドで動画からrawまで自動的につなぐ経路は存在しない**。
- 自動結線されているのは、`run`コマンド（`workflow.run_manifest_pipeline`）が担う**後半区間だけ**（正規化済みmanifest・参加者情報を入力として、状態復元→検証→候補export→事後ファクトチェック→確定出力）である。DD 27章もこれを「一部実装」と明記し、「動画登録から観測manifest生成までの前半工程は、実映像の認識精度確定後に同コマンドへ接続する」と述べている。
- 前半（動画登録〜観測manifest生成）は、`scan`・`recognize`・`observe-river`・`build-meld-inventory`等の個別CLIを人が手動で順に実行し、最後に`assemble`でmanifestへ束ねるという運用に留まっている。この一括自動化は[ISSUE_TRACKER.md](./ISSUE_TRACKER.md)の`PIPELINE-001`（P1・`blocked`）として明示的に未着手。
- 現状、東1局の校正サンプルに限り「手番骨格57/57・打牌者列56/56がrawと一致」まで到達しているが、牌種認識・ツモ牌接続・局結果接続・raw出力はいずれも未達であり、**動画からrawを1件も生成できていない**（[ISSUE_TRACKER.md](./ISSUE_TRACKER.md) `EXPORT-001`は`blocked`）。

以下、設計上の順序（§1-2）、実装済みコマンド群の対応（§3）、実際に自動結線されている区間の内部順序（§4）、状態復元アルゴリズム自体の処理順序（§5）、設計と実装の乖離候補（§6）、現状のエンドツーエンド到達点（§7）の順にまとめる。既存ドキュメント・実装は変更していない。

---

## 1. BDが定める処理順序（基本設計 7章、全11ステージ）

[BD_video_haifu_generation.md 6章・7章](./old/policy_20260820/BD_video_haifu_generation.md#6-システム構成)より。

| stage | 名称 | 主な処理 | 主な成果物 |
|---:|---|---|---|
| 0 | 入力登録 | 動画プローブ、SHA-256取得 | `source.json` |
| 1 | 対局識別 | 公式予定と映像メタデータの照合 | `identity.json` |
| 2 | 場面索引 | キーフレーム走査、局境界候補 | `scenes.json` |
| 3A | 副露先行走査 | 局全体の公開面子在庫、増加・加槓変化、候補時刻を抽出 | `meld_inventory.json` |
| 3B | 副露細走査 | 候補時刻前後の牌種・向き・直前打牌・後続打牌を抽出 | `call_evidence.json` |
| 3C | 画面観測 | 手牌、河、ネームプレート、点数等の候補抽出 | `observations.jsonl` |
| 4 | 選手・座席解決 | 4クラス、出場者情報、画面表示から実名・チーム・座席を対応 | `participants.json` |
| 5 | 状態復元 | 合法なイベント列の仮説探索 | `reconstructed.json` |
| 6 | 検証 | 牌枚数、手番、副露、点数の整合性検証 | `validation.json` |
| 7 | レビュー | 未確定項目と証拠の出力・解決 | `review_queue.json` |
| 8 | 互換変換 | 固定済みイベント列からraw候補とevidenceを生成 | `exports/candidate.json`等 |
| 9 | 事後比較 | 公式結果、評価用rawとの比較 | `fact_check.json` |
| 10 | 確定出力 | 出力ゲート通過後に互換rawとevidenceを確定 | `{gameId}.json`等 |

BDのシステム構成図（同章）が示す依存関係の要点:

- stage 3A（副露先行走査）は摸打列の完全復元より**先に**局全体を走査し、公開面子在庫の増減を骨格として先に確定する（[BD 12.0](./old/policy_20260820/BD_video_haifu_generation.md#120-副露先行走査)）。stage 5の状態復元はこの副露骨格を手番列の制約として受け取る。
- stage 4（選手・座席解決）は「4クラスと実名の対応」を独立ゲートとして扱い、これが閉じている間はstage 3Cで得た手元カメラ・河・打牌候補との連結へ進まない（[BD 10章](./old/policy_20260820/BD_video_haifu_generation.md#10-選手識別)）。
- stage 9（事後比較）はstage 8（互換変換）で映像のみ成果物を内容ハッシュ付きで固定した**後**にのみ行う。rawや公式結果はstage 0〜8の生成入力へは使わない（[BD 5.4](./old/policy_20260820/BD_video_haifu_generation.md#54-外部情報の用途を分離する)）。

各ステージは中間成果物を保存し、設定・モデル変更後に途中から再実行できる設計（[BD 7章末尾](./old/policy_20260820/BD_video_haifu_generation.md#7-処理ステージ)、非機能要件18.3「再開性」）。

---

## 2. DDが定める処理順序（詳細設計 3章・30章）

### 2-1. パッケージ責務とステージの対応

[DD_video_haifu_generation.md 3章](./old/policy_20260820/DD_video_haifu_generation.md#3-パッケージ構成)のモジュール一覧を、BDのステージに沿って並べ直すと次のようになる（詳細は原文参照）。

| BD stage | 対応する主なモジュール |
|---|---|
| 0 入力登録 | `video.py`（動画プローブ、SHA-256） |
| 1 対局識別 | `schedule.py`、`teams.py`、`identity.py` |
| 2 場面索引 | `scene_scan.py` |
| 3A 副露先行走査 | `meld_overlay.py`、`meld_inventory.py` |
| 3B 副露細走査 | `meld_content.py`、`kan_evidence.py` |
| 3C 画面観測 | `hand_vision.py`→`tile_faces.py`→`tile_classifier.py`→`hand_recognition.py`、`action_tracking.py`、`dora_overlay.py`、`nameplate.py`→`nameplate_classifier.py`、`score_identity.py`、`round_observation.py`、`river_tracking.py` |
| 4 選手・座席解決 | `subject_tracking.py`、（`participant_panel.py`は3章の表には無いが実装済み） |
| 5 状態復元 | `hand_continuity.py`、`turn_tracking.py`、`turn_timeline.py`、`state_reconstruction.py`、`beam_search.py`、`reconstruction_pipeline.py`、`manifest_assembly.py` |
| 6 検証 | `validation.py` |
| 7 レビュー | `review.py` |
| 8 互換変換 | `raw_encoding.py`、`game_export.py`、`export_pipeline.py` |
| 9 事後比較 | `evaluation.py`（＋`fact_check.py`、実装は3章の表に未掲載だが実在） |
| 10 確定出力 | `game_export.py`、`export_pipeline.py` |
| （局結果・パオ横断） | `liability.py`、`round_state.py`、`attempt_boundary.py`、`result_observation.py` |

### 2-2. DD 30章「実装順序」

DDは実装に着手すべき順序を次の8段階として定義している（[DD 30章](./old/policy_20260820/DD_video_haifu_generation.md#30-実装順序)）。これは**開発の着手順**であり、動画処理の実行時順序とは別軸である点に注意（この区別は[AGENTS.md](../../AGENTS.md)も明記している）。

1. 入力、予定、対局識別、局分割
2. 手牌カット、ネームプレート4クラス、点棒表示
3. 手牌幾何、牌種上位候補
4. 通常手番差分、副露差分、手番状態機械
5. ビーム探索とレビューキュー
6. 局結果、点棒、ドラ、リーチ、カン
7. rawエンコーダーと出力ゲート
8. 通し動画の評価と閾値調整

### 2-3. DD 27章「CLI」が明記する実装状況

DD自身が現状のCLI実装状況を次のように区分している（[DD 27章](./old/policy_20260820/DD_video_haifu_generation.md#27-cli)）。

| 状態 | コマンド |
|---|---|
| 実装済み | `probe`, `schedule fetch`, `identify`, `scan`, `observe-round`, `detect-dora-increases`, `detect-meld-insets`, `extract-meld-contents`, `build-meld-inventory`, `build-kan-windows`, `recognize`, `assemble`, `reconstruct`, `validate`, `export`, `fact-check` |
| 一部実装 | `run`（正規化済み観測manifest以降の再開可能な一括実行） |

> 「現行の`run`は正規化済み観測manifest、出力specおよび元動画を入力とし、`reconstruct`、`validate`、候補`export`、任意の`fact-check`、確定昇格を一括実行する。**動画登録から観測manifest生成までの前半工程は、実映像の認識精度確定後に同コマンドへ接続する。**」（DD 27章、原文）

この記述は本レビューが実コード（§4）で確認した実態と一致している。

---

## 3. 実装済みCLIコマンドの棚卸し（BDステージ別）

`src/mleague_haihu_creator/cli.py`に定義されている約50個のサブコマンドを、対応するBDステージ順に整理する（cli.py内の定義順は実行順を意味しない点に注意。定義順はおおむね機能追加の時系列に近い）。

### stage 0-2: 入力登録・対局識別・場面索引

- `probe VIDEO` — 動画プローブ、SHA-256取得
- `schedule fetch` — 公式予定取得
- `identify` — 予定照合、`gameId`採番
- `scan VIDEO` — キーフレーム走査、場面・局境界候補

### stage 3A/3B: 副露先行走査・細走査

- `detect-meld-insets` — 右下副露小窓の検出
- `build-meld-inventory` — 局全体の面子在庫スナップショット化、細走査対象区間の生成
- `extract-meld-contents` — 副露小窓の正立化・代表画像生成
- `build-kan-windows` — 追加ドラ・副露小窓からカン候補区間を生成
- `detect-dora-increases` — 追加ドラ検出

### stage 3C: 画面観測（手牌・河・打牌・ネームプレート・点数）

- `observe-round` — 局内の手牌カット索引
- `recognize` — 複数フレームの牌候補統合、正規化観測生成（`hand_recognition.py`本体、`--hand-band-model`等のオプションを持つ）
- `detect-discard-actions` / `refine-discard-actions` — 河変化・設置動作からの打牌候補検出・精緻化
- `observe-river`（`river`サブコマンド） — 河の持続変化
- `river-sequence` — 選手別河状態変化の系列化
- `detect-draw-motions` / `refine-draw-motions` — ツモ取得動作検出
- `pickup-evidence` — 取得動作の証拠分類
- `automatic-discards` / `automatic-discard-motions` / `automatic-discard-comparison` — 打牌の自動検出・比較の各バリエーション
- `automatic-calls` — 副露状態と直前・直後打牌の自動接続（`align_meld_states_to_discard_turns`）
- `automatic-tiles` / `automatic-tile-comparison` — 牌種の自動分類・比較
- `nameplate-candidates` / `train-nameplate-model` — ネームプレート4クラス分類
- `participants`（下部4選手パネル） / `carried-participants` — 選手・チーム・座席の取得
- `plates` / `plate-classification` — ネームプレート系の下位処理
- `evaluate-pipeline-stages` — 各工程の充足率評価

### stage 4: 選手・座席解決

- `participants`系コマンドが実質的にこのステージを兼ねる（BD 10章の「独立ゲート」に相当する検証は`participant_panel.validate_participant_artifact`が担い、`run`の最初のステップとして呼ばれる。§4参照）。

### stage 5: 状態復元

- `build-turn-timeline` — 河状態・副露証跡から牌種未確定の手番骨格を生成（`turn_timeline.py`）
- `attach-turn-observations` — 手番骨格へ牌候補を追加束縛
- `compare-turn-timeline` — 生成した手番骨格を事後評価用rawと比較（評価専用、生成入力には使わない）
- `assemble` — 局ごとの認識成果物（`recognize`出力）と河証跡（`observe-river`出力）を束ね、`reconstruct`/`run`が読む正規化manifestを組み立てる
- `reconstruct` — manifestに対するビーム探索本体（`reconstruction_pipeline.reconstruct_manifest`）
- `train-hand-tile-classifier` — 牌種分類器の学習（オフライン工程、動画処理の実行順には含まれない）

### stage 6-10: 検証・互換変換・事後比較・確定出力

- `validate` — 再構築イベント列の独立検証
- `export` — 検証済み再構築成果物からraw候補・evidenceを生成
- `fact-check` — 候補と参照rawの事後比較
- `run VIDEO` — 上記`reconstruct`〜`fact-check`〜確定昇格までを一括実行する唯一の自動オーケストレーター（§4）

---

## 4. 実際に自動結線されている区間：`run`コマンド

`run`コマンド（`_cmd_run`→`workflow.run_manifest_pipeline`、[workflow.py](../../src/mleague_haihu_creator/workflow.py)）が、現状で**唯一「複数ステージを1コマンドで自動的に順番実行する」経路**である。実装されている処理順序は次のとおり（コード上の実行順そのもの）。

```text
1. participant-gate
   participant_panel.validate_participant_artifact(participants, spec, manifest)
   → gatePassed が false なら exit code 3 で即停止（座席・実名未確定のまま先へ進まない）

2. reconstruct
   reconstruction_pipeline.reconstruct_manifest(manifest, config=beam_config)
   → reconstructed.json, review_queue.json を書き出す

3. validate
   validation.validate_reconstructed(reconstructed)
   → rawEligible が false なら exit code 3 で停止（needs_review状態）

4. export
   export_pipeline.export_reconstructed_game(spec, reconstructed, validation)
   → exports/candidate.json, candidate.evidence.json を書き出す
   （--reference 未指定ならここで終了。reconstructionReviewRoundCount > 0 なら exit code 5）

5. fact-check（--reference 指定時のみ）
   fact_check.build_fact_check(reconstructed, candidate, reference)
   → outputGateOpen が false なら exit code 4 で停止（公式結果との重大不一致）

6. finalize
   fact_check.finalize_fact_checked_candidate(report, candidate, evidence)
   → final/ 配下に確定raw・evidenceを書き出す
```

各ステージは`work_dir/run_state.json`に入力ハッシュと出力SHA-256を記録し、入力が変わっていないステージは再実行せず`reused`として扱う（BD 18.3「再開性」に対応する実装）。

**重要な点**: この経路は`--manifest`・`--spec`・`--participants`を必須の外部入力として要求する（`cli.py`の`run`引数定義、[§3](#3-実装済みcliコマンドの棚卸しbdステージ別)参照）。すなわちBDのstage 0〜4（動画登録・対局識別・場面索引・副露走査・画面観測・選手座席解決）は**この経路の外側で、人が個別CLIを実行して用意しておく前提**になっている。

---

## 5. 状態復元アルゴリズム自体の内部処理順序（DD 14〜18章）

`run`の`reconstruct`ステップ（stage 5）内部で行われている処理順序を、DDの記述に沿って整理する。

1. **河更新による手番境界の生成**（[DD 17.1](./old/policy_20260820/DD_video_haifu_generation.md#171-河更新による手番境界)）
   局開始時の`currentTurn`を親（`dealerSlot`）とし、時系列順の河更新`discard[i]`を適用しながら、ロン／チー・ポン・大明槓の割込み／通常次家／ツモ和了の各分岐で次の`currentTurn`を機械的に導出する。これにより牌種が未確定でも「誰の手番がいつ始まりいつ終わるか」という骨格が先に確定する。
2. **1手牌観測ごとの候補生成**（[DD 16章](./old/policy_20260820/DD_video_haifu_generation.md#16-状態復元候補)）
   通常手番・チー・ポン・大明槓の`ProposedAction`を各選手について生成し、画像尤度とは独立に麻雀ルール上のコストを持つ`TransitionProposal`へまとめる。手牌差分から得た打牌候補と、同時間帯の河差分から分類した`discardCandidates`を突き合わせ、一致すればスコア加点、候補集合に無ければ減点する。
3. **ビーム探索による展開・スコアリング・枝刈り**（[DD 18章](./old/policy_20260820/DD_video_haifu_generation.md#18-ビーム探索)、`beam_search.py`）
   新しい観測ごとに合法な次状態へ分岐し、BD 14章が列挙するハード制約（同一牌種5枚以上、手番外の通常ツモ、副露数と手牌枚数の不一致等）に反する仮説を除外したうえで、`beamWidth`（既定64）でスコア上位の仮説だけを残す。`maximumExpandedHypothesesPerObservation`・`maximumReconstructionSecondsPerRound`の上限に達した場合は最良仮説を正解として確定せず、`search_budget_exceeded`としてレビューへ送る。
4. **局結果・パオ・チョンボの統合**（DD 21章、`liability.py`／`round_state.py`／`attempt_boundary.py`／`result_observation.py`）
   局結果画面と点棒移動の相互検算、チョンボによる再競技境界、パオ責任者候補を、上記のイベント列と組み合わせて解決する。
5. **確度付与**（BD 15章／DD 22章）
   各値を`confirmed`（複数フレームで安定）／`inferred`（候補が1つに定まる）／`needs_review`（候補複数・証拠不足・矛盾あり）のいずれかに分類する。`needs_review`は自動確定より優先される設計思想（BD 5.3「誤った自動確定を避ける」）。

---

## 6. 設計と実装の乖離候補

以下はいずれも「精査で見つかった論点」であり、修正の要否・優先順位は`ISSUE_TRACKER.md`側の既存課題（該当IDを付記）に照らして判断されるべき候補である。

### 6-1.（構造的ギャップ、既知）BDのstage 0〜4とstage 5〜10の間に自動結線がない

BDは11ステージを1つの継続的パイプラインとして描いているが、実装は「stage 0〜4を担う多数の個別CLI」と「stage 5〜10を担う`run`」の**2つの塊**に分かれており、両者をつなぐのは`assemble`コマンドで人手/スクリプトが作るmanifestである。これはDD 27章が自己申告済みの既知ギャップであり、[ISSUE_TRACKER.md](./ISSUE_TRACKER.md)の`PIPELINE-001`（P1、`blocked`、依存: `EXPORT-001`）として管理されている。新規の指摘ではないが、今回のコード確認で実装状況（`run`の必須引数、workflow.pyの実処理範囲）を直接裏付けた。

### 6-2.（要確認）manifest構築の実際の手順が複数コマンドの手動連鎖であり、依存順序が単一のドキュメントに明示されていない

`assemble`は`--recognition`（`recognize`出力、局ごとに複数指定可）と`--river-evidence`（`observe-river`出力）を入力に取る。したがって現状の運用手順は概ね次の順になると推定される。

```text
probe → schedule fetch → identify → scan
  → (build-meld-inventory → extract-meld-contents → build-kan-windows)   … 副露先行走査
  → (participants / carried-participants)                                … 選手座席解決
  → recognize（局ごと）
  → observe-river（局ごと）
  → assemble（recognize出力 + river-evidence出力 → manifest）
  → run VIDEO --manifest ... --participants ... --spec ...
```

ただしこの順序はcli.pyの引数依存関係から**逆算した推定**であり、これを明記した単一の運用手順書はDD/BD双方に存在しない（DD 27章は最終形のインターフェース例を示すのみで、現状の前半手順の実行順は記述していない）。`build-turn-timeline`／`compare-turn-timeline`／`attach-turn-observations`は`turn_timeline.py`系の評価用トラックであり、`assemble`が読む正規化manifestの生成経路とは別系統に見える（[ISSUE_TRACKER.md](./ISSUE_TRACKER.md)の`TIMELINE-001`はrawとの事後比較専用と明記）。この2系統（`assemble`→`reconstruct`のビーム探索本線と、`build-turn-timeline`→`compare-turn-timeline`の評価専用トラック）が最終的にどちらへ一本化されるのか、あるいは両方を維持するのかは、BD/DDのいずれにも明記が見当たらない。**要確認候補。**

### 6-3.（優先度低・情報）BD 3A（副露先行走査）と3C（画面観測）の実行順は、コード定義順とは対応しない

BDは副露在庫の先行走査（3A/3B）を摸打列復元（3C以降）より先に行う設計だが、`cli.py`内のサブコマンド定義順序は開発の追加順に近く、`action_scan`や`participants`系コマンドが`meld_inventory`系より先に定義されている（§3参照）。これはCLI引数パーサの定義順の話であり実行順の制約ではないため、実害のある乖離ではないと判断したが、cli.py本体を読むだけでは処理順の意図が伝わりにくい点は留意事項として記録する。

### 6-4.（現状把握）東1局校正サンプルでの到達点と、raw未生成の関係

[ISSUE_TRACKER.md 3章「現在の基準値」](./ISSUE_TRACKER.md)によれば、東1局は「手番57/57、打牌56/56、副露4/4」の骨格一致に到達しているが、`確定rawを生成できた局・試合`は「0局・0試合」のままである。これはstage 5（状態復元）の**手番骨格**部分が校正サンプルで一致した一方、牌種認識（stage 3C配下の`recognize`／`automatic-tiles`系）、ツモ牌接続、局結果接続（stage 5後段）、rawエンコード（stage 8）が未完了のため、`run`のvalidateステップに到達する前提となるmanifest自体がまだ牌種を含む完全な形で作れていないことと整合する。§6-1・6-2で述べた「前半→`run`の未接続」とは別に、**前半の中身自体（牌種認識等）もまだ完了していない**という二重のギャップがある点を区別して記録する。

---

## 7. 現状のエンドツーエンド到達点（2026-08-19時点の理解）

- **動画から牌譜(raw)まで自動生成できた実績: 0局・0試合**（[ISSUE_TRACKER.md 3章](./ISSUE_TRACKER.md)）。
- 東1局（校正サンプル）に限り、手番骨格（打牌56件・副露4件・時系列actor/startKind/endKind）がraw事後比較で57/57・56/56一致（同上）。ただしこれは開発改善に使った同一サンプルへの回帰結果であり、未知局への汎化・本番精度を意味しない（[CURRENT_IMPLEMENTATION_STATUS.md §3.5](./CURRENT_IMPLEMENTATION_STATUS.md)）。
- 牌種認識（配牌・ツモ・打牌・副露構成牌・ドラ表示・和了牌）はいずれも未完成（同§4.4、および`TILE-001`〜`TILE-006`が`ISSUE_TRACKER.md`で`in_progress`/`review`）。
- 局結果・点棒とraw出力（stage 8-10相当）は部品はあるが接続未完了（`RECON-001`・`EXPORT-001`が`in_progress`/`blocked`）。
- `run`コマンド自体（stage 5-10の後半自動オーケストレーション）はコードとしては存在し、参加者ゲート・ビーム探索・検証・export・fact-check・確定出力までの制御フロー、状態キャッシュによる再開性は実装済みである。未実装なのはその**手前**（stage 0-4を経て正規化manifestを作る前半の自動化）である。

---

## 8. 本レビューの限界

- 本書はBD・DD・ISSUE_TRACKER・CURRENT_IMPLEMENTATION_STATUSの各文書、および`cli.py`・`workflow.py`・`reconstruction_pipeline.py`・`manifest_assembly.py`の該当箇所を読解した静的な設計レビューである。実際に`scan`→...→`assemble`→`run`をこの順で通しで実行して動作を確認したものではない（AGENTS.mdの長時間実行ルールに基づき、本実行はユーザー判断に委ねる）。
- §6-2の運用手順推定は、CLI引数の依存関係からの逆算であり、実際の運用者（Codex/ユーザー）が過去に踏んだ手順そのものを文書から直接確認できたわけではない。
- 本書はコード修正・文書修正を一切行っていない。§6で挙げた乖離候補への対応要否は、既存の`ISSUE_TRACKER.md`（特に`PIPELINE-001`）に照らし、着手前にユーザー承認を得たうえで判断すること。

## 9. 参照文書

- [BD_video_haifu_generation.md](./old/policy_20260820/BD_video_haifu_generation.md)
- [DD_video_haifu_generation.md](./old/policy_20260820/DD_video_haifu_generation.md)
- [ISSUE_TRACKER.md](./ISSUE_TRACKER.md)
- [CURRENT_IMPLEMENTATION_STATUS.md](./CURRENT_IMPLEMENTATION_STATUS.md)
- [../raw_log_spec.md](../raw_log_spec.md)
- `src/mleague_haihu_creator/cli.py`
- `src/mleague_haihu_creator/workflow.py`
- `src/mleague_haihu_creator/reconstruction_pipeline.py`
- `src/mleague_haihu_creator/manifest_assembly.py`

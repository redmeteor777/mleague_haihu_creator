# 動作数の過不足を数式・ゲートで検証できる

最終更新: 2026-08-09（人物別actor回転不一致を中断せず構造化して保持）
対応課題: `EVENT-001`（依存: `DRAW-001`, `DISC-001`, `CALL-001`）, `COUNT-001`（依存: `ARCH-002`, `DRAW-001`, `DISC-001`, `CALL-001`）, `GATE-001`（依存: `ARCH-008`, `COUNT-001`）, `GATE-002`（依存: `EVENT-001`）, `EVAL-003`（依存: `EVENT-001`）

## 完了条件

- `EVENT-001`: rawは事後評価に限り、全手番と時間順で1対1対応する。重複・欠落が0。
- `COUNT-001`: 東1局ツモ和了で`discardCount = turnStartCount - 1`を満たし、全局で河残置枚数上限を超えず、荒牌流局サンプルで両方の式を映像のみで満たす。
- `GATE-001`: 不可能なイベント列を前段エラーとして停止する。
- `GATE-002`: 件数一致を1対1対応成功と誤認しない。
- `EVAL-003`: event precision/recallだけでなく、1対多・多対1対応を報告する。

具体的な回数式は[../../IMPLEMENTATION_CHECKLIST.md](../../IMPLEMENTATION_CHECKLIST.md)「直近の受入条件: 動作数と鳴き」を参照する。

## 実装（`src/mleague_haihu_creator/physical_timeline.py`）

- `PhysicalCountSummary` — `turn_start_count`（`normal_draw + chi + pon + daiminkan`）と`expected_discard_count`（`turn_start_count - terminal_without_discard_count`）をプロパティとして持つ。`IMPLEMENTATION_CHECKLIST.md`の回数式と一致（[physical_timeline.py:52-97](../../../../src/mleague_haihu_creator/physical_timeline.py#L52-L97)）。
- `_terminal_without_discard` — `tsumo`/`chankan`は1、`ron`/`exhaustive_draw`は0を返す（局終了種別ごとの非打牌手番数）。
- `summarize_physical_counts` — イベント列から上記summaryを集計する。
- `_validate_evidence` / `validate_physical_timeline` — 各イベントに`before`/`action`/`after`の証拠フレームが揃っているかを検査し、欠落を`severity="review"`、不正値を`severity="error"`として`PhysicalTimelineIssue`へ積む（[physical_timeline.py:176-237](../../../../src/mleague_haihu_creator/physical_timeline.py#L176-L237)）。`error`/`review`の重大度分離が、`GATE-001`（前段エラー停止）と`needs_review`の切り分けに対応すると見られる。
- `RiverRemainingCountSummary` — `discardActionCount - removedFromRiverDiscardCount`から`riverRemainingTileCount`を算出し、`70 - completedKanCount`を上限として保持する（[physical_timeline.py:101](../../../../src/mleague_haihu_creator/physical_timeline.py#L101)）。
- `validate_river_remaining_tile_count` — `postDiscardOutcome.kind`が`removed_by_call`または`removed_by_ron`の打牌を河からの回収として数え、全局の上限超過と荒牌流局の等号不成立を`severity="error"`で拒否する（[physical_timeline.py:280](../../../../src/mleague_haihu_creator/physical_timeline.py#L280)）。`validate_physical_timeline`が打牌イベント、成立カン数、終局種別を渡し、返却されたissueを既存の`reconstructionEligible`判定へ統合する。

## run状態への伝播（`src/mleague_haihu_creator/workflow.py`）

- `reconstructed.summary.reviewRoundCount`を`run_state.json`の`reconstructionReviewRoundCount`へ保存する。
- レビュー0件では従来どおり、candidate生成時は`candidate_ready`・exit 0、finalize完了時は`complete`・exit 0とする。
- レビュー1件以上では処理を停止せず、eligible局のexport・fact-check・finalizeを継続する。candidate生成時は`candidate_ready_with_reconstruction_reviews`・exit 5、finalize完了時は`complete_with_reconstruction_reviews`・exit 5とする。
- exit 3はparticipant/validation停止、exit 4は公式結果とのfact-check不一致として従来どおり維持する。exit 5は処理エラーではなく「成果物生成は完了したが牌譜復元レビューが残る」を表し、exit 0の無条件成功と区別する。

## 人物別actor回転整合（`src/mleague_haihu_creator/turn_timeline.py`）

- 通常手番・終局手番の観測actorが期待actorと異なっても例外で中断せず、観測actorを手番の`actor`として採用する。次手番の期待actorは既存ロジックにより訂正後actorから再計算する。
- 各手番の既存`turn_sequence_constraint.matched`へ、その時点で再計算された期待actorとの一致を保持する。冗長な不一致フィールドは追加しない。
- 最初の不一致手番自身から終局まで、各`turns`要素のトップレベルへ`verifiedAgainstOriginalRotation: false`をstickyに保持する。不一致がない局では全手番`true`となる。
- `summary.perPlayerActorMismatchCount`はseat 0–3順のint配列で、通常手番と終局手番の不一致を観測側seatへ計上する。`summary.unverifiedRotationTurnCount`は`verifiedAgainstOriginalRotation == false`の手番総数を保持する。
- 今回は`build_turn_timeline`の診断出力までであり、manifest・`reconstruct_manifest`・`workflow.py`へは未配線。

事前の全コード検索で河残置枚数上限の検証コードは存在しないことを確認した。そのため、上記の標準関数を今回新規実装した。

## 現状

東1局は牌種未確定手番57、打牌56、終局非打牌1として`56 = 57 - 1`を満たした。河残置枚数の標準関数は、東1局相当の合成入力（打牌56、河からの回収4、カン0）で`riverRemainingTileCount=52`を算出した。上限超過、荒牌流局の等号不成立、鳴き1件・カン1件を含む荒牌流局等号成立も単体テストした。合成manifestの上限超過局は既存の`reconstruct_manifest`で`eligible_rounds`から除外され、レビューへ送られる。レビュー件数はrun状態へ伝播し、レビューありでもeligible局のexport・finalizeを継続した上でexit 5として区別される。実映像精度は未評価。

## 小項目

- [x] 動作数の不変条件（`turnStartCount`, `expectedDiscardCount`）を算出する（`PhysicalCountSummary`）
- [x] 証拠フレーム（before/action/after）の欠落・不正を重大度付きで検出する（`validate_physical_timeline`）
- [x] 河残置枚数上限（`riverRemainingTileCount <= 70 - completedKanCount`、荒牌流局では等号）の標準関数と単体テストを実装する
- [ ] 前段の構造ゲート・件数一致ゲートを全局で実行し、`GATE-001`として機能させる
  - [x] 既存の物理timeline検証と河残置枚数検証を`reconstruct_manifest`前段へ結線する（今回の範囲）
  - [x] 牌譜復元レビュー件数をrun状態とexit codeへ伝播し、eligible局の処理を止めず完全成功と区別する
  - [ ] 人物別の巡目上限・副露数・終局手番を含む`GATE-001`全体を完成させる
- [ ] 人物別の巡目上限・副露数・終局手番との整合ゲートを実装する
  - [x] `build_turn_timeline`単体で通常・終局actor不一致を中断せず記録し、原回転未検証区間と観測seat別件数を集計する
  - [ ] 上記診断出力をmanifest・`reconstruct_manifest`・workflowのrun判定へ配線する
  - [ ] 人物別巡目上限と副露数を含むゲート全体を実装する
- [ ] 過分割・誤統合・欠落を1対多・多対1対応を含む指標で測定する

Codex実装確認後、各小項目を実際の関数・ファイルへ紐づけてTICKET.md化する。

## 今回の検証証拠（標準関数＋単体テストのみ）

- 正常系: 東1局相当の合成入力で`56 - 4 = 52`、上限70以下
- 上限超過: 河残置71件を`river_remaining_tile_count_exceeds_limit`、`severity="error"`で拒否
- 荒牌流局不一致: 河残置69件・カン0件を`exhaustive_draw_river_count_mismatch`で拒否
- 荒牌流局成立: 打牌70件・河回収1件・カン1件で`69 = 70 - 1`
- 対象テスト: [test_physical_timeline.py:155](../../../../tests/test_physical_timeline.py#L155)、[177](../../../../tests/test_physical_timeline.py#L177)、[201](../../../../tests/test_physical_timeline.py#L201)、[218](../../../../tests/test_physical_timeline.py#L218)
- 全自動テスト: 439/439
- 証拠artifact: `tmp/river_count_gate/evidence.json`、SHA-256 `5BD183CA71C96B13FB22DEF2EF42686F6DF3ACB80128C4F1095CC769C3CF7F5B`
- claim manifest: `tmp/river_count_gate/claim.json`、verifier `passed: true`
- スコープ外: `workflow.py`/CLIへの結線、実run停止、`GATE-001`全体、実映像精度

## 今回の検証証拠（第2弾: 本番結線）

- 結線: `validate_physical_timeline`が打牌イベントだけを抽出し、`establishedKanCount`と終局種別を`validate_river_remaining_tile_count`へ渡す
- 統合テスト: 河残置71枚の合成局が`reconstruct_manifest`のbeam search対象から除外され、`physical_timeline_gate_failed`レビューへ送られ、`river_remaining_tile_count_exceeds_limit`が保持される
- `reconstruct_manifest`および`workflow.py`の実装変更: なし
- 全自動テスト: 441/441
- 証拠artifact: `tmp/river_count_wiring/evidence.json`、SHA-256 `A2DB920CEA7CB2D2BDAFD5FC54C3FCFBE920F0E8067FBB86A2AA827B4919F220`
- claim manifest: `tmp/river_count_wiring/claim.json`、verifier `passed: true`
- スコープ外: 人物別の巡目上限・副露数・終局手番との整合、実映像精度

## 今回の検証証拠（第3弾: run状態への伝播）

- レビュー0件: finalまで処理し、`status=complete`・exit 0を維持
- レビュー1件: eligible局をcandidateへexportし、fact-check後にfinalizeまで処理した上で、`status=complete_with_reconstruction_reviews`・exit 5
- `run_state.json`: `reconstructionReviewRoundCount`を保存
- fact-check不一致のexit 4、participant/validation停止のexit 3は変更なし
- 全自動テスト: 442/442
- 証拠artifact: `tmp/workflow_review_status/evidence.json`、SHA-256 `7B1E469C76E42313CD9440D70D30B59097740CBE4D493EC0CAF2E3C6FF408108`
- claim manifest: `tmp/workflow_review_status/claim.json`、verifier `passed: true`
- スコープ外: ゲート理由の変更、人物別整合ゲート、fact-checkロジック変更、実映像精度

## 今回の検証証拠（第4弾: 人物別actor回転整合）

- 不一致なし: 全手番`verifiedAgainstOriginalRotation=true`、seat別不一致`[0,0,0,0]`、未検証手番0
- 通常手番不一致: 観測actorを採用し、当該手番の`matched=false`、後続は訂正actorからリシンクして`matched=true`へ復帰するが、原回転検証フラグは終局までfalse
- 終局手番不一致: 例外なく終局手番を保持し、終局手番自身を原回転未検証として観測側seatへ計上
- 集計形式: `perPlayerActorMismatchCount`はseat 0–3順のint配列、`unverifiedRotationTurnCount`は通常＋終局手番の総数
- 全自動テスト: 444/444
- 証拠artifact: `tmp/turn_rotation_gate/evidence.json`、SHA-256 `8F4405E476AE0D2112D408C99A5FF9A3F2C7A1F62BB67D1D9EDD406682C404FE`
- claim manifest: `tmp/turn_rotation_gate/claim.json`、verifier `passed: true`
- スコープ外: manifest/workflow配線、終局形状一般化、複数ロン・パオ、他の人物識別経路、実映像精度

## Codexへの指示（2026-08-09発行）

対象: 河残置枚数上限（`riverRemainingTileCount <= 70 - completedKanCount`、荒牌流局では等号）の検証関数を実装する。

### 事前調査（実施済み）

`riverRemainingTileCount`・`70 - completedKan`に該当する実装は`src/mleague_haihu_creator/`配下に一件もない（grep 0件、投げやり確認ではなく実行済み）。式の定義は[../../IMPLEMENTATION_CHECKLIST.md](../../IMPLEMENTATION_CHECKLIST.md)「直近の受入条件: 動作数と鳴き」を参照。`removed_by_call`という概念は`call_bracketing.py`と`river_slot_occupancy.py`に既に存在する。

### 実装してほしいこと

1. `physical_timeline.py`（`PhysicalCountSummary`/`summarize_physical_counts`と同じ場所が自然）に、次を検証する関数を追加する。
   - `riverRemainingTileCount = discardActionCount - removedFromRiverDiscardCount`（`removedFromRiverDiscardCount`は鳴かれて河から消えた枚数。`call_bracketing.py`の`removed_by_call`相当の概念から導出する）
   - 全局・進行中: `riverRemainingTileCount <= 70 - completedKanCount`
   - 荒牌流局: `riverRemainingTileCount == 70 - completedKanCount`
   - 超過は`IMPLEMENTATION_CHECKLIST.md`の記載通り「重複または誤検出の重大エラー」として扱う（`PhysicalTimelineIssue`の`severity="error"`相当）。
2. 単体テストを追加する（正常系、上限超過検知、荒牌流局での等号不成立検知）。
3. 合成データまたは既存の東1局成果物で、実際に計算した`riverRemainingTileCount`と期待値が一致することを確認する。

### スコープ外（今回はやらない）

- この関数を本番の実行パイプライン（`workflow.py`等）へ結線して、実際にrunを止めるゲートにすることは含めない。まず関数とテストを作るところまで。結線は完了条件が固まった後の別タスクとする。
- `GATE-001`（前段エラー停止の全体設計）はこのタスクの範囲外。

### 完了時に更新するもの

- 本ファイルの「実装」「小項目」を実施結果で更新する（関数名・ファイル行・テスト名を明記）。
- 「未確認」としていた記述を、今回実装した内容に置き換える。

## Codexへの指示（2026-08-09発行・第2弾: 本番結線）

対象: 前回スコープ外にした`validate_river_remaining_tile_count`の本番結線。

### 選定理由（新設したCLAUDE.md「次に着手する課題の選定」の4点確認）

1. 優先順位: `IMPLEMENTATION_CHECKLIST.md`のゲート順1番目「物理動作数の整合」の未完部分であり、他のどの段階よりも手前にある。
2. 粒度: 新しい仕組みは不要。`validate_physical_timeline`は既に`reconstruction_pipeline.reconstruct_manifest`（[reconstruction_pipeline.py:411-421](../../../../src/mleague_haihu_creator/reconstruction_pipeline.py#L411-L421)）へ結線済みで、`reconstructionEligible`で`eligible_rounds`/`gated_rounds`に振り分けている。この既存パターンを再利用するだけで済む。
3. Done条件: 下記の通り一意に定義する。
4. 方針: 下記の通り一意に定義する（新しい設計判断を必要としない）。

### 調査済みの事実

- `validate_physical_timeline`（[physical_timeline.py:362-547](../../../../src/mleague_haihu_creator/physical_timeline.py#L362-L547)）は`timeline["events"]`（`kind`に`discard`を含む）と`timeline["terminal"]["kind"]`を読み、`summarize_physical_counts`で`PhysicalCountSummary`を作る。この`summary.established_kan_count`が、そのまま`validate_river_remaining_tile_count`の`completed_kan_count`に使える。
- 最終的な`status`は`errors`があれば`rejected`、`errors`はないが`reviews`があれば`needs_review`、どちらもなければ`passed`。`reconstructionEligible`は`status == "passed"`のときだけ`True`（`needs_review`でも`False`である点に注意）。
- `reconstruct_manifest`は`gate["reconstructionEligible"]`だけを見て振り分けており、`validate_physical_timeline`が返すissuesの中身までは関知しない。

### 実装してほしいこと

1. `validate_physical_timeline`の内部で、収集済みの`events`から`kind == "discard"`のイベントを抽出し、`summary.established_kan_count`と`terminal_kind`を使って河残置枚数チェック相当のissueを追加する。実装方法は問わないが、次のいずれかにする。
   - `validate_river_remaining_tile_count`をそのまま呼び出し、返ってきた`issues`（dict形式）を、この関数が最終的に返す`issues`へ統合する。
   - 同等のロジックを`PhysicalTimelineIssue`として直接組み込む。
   いずれの場合も、`river_remaining_tile_count_exceeds_limit`・`exhaustive_draw_river_count_mismatch`という既存のcode名とseverity="error"は変更しない。
2. `reconstruct_manifest`側のコードは変更しない（`validate_physical_timeline`の出力にissueが増えるだけで、既存の`reconstructionEligible`判定ロジックが自動的に効くはずである）。

### Done条件

- 合成manifestで、河残置枚数が上限を超える局を`reconstruct_manifest`に通したとき、その局が`gated_rounds`へ入り`eligible_rounds`（beam search対象）から除外されることをテストで証明する。
- 既存の`validate_physical_timeline`関連テストが全件通ることを確認する（新しいissueの追加で既存の`status`/`reconstructionEligible`判定が壊れていないこと）。
- 全自動テストを実行し、失敗0件を確認する。

### スコープ外

- 「人物別の巡目上限・副露数・終局手番との整合ゲート」は別の未実装チェックであり、今回は作らない。
- `workflow.py`側のコード変更は不要（`reconstruct_manifest`経由で既に呼ばれているため）。

### 完了時に更新するもの

- 本ファイルの「実装」「小項目」を実施結果で更新する。
- 小項目「前段の構造ゲート・件数一致ゲートを全局で実行し、GATE-001として機能させる」を、今回の結線範囲に応じて更新する（全体設計の完了ではなく、この2チェックの結線完了であることを明記する）。

## Codexへの指示（2026-08-09発行・第3弾: 観察の仕組み自体を作る）

### 背景（調査の結果、判明した根本問題）

第2弾で`validate_river_remaining_tile_count`を`reconstruct_manifest`へ結線したが、その後の調査で、`reconstruct_manifest`が返す`reviews`（gated_roundsの内容）は、`workflow.py`が`review_queue.json`へ書き出すだけで、**その後どこでも中身を読んでいない**ことが判明した（[workflow.py:145-162](../../../../src/mleague_haihu_creator/workflow.py#L145-L162)）。run全体は`state["status"] = "complete"`・`RunOutcome(0, ...)`のまま終わる。

つまり、今日結線した河残置枚数チェックも、既存の`validate_physical_timeline`（証拠欠落チェック）も、局を`gated_rounds`へ回すところまでは機能しているが、その事実がrunの結果に一切反映されない。人がわざわざ`review_queue.json`を開かない限り、何かがレビュー行きになったことに気づけない。

同じファイル内の別ステージ（fact-check）には、これに相当する仕組みが既にある。`report["summary"]["outputGateOpen"]`が`false`なら明示的にrunを停止し`state["status"] = "official_result_mismatch"`にする（[workflow.py:244-247](../../../../src/mleague_haihu_creator/workflow.py#L244-L247)）。

**ただし、fact-checkの`outputGateOpen=False`とreconstructionの`gated_rounds`は性質が違う。** 前者は「公式結果と食い違っている」という実際の異常。後者は「自動検出データが物理的整合性を満たさないためその局の自動復元を試みなかった」という、正常に機能した結果であり、失敗ではない。したがって同じ停止コード・同じ「異常」という扱いで揃えてはならない。

### 実装してほしいこと

1. `reconstruct_manifest`が返す`reviews`（またはその要約、`reconstructed["summary"]["reviewRoundCount"]`）を、`workflow.py`の該当ステージ後に確認する処理を追加する。
2. `reviewRoundCount == 0`の場合は現状通り処理を続行し、最終的に`state["status"] = "complete"`となる（挙動を変えない）。
3. `reviewRoundCount > 0`の場合:
   - runは停止せず、eligible_roundsの局については従来通りexport・finalizeまで処理を続行する（fact-checkのような即時停止はしない）。
   - ただし、最終的な`state["status"]`は、レビュー対象が0件の完全な`"complete"`と**区別可能な別の値**にする（例: `"complete_with_reconstruction_reviews"`。名称は既存の`"needs_review"`・`"official_result_mismatch"`・`"participant_identity_unresolved"`と衝突しない新しい文字列にする）。
   - `RunOutcome`の`exit_code`も、`0`（完全成功）・`3`（participant-gate/validate系の停止）・`4`（fact-check不一致）のいずれとも異なる値にする。「エラーではないが、無条件の成功とも違う」ことをexit_codeレベルでも区別できるようにする。
   - レビュー件数（`reviewRoundCount`）を、`review_queue.json`だけでなく、runの最終成果物（`state`ファイル等、既存の書き込み先を流用してよい）からも直接読み取れるようにする。

### Done条件

- 合成manifestで、1局もgateされない場合、run結果が従来通り`state["status"] == "complete"`・`RunOutcome(0, ...)`になることをテストする（回帰なし）。
- 合成manifestで、1局以上がgateされる場合、run結果が`"complete"`とは異なる状態になり、かつfact-check系の停止コード（3, 4）とも異なることをテストする。
- 上記のgateされたケースで、eligible_roundsの局についてはexport・finalizeまで正常に処理が進むことをテストする（全体停止しない）。
- 新規テストを追加する。全自動テストを実行し失敗0件を確認する。

### スコープ外

- gated_roundsに入る理由（どのチェックがどう失敗したか）の中身は今回変更しない。既存の`validate_physical_timeline`・`validate_river_remaining_tile_count`の出力をそのまま使う。
- 「人物別の巡目上限・副露数・終局手番との整合ゲート」（前回設計素案があるもの）は、この観察の仕組みができた後の別チケットとする。今回は着手しない。
- fact-check側の`outputGateOpen`ロジック自体は変更しない。

### ユースケース（Before/After）

- Before: 河残置枚数が上限を超える局があっても、run全体は`"complete"`・exit 0で終わる。レビューが必要な局があったことは、誰かが`review_queue.json`を手動で開かない限り分からない。
- After: 同じ状況で、runは引き続き完了する（止まらない）が、`state["status"]`とexit codeが「無条件の完全成功」とは異なる値になり、レビューが必要な局があったことがrunの結果そのものから分かるようになる。

### 完了時に更新するもの

- 本ファイルの「実装」「小項目」を実施結果で更新する。
- 新しいstatus文字列・exit codeの一覧を、本ファイルまたは`workflow.py`のdocstring等、後から参照できる場所に記録する。

## Codexへの指示（2026-08-09発行・第4弾: 人物別の巡目整合、設計3往復＋曖昧さ検証済み）

対象: `src/mleague_haihu_creator/turn_timeline.py`の`build_turn_timeline`にある2箇所のactor不一致`ValueError`を、処理を中断しない構造化issueへ変える。設計はレビューを2往復、指示文自体の曖昧さ検証を1回通した最終版。

### 背景（調査済みの事実）

- 通常手番（[turn_timeline.py:198-207](../../../../src/mleague_haihu_creator/turn_timeline.py#L198-L207)）: `actor = expected_actor`（ルール由来の期待値）を先に決め、`observed_actor`（河観測の実測値）と食い違うと`ValueError`で全体を中断する。
- 終局手番（[turn_timeline.py:284-289](../../../../src/mleague_haihu_creator/turn_timeline.py#L284-L289)）: こちらは`terminal_actor`（観測値）をそのまま`actor`として採用しており、`expected_actor`との不一致時のみ`ValueError`で中断する。
- 両サイトとも、`actor_signals`／`signals`に`reviewed_river_state_owner`（または`reviewed_terminal_result_owner`）と`turn_sequence_constraint`（`matched`フラグ付き）を記録する仕組みが既にある（[turn_timeline.py:226-239](../../../../src/mleague_haihu_creator/turn_timeline.py#L226-L239), [306-319](../../../../src/mleague_haihu_creator/turn_timeline.py#L306-L319)）。`matched: false`は現状、`ValueError`で先に落ちるため到達不能なコードパスになっている。
- `summary`辞書は既に選手別集計をリスト形式（seat 0-3の順、インデックス=seat）で持っている: `perPlayerTurnCount`、`perPlayerDiscardCount`（[turn_timeline.py:399-427](../../../../src/mleague_haihu_creator/turn_timeline.py#L399-L427)）。新しい集計もこの形式に合わせる。
- `build_turn_timeline`の出力（`turnTimeline`）は現状、`RoundReconstructionInput`/manifestのどちらからも読まれていない（確認済みの事実、grep済み）。
- `tests/test_turn_timeline.py`には現状この不一致シナリオを検証するテストが存在しない（新規テストが必要、既存テストの更新ではない）。

### 実装してほしいこと

1. 通常手番側（198-207行付近）: `ValueError`をやめ、`actor`には観測値（`observed_actor`）を採用する（終局手番側の既存の慣習と一致させる）。**281行目の`expected_actor = (called["actor"] if called else (actor + 1) % 4)`という次手番の期待値再計算ロジックは変更しない。** つまり訂正後の`actor`から自然に次の期待値が再計算される（リシンクする）。これにより、1件の不一致を訂正した後、後続の手番は多くの場合`matched: true`に戻る。この「補正後の基準に対する整合性でしかない」という事実は、下記2番目の`verifiedAgainstOriginalRotation`で別途表現する。
2. 終局手番側（284-289行付近）も同様に`ValueError`をやめて処理を続ける。`actor`は現状どおり観測値（`terminal_actor`）のまま。
3. **カスケード隠蔽対策**: ループ開始前に`rotation_verified = True`という状態を持つ。通常手番・終局手番のどちらかで一度でも不一致（`observed_actor != expected_actor`または`terminal_actor != expected_actor`）が発生したら、その時点で`rotation_verified = False`にし、以後（その不一致が起きた手番自身を含む）は`False`のまま戻さない。各`turns`要素（終局手番を含む。終局手番も`turns.append`される既存コードのままでよい）のトップレベル（`actorResolution`の外、`turnIndex`等と同じ階層）に`"verifiedAgainstOriginalRotation": rotation_verified`（その手番を構築する時点の値）を追加する。不一致がない局では全手番`true`のままになる。
4. `actorResolution`への新規フィールド追加は行わない。`turn_sequence_constraint.matched: false`が既に不一致を表しているため、これで十分とする（重複するフィールドを増やさない）。
5. `summary`辞書へ次の2つを追加する。
   - `"perPlayerActorMismatchCount"`: seat 0-3の順のint配列（`perPlayerTurnCount`と同じ形式）。各要素は、その席が**観測値（observed_actor / terminal_actor）として**関わった不一致の件数（＝「本来は別の人の手番だと機械が予想していたが、実際にはこの人が行動していた」件数。予想側=expected_actorではなく観測側=observed_actorに計上する）。通常手番・終局手番の不一致を両方含める。
   - `"unverifiedRotationTurnCount"`: `verifiedAgainstOriginalRotation == False`である`turns`要素の総数（int）。

### Done条件

- 通常手番で1件の不一致がある合成データで、`build_turn_timeline`が例外を送出せず最後まで実行され、該当手番の`actor`が観測値になり、`turn_sequence_constraint.matched`が`false`になることをテストする。
- 同じケースで、不一致が発生した手番以降のすべての`turns`要素（不一致の手番自身を含み、終局手番も含む）に`verifiedAgainstOriginalRotation: false`が付与され、それより前の手番は`true`のままであることをテストする。
- 終局手番のみで不一致があるケース（通常手番はすべて一致）でも例外なく完了し、終局手番自身の`verifiedAgainstOriginalRotation`が`false`になることをテストする。
- `perPlayerActorMismatchCount`（観測側の席に計上）と`unverifiedRotationTurnCount`が`summary`に含まれ、正しい値になることをテストする。
- 不一致が0件の合成データ（既存のケース）で、`perPlayerActorMismatchCount`が全席0、`unverifiedRotationTurnCount`が0、全`turns`要素の`verifiedAgainstOriginalRotation`が`true`であることを確認し、既存のテストが全件通ることを確認する。
- 新規テストを`tests/test_turn_timeline.py`へ追加する（既存テストの更新ではない）。
- 全自動テストを実行し、失敗0件を確認する。

### スコープ外（今回はやらない）

- `reconstruct_manifest`・`workflow.py`への配線。`build_turn_timeline`の出力を読ませてrunの結果へ反映させる作業は、manifestスキーマ拡張を伴う別チケットとする。
- ロン・荒牌流局形状の終局処理の一般化（`terminal_groups`が1件固定、`terminal.kind`が`"tsumo"`固定である問題）。別課題。
- 複数ロン・パオの処理。別課題。
- `resolve_subject`・CALL-004など、他の人物識別経路との統合。対象外。

### ユースケース（Before/After）

- Before: 選手の巡目が1件でも食い違うと、`build_turn_timeline`全体が`ValueError`で落ち、その局の手番タイムラインが一切得られない。
- After: 食い違いがあっても処理は完了し、どの手番で・どの選手について食い違ったかが記録として残る。さらに、その食い違い以降の手番が「独立検証済みではない」区間として明示されるため、1件の記録件数だけを見て「軽微な問題」と誤解することを防ぐ。
- 限界: この記録は今回まだrunの成否には影響しない（別チケットで配線するまでは、診断情報として`build_turn_timeline`の出力に残るだけ）。

### 完了時に更新するもの

- 本ファイルの「実装」「小項目」を実施結果で更新する。
- 小項目「人物別の巡目上限・副露数・終局手番との整合ゲートを実装する」を、今回の範囲（`build_turn_timeline`単体の出力を正しくするところまで、run結果への配線は別チケット）に応じて更新する。

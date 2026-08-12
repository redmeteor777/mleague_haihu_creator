# チー・ポン・カンの発生を検出できる

最終更新: 2026-08-02（自動副露状態4件と前後打牌の時刻接続を実行済み）
対応課題: `CALL-001`（依存: `SCAN-001`）, `CALL-002`（依存: `ARCH-006`）, `CALL-004`（依存: `CALL-003`, `ID-001`, `DISC-003`）

## 完了条件

- `CALL-001`: 取りこぼし・重複0。各イベントに種別と前後画像がある。
- `CALL-002`: 実映像content stateから最大4系譜へ自動分類し、分類済みinventory observationを生成する。加槓だけ置換として扱う。
- `CALL-004`: caller、target、相対位置が手番・河・小窓と整合し、一意またはレビューになる。

## 実装

- `CALL-002`: `src/mleague_haihu_creator/meld_inventory.py`に`build_meld_inventory`が実装済み（`MeldSighting`/`InventoryObservation`/`StableInventorySnapshot`を経由し、単騎牌・刻子・槓子の判定、`_actor_overlap`によるactor間の重複検査を行う）。ISSUE_TRACKERが指す「`meld_overlay`出力から`build_meld_inventory`入力への変換器がなく`observationRef`欠落で失敗する」という接続断絶は、`build_meld_inventory`自体の未実装ではなく、その**手前の変換処理**の欠落と考えられる。
- `CALL-004`: `src/mleague_haihu_creator/automatic_call_alignment.py`の`align_meld_states_to_discard_turns`は、面子内容状態の初出時刻から遡って所有者を推定し（ネームプレートprototypeとの距離）、その所有者の直前打牌をcaller側、その1つ前をtarget側として対応付ける。入力に`manualLabelsUsed is False`を要求する。呼び出し元は独立CLIの`align-automatic-calls`と単体テストだけで、`workflow.py`および本番runパイプラインには接続されていない。`tests/test_automatic_call_alignment.py`はdescriptor処理をモックし、8打牌・2副露状態を与える単一の合成ケースであり、実映像、東1局fixture、複数局、複数動画、未見動画を検証していない。

## 現状（ISSUE_TRACKER記載）

- `CALL-001`: 東1局のポン3件・チー1件は30fps細走査で対象打牌→副露公開→caller打牌を4/4件直接確認した。チー初回候補は既存面子再表示を誤認しており、事後差分を契機に再査読して訂正したためproduction精度には不算入。
- `CALL-002`: 内容状態1→2→3と別の1状態を目視確認した。`meld_overlay`出力から`build_meld_inventory`入力への変換器がなく、CLI直結は`observationRef`欠落で失敗する。
- `CALL-004`: caller・target対応付けの実装と独立CLIは存在するが、本番パイプラインには未接続である。既存テストは単一の合成ケースだけであり、東1局を含む実映像や未見動画での動作は未検証である。従来の「東1局のポン3件・チー1件を直接映像で解決した」という記録は診断上の手動確認であり、自動処理の検証根拠には用いない。

2026-08-02の未修正自動処理では、8fps画像から329観測、15表示区間、4つの新規副露内容状態を生成した。副露内容の初出時刻について、Mリーグの「副露公開後にcallerが打牌する」順序を適用し、直前の対象打牌と直後のcaller打牌で4/4状態を自動的に挟んだ。

この段階では`callKind=unknown`、caller/target actorは4候補のままである。したがって「副露発生と前後打牌の時間窓」は取得済みだが、チー・ポン・カンの種別および人物確定は未Done。

- 自動副露観測: `tmp/full_sample/action_scan_8fps/meld_insets_automatic_v2.json`
- 自動時間窓: `tmp/full_sample/discard_motion_refinement_cross_shot_20260802/automatic_call_brackets.json`

## 小項目

- [x] 副露小窓の表示区間・内容状態を検出する（`meld_overlay.detect_meld_inset`等、[../../牌認識/副露牌種認識/CHECKLIST.md](../../牌認識/副露牌種認識/CHECKLIST.md)と共通）
- [x] 新規副露内容状態の初出を直前の対象打牌・直後のcaller打牌へ時刻順で自動接続する（東1局4/4）
- [ ] 4つの副露をチー・ポン・カンへ自動分類する
- [x] 検出した副露内容状態から在庫（inventory）を構築する（`meld_inventory.build_meld_inventory`）
- [ ] `meld_overlay`出力から`build_meld_inventory`入力への変換器を作る（`observationRef`欠落の解消）
- [x] ネームプレートprototype距離と直前打牌からcaller・targetを自動対応付けする（`automatic_call_alignment.align_meld_states_to_discard_turns`）
- [ ] 上記の自動対応付けが東1局以外・未見動画でも機能するか検証する
- [ ] `CALL-001`のチー初回候補誤認（既存面子再表示との混同）を解消する

2026-08-08のコード調査により、`CALL-004`は「対応付け関数と独立CLIは存在するが、本番パイプライン未接続、テストは単一の合成ケースのみ」と整理した。東1局以外・未見動画の検証小項目は未着手のままとする。

## Codexへの指示（2026-08-08発行）

対象: `ISSUE_TRACKER.md`の`CALL-004`行（現状・証拠列）と、本チケットの小項目「上記の自動対応付けが東1局以外・未見動画でも機能するか検証する」。

新規実装は不要。以下の調査と記述修正だけを行う。

1. `automatic_call_alignment.align_meld_states_to_discard_turns`が本番の`run`/`workflow.py`パイプラインから呼ばれているか、それとも独立CLI・テストからのみ呼ばれているかを確認する。
2. `tests/test_automatic_call_alignment.py`が何を検証しているかを確認する。東1局の実データ固定fixtureだけか、合成データか、複数局・複数動画を含むかを特定する。
3. 上記2点の事実に基づき、`ISSUE_TRACKER.md`の`CALL-004`行（現状・証拠列）を書き直す。「東1局はポン3件を...直接映像で解決した」という現在の記述を、`align_meld_states_to_discard_turns`の実在と実際の検証範囲を反映した内容へ置き換える。憶測で「一般化済み」と書かない。東1局限定の検証しかない場合はその旨を明記する。
4. 本ファイル（`鳴き検出/CHECKLIST.md`）の該当小項目を、検証範囲が東1局限定なら`[ ]`のまま維持し「現状」欄の該当行から「記述が古い可能性がある」という保留表現を外して確定した記述へ置き換える。東1局を超えて検証されていることが確認できた場合のみ`[x]`にする。
5. `優先度`・`依存`・`完了条件`列、`ステータス`（`in_progress`）は今回の調査結果だけでは変更しない。ステータスを変える場合は、変更理由となった具体的な証拠（テスト名・実行artifactパス）を記述へ添える。

成果物: 上記2ファイルの該当箇所の編集のみ。新しいtmp成果物やテストの追加は不要。

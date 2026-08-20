# 1本の動画から入力登録〜出力までを一括実行できる

最終更新: 2026-08-09（ISSUE_TRACKER.mdおよび実コードと突合済み）
対応課題: `PIPELINE-001`（P1, 依存: `EXPORT-001`。ステータス: `blocked`）

## 完了条件

動画1本から再開可能な全中間成果物と候補rawを生成すること。

## 現状（実コード確認済み）

正規化済み観測manifestから復元・検証・候補出力・比較・確定昇格までを`run`で実行する基盤は、`src/mleague_haihu_creator/workflow.py`の`run_manifest_pipeline`と`cli.py`の`run`サブコマンド（`_cmd_run`。動画は`--participants`等のハッシュ紐付けにのみ使用し、`--manifest`で正規化済み観測manifestを別途渡す設計）として実装済みで、`tests/test_workflow.py`にテストがある（IMPLEMENTATION_CHECKLIST.mdの記載とも一致。[../../../IMPLEMENTATION_CHECKLIST.md](../../../IMPLEMENTATION_CHECKLIST.md) 12節参照）。`run`は正規化済みmanifestの存在を前提としており、`run VIDEO`として入力登録・走査・認識・assembleの前半工程を接続する部分は未接続のまま。

`run_manifest_pipeline`の終了コードは、参加者・検証ゲート停止=3、fact-check不一致=4、復元レビューあり（`RECONSTRUCTION_REVIEWS_EXIT_CODE`）=5、正常完了=0が個別に実装済みだが（[BUG-045](../../../BUG_KNOWLEDGE_BASE.md#bug-045-牌譜復元レビューをrun結果へ伝播しなかった)）、未知の公式形式変更を扱う終了コードはまだなく、統一設計としては未完了。

## 小項目（素案・未フォルダ化）

- [ ] `run VIDEO`へ入力登録・走査・認識・assembleの前半工程を接続する
- [x] 動画・manifest・spec・設定のハッシュから再利用可能な中間成果物を判定する — `run_manifest_pipeline`の`base_hash`／`run_state.json`比較として実装済み
- [ ] エラー・`needs_review`・公式形式変更を終了コードで統一する — 個別の終了コード（3/4/5/0）はあるが、公式形式変更検知を含む統一設計は未着手

Codex実装確認後、各小項目を実際の関数・ファイルへ紐づけてTICKET.md化する。

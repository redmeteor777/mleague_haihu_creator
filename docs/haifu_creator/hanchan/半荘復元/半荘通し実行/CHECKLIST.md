# 半荘全体を中断・再開可能に通し実行できる

最終更新: 2026-08-09（実コードと突合済み。単一局チェックポイントの実装、複数局への未一般化の双方をコードで確認）
対応課題: (新規 — ISSUE_TRACKER.mdに未登録。着手前に正式なIDを追記することを推奨。関連: `PIPELINE-001`)

## 完了条件（案）

半荘全体（東1局〜終局）を1本の動画から中断・再開可能な単一runとして完走する。既存の`run_state.json`によるチェックポイント機構（[../../IMPLEMENTATION_CHECKLIST.md](../../IMPLEMENTATION_CHECKLIST.md) 12節参照）を複数局へ一般化する。

## 現状

`run_state.json`による単一局・単一工程単位の再利用は実装済み（`各工程完了時にrun_state.jsonを更新し、中断後に完了工程を再利用する`）。`src/mleague_haihu_creator/workflow.py`の`run_manifest_pipeline()`が実体で、単一の`manifest_path`・単一`work_dir/run_state.json`を受け取り、`participant-gate`等の工程ごとに入力ハッシュが一致すれば成果物を再利用する。局番号でループしたり複数局のmanifestをまとめて処理したりする引数・経路は存在せず、複数局にまたがるチェックポイントへの一般化は未着手。

## 小項目（素案・未フォルダ化）

- [ ] `run_state.json`を局番号単位で拡張する
- [ ] 局の途中で中断しても該当局から再開できるようにする
- [ ] 半荘全体の進捗（完了局・未完了局）を1つの成果物で追跡する

Codex実装確認後、各小項目を実際の関数・ファイルへ紐づけてTICKET.md化する。

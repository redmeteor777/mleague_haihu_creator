# 探索・ビームサーチの規模が妥当か検証する

最終更新: 2026-08-09（ISSUE_TRACKER.mdおよび実コードと突合済み）
対応課題: `ARCH-010`（P1, ステータス: `review`）

## 完了条件

物理動作タイムライン確定後に必要な探索範囲と、削除可能な複雑性が決まること。

## 現状（実コード確認済み）

上流観測（物理動作タイムライン）が未成立の段階で、ビーム探索機能が先に肥大化した経緯がある。ビーム探索・状態復元の部品自体は`src/mleague_haihu_creator/beam_search.py`の`BeamSearchConfig`（`beam_width`既定64、`maximum_expanded_hypotheses_per_observation`既定4096、`maximum_reconstruction_seconds_per_round`既定300秒）および`state_reconstruction.py`の遷移仮説生成として実装済みで、`cli.py`の`run`/`reconstruct`サブコマンドの`--beam-width`等から設定できる。`tests/test_beam_search.py`にテストがある（IMPLEMENTATION_CHECKLIST.mdの記載とも一致。[../../../IMPLEMENTATION_CHECKLIST.md](../../../IMPLEMENTATION_CHECKLIST.md) 7節参照）。ビーム幅・確定マージン・欠落許容量を評価結果から決定する作業、および現行探索の使用箇所棚卸しと削減判断はいずれも未着手。

## 小項目（素案・未フォルダ化）

- [ ] 現行ビーム探索の使用箇所を棚卸しする
- [ ] 物理動作タイムライン確定後に不要となる探索を特定する
- [ ] 削除・簡略化する機能を決定する

Codex実装確認後、各小項目を実際の関数・ファイルへ紐づけてTICKET.md化する。

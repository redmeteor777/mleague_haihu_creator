# 副露・槓で公開された面子の牌種を認識できる

最終更新: 2026-08-01（副露小窓の検出・クラスタリングはコード確認済み。牌種分類は未確認）
対応課題: `CALL-003`（依存: `CALL-002`, `TILE-001`）, `KAN-001`（依存: `CALL-003`, `CALL-004`）

## 完了条件

- `CALL-003`: チー・ポン・各カンの面子構成と取得牌位置をtop-kで保持する。
- `KAN-001`: 3素材すべてで槓種、牌種、actor、嶺上、追加ドラが接続される。

## 実装（`src/mleague_haihu_creator/meld_overlay.py`）

`detect_meld_inset`（副露小窓の検出）、`cluster_meld_inset_content_states` / `cluster_meld_inset_observations`（内容状態のクラスタリング、`_fingerprint_distance`で同一内容表示を統合）、`nearest_preceding_meld_inset`（直前の副露表示との対応付け）を確認した。これらは[../../物理動作検出/鳴き検出/CHECKLIST.md](../../物理動作検出/鳴き検出/CHECKLIST.md)の`CALL-002`（小窓の検出・在庫系譜クラスタリング）の実体に近い。ただし、正立化した面子画像から**牌種を分類する**処理（`CALL-003`本体）は`meld_overlay.py`内には見当たらず、実装箇所は未特定。

## 現状

- `CALL-003`: 正立化した副露小窓画像は生成済みだが、自動牌種分類は未完了（ISSUE_TRACKER記載、コード上も分類処理は未発見）。
- `KAN-001`: カンを含む3素材で追加ドラ枠と細走査区間の検出まで確認済み（ISSUE_TRACKER記載、`dora_overlay.py`が関連する可能性があるが未確認）。

## 小項目

- [x] 副露小窓の表示区間・内容状態を検出・クラスタリングする（`detect_meld_inset`, `cluster_meld_inset_content_states`, `cluster_meld_inset_observations`）
- [ ] 正立化した面子の牌種を自動分類する（実装箇所未特定。[../河牌認識/CHECKLIST.md](../河牌認識/CHECKLIST.md)と同様、`TileHogColourSvmClassifier`の転用可否を検討する余地がある）
- [ ] 横向き牌の取得元・向きを認識する
- [ ] 槓4枚組（暗槓・加槓・大明槓）の牌領域・牌種を自動抽出する

Codex実装確認後、面子牌種分類の実装箇所（新規か、既存分類器の転用か）を特定する。

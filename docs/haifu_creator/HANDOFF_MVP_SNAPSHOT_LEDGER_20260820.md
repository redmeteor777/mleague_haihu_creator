# 引継ぎ資料: スナップショット台帳MVP

最終更新: 2026-08-20
状態: active

## 1. 最初に読む正本

1. `AGENTS.md`
2. `docs/haifu_creator/SNAPSHOT_LEDGER_POLICY.md`
3. `docs/haifu_creator/チケット原本.csv`
4. `docs/DOCUMENT_GOVERNANCE.md`
5. 本書

旧方針の設計・チェックリストは `docs/haifu_creator/old/` に凍結されている。

## 2. 現在のブランチと実装

- 実装ブランチ: `codex/mvp-snapshot-ledger`
- 最新コミット: `e1f701c Add snapshot MVP handoff guide`
- CLI: `mleague-haihu snapshot-run`
- 実装: `src/mleague_haihu_creator/snapshot_pipeline.py`
- テスト: `tests/test_snapshot_pipeline.py`
- 台帳検証: `mleague-haihu snapshot-validate <snapshots.csv>`
- 局情報付与: `mleague-haihu assign-round <snapshots.csv> <observations.json> --audit <audit.json>`
- OCR接続局情報付与: `mleague-haihu assign-round-from-scenes <snapshots.csv> <scenes.json> --audit <audit.json>`

## 3. MVPのDone範囲

MVP-001「動画1本をスナップショット化する」とMVP-002「スナップショットを台帳化する」は、対象runについてDone。

- 入力動画: `D:\OBS\M\2026-07-20 08-42-11.mp4`
- 区間: 40.000〜100.000秒
- fps: 8
- 画像幅: 960
- `round_id`: `1z1-0`
- 画像: 480枚
- 台帳: 480行
- 欠落画像パス: 0件
- 出力: `D:\mleague_haihu_creator_bucket\game_id\snapshots\run_40p000_100p000_fps8\`
- claim verifier: `passed: true`
- manifest: `docs/haifu_creator/claims/MVP_SNAPSHOT_LEDGER_DONE_20260820.json`

## 4. 再現コマンド

```powershell
.\.venv\Scripts\Activate.ps1
mleague-haihu snapshot-run "D:\OBS\M\2026-07-20 08-42-11.mp4" `
  --output-root "D:\mleague_haihu_creator_bucket\game_id\snapshots" `
  --start-seconds 40 `
  --end-seconds 100 `
  --fps 8 `
  --round-id 1z1-0
```

同じrunを再生成する場合は、既存成果物を壊さないため別の`--output-root`を使う。既存Dドライブrunは権限により同一場所へのforce再生成ができない場合がある。

## 5. 出力構造

```text
<output-root>\<run_id>\
├─ images\t_<video_time>.jpg
├─ run.json
└─ snapshots.csv
```

`run_id` は開始時刻・終了時刻・fpsから作る。画像名は連番ではなく動画内時刻を使う。台帳の画像パスはrunディレクトリからの相対パス。

## 6. 次の作業

- 台帳検証（必須列、ID重複、時刻順、画像パス）: 実装済み。`python -m pytest`で513件成功
- MVP-003局情報付与: 実装済み。正本台帳をatomic更新し、未解決行と更新前後SHA-256を監査artifactへ記録する。全体テスト515件
- 既存scene_scan接続: 実装済み。左上局表示OCRと時系列クラスタ補間を局区間へ変換してから台帳へ付与する。単純な無条件前方補完は行わない。
- 本場由来列: 実装済み。`honba_source` と `honba_status` を追加し、`honba_signature` と `legal_progression` を区別する。実動画全体の未修正E2Eでは2090行中、対局外`non_match`126行を対象外とした1964行をすべて解決。限定スコープのclaim verifierはPASS。全動画行claimは対象外行を含むため未達のまま。
- MVP-005風名: 実装済み。参加者artifactの各playerへ `wind`（東家・南家・西家・北家）を付与する。実動画東1局の未修正artifactで4席との1対1対応を確認し、claim verifier PASS。関連39件・全517件のテストも通過。

## 7. 次のMVP: 東家・南家・西家・北家の取得（MVP-005）

次は、既存の未修正`opening_participants` artifactから、4席を東家・南家・西家・北家として利用者向けに明示する。`seat=0,1,2,3`との固定対応を機械検証し、親（dealer）の判定とは混同しない。

実装時は、既存の局表示OCR・`scene_scan`の時系列処理を再利用し、本場が直接観測された値と合法的な時系列推定値を区別する。単に外部JSONの`honba`を転記するだけのDone判定は禁止する。Done条件は`docs/haifu_creator/MVP_TICKETS_20260820.md`のMVP-004を正本とする。
- `scene_type` の自動付与
- 動画全体からの局境界・`round_id` の自動付与
- Dドライブの標準bucketルート設定
- 入力元動画台帳との結合
- 台帳の列追加（画角、席、手牌、河、副露）

作業終了時は、必ず `チケット原本.csv`、`CURRENT_IMPLEMENTATION_STATUS.md`、必要なclaim manifestを更新してから次のエージェントへ引き継ぐ。

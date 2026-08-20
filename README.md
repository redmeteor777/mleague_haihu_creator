# mleague_haihu_creator

Mリーグの放送動画から`mleague_analyzer`互換raw牌譜を生成するプロジェクト。
公式予定の取得・対局識別・gameId生成・動画プローブに加え、場面走査、手牌観測、通常手番・副露の状態復元部品およびMリーグ固有ルール制約を段階的に実装している。

## セットアップ

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
```

## Phase 1コマンド

公式予定を取得する。

```powershell
mleague-haihu schedule fetch `
  --season 2025-26 `
  --month 2025-09 `
  --output work\schedule_2025_09.json
```

動画情報とSHA-256を取得する。

```powershell
mleague-haihu probe input.mp4
```

キーフレームを粗走査し、対局画面・カットアウェイと局表示の変化を索引化する。

```powershell
mleague-haihu scan input.mp4 `
  --output-dir work\scan
```

画面から確認した日付・試合番号・チームを公式予定と照合する。

```powershell
mleague-haihu identify `
  --schedule work\schedule_2025_09.json `
  --date 2025-09-25 `
  --match-number 1 `
  --team KONAMI `
  --output work\identity.json
```

正規化済みの観測候補から、麻雀の手番制約を満たす局イベント列を復元する。

```powershell
mleague-haihu reconstruct `
  --input work\observation_manifest.json `
  --output work\reconstructed.json `
  --review-output work\review_queue.json
```

候補が一意に定まらない場合も中間成果物を保存し、終了コード3でレビューが必要なことを通知する。

`observe-round`で得た手牌shotを複数フレームで牌分類する。

```powershell
mleague-haihu recognize `
  --shots work\rounds\1z1-0\hand_shots.json `
  --round-id 1z1-0 `
  --templates D:\mleague_analyzer_bucket\static\tiles `
  --count 13 --count 14 `
  --output work\rounds\1z1-0\hand_observations.json
```

副露後は`--count 10 --count 11`等を指定できる。未指定時は全候補枚数を保持する。

同一画角の打牌前・直後・残存確認フレームから河牌候補を作る。ROIとpatch余白はフレーム比率で指定し、必要ならpatch候補を追加する。

```powershell
mleague-haihu observe-river `
  --before work\frame_before.jpg `
  --after work\frame_after.jpg `
  --confirmation work\frame_confirmation.jpg `
  --round-id 1z1-0 `
  --observation-ref hand-shot-0001 `
  --roi 0.255 0.250 0.359 0.361 `
  --patch-padding 0.023 0.056 0.061 0.083 `
  --calibration-dir work\calibration_verified `
  --classifier exemplar-embedding `
  --output work\rounds\1z1-0\river_observations.json
```

`assemble`へ`--river-evidence work\rounds\1z1-0\river_observations.json`を渡すと、同じ観測IDの`discardCandidates`へ結合する。分類余白が不足する場合は成果物を保存したまま終了コード3を返す。

検証済みの復元結果を互換rawと証跡へ変換する。

```powershell
mleague-haihu export `
  --spec work\export_spec.json `
  --reconstructed work\reconstructed.json `
  --validation work\validation.json `
  --output-dir work\exports
```

映像のみの成果物をハッシュで固定した後、評価用rawと事後比較する。

```powershell
mleague-haihu fact-check `
  --reconstructed work\reconstructed.json `
  --candidate work\exports\candidate.json `
  --reference reference_raw.json `
  --output work\fact_check.json `
  --evidence work\exports\candidate.evidence.json `
  --final-output-dir work\final
```

重大不一致では終了コード4を返し、生成値を上書きせずレビューキューを作成する。

正規化済み観測manifest以降を一括実行する。各成果物の入力ハッシュを`run_state.json`へ保存し、同じ入力で再実行した場合は完了済み工程を再利用する。

```powershell
mleague-haihu run input.mp4 `
  --manifest work\observation_manifest.json `
  --spec work\export_spec.json `
  --work-dir work\run `
  --reference reference_raw.json
```

`--reference`を省略した場合は`exports\candidate.json`まで生成し、指定した場合は事後比較を通過したときだけ`final\{gameId}.json`へ昇格する。

## テスト

```powershell
python -m pytest -q
```

詳細は[スナップショット台帳中心方針](docs/haifu_creator/SNAPSHOT_LEDGER_POLICY.md)および[raw仕様](docs/raw_log_spec.md)を参照する。旧基本設計・詳細設計は`docs/haifu_creator/old/policy_20260820/`に凍結保存している。

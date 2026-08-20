# ドキュメント運用方針

最終更新: 2026-08-20

## 目的

このプロジェクトの作業・設計・評価・証拠の正本を明確にし、Codexとユーザーだけで一貫して進行できる状態を保つ。

## 正本の役割

| 用途 | 正本 | 内容 |
|---|---|---|
| 作業ルール | `AGENTS.md` | 作業開始条件、評価規則、報告規則、ファイル運用 |
| 利用者向け概要 | `README.md` | セットアップ、実行例、現在の入口 |
| 課題・優先順位 | `docs/haifu_creator/チケット原本.csv` | 現行チケットの作業一覧 |
| 旧課題・進捗 | `docs/haifu_creator/old/ISSUE_TRACKER.md` / `old/IMPLEMENTATION_CHECKLIST.md` | 旧方針の凍結資料 |
| 現在状況 | `docs/haifu_creator/CURRENT_IMPLEMENTATION_STATUS.md` | 最新の未修正成果物に基づく状態報告 |
| 現行基本方針 | `docs/haifu_creator/SNAPSHOT_LEDGER_POLICY.md` | スナップショット台帳を中心とする処理方針とDone分解 |
| 旧基本設計 | `docs/haifu_creator/old/policy_20260820/BD_video_haifu_generation.md` | 旧方針の凍結資料 |
| 旧詳細設計 | `docs/haifu_creator/old/policy_20260820/DD_video_haifu_generation.md` | 旧方針の凍結資料 |
| 不具合知見 | `docs/haifu_creator/BUG_KNOWLEDGE_BASE.md` | 症状、原因、修正、残課題、再発防止 |
| 不採用手法 | `docs/haifu_creator/REJECTED_APPROACHES.md` | 再採用してはいけない手法と根拠 |
| 評価手順 | `skills/evidence-gated-reporting/SKILL.md` | claim、manifest、verifierの必須手順 |
| 一時成果物 | `docs/haifu_creator/TMP_CATALOG.md` | 保持、隔離、削除、参照の管理 |

## 文書の状態

- `active`: 現在の判断・実装・運用に参照する。
- `historical`: 過去の設計・評価・レビュー記録。現行方針の根拠には単独で使わない。
- `superseded`: 新しい正本に置き換えられた。リンク先としてのみ保持する。
- `retired`: 参照しない。削除候補だが、証拠・来歴を確認してから削除する。

## Codex一本化の進行手順

1. Codexは作業開始前に `AGENTS.md`、`SNAPSHOT_LEDGER_POLICY.md`、`チケット原本.csv` を確認する。旧チケット・旧設計は履歴確認が必要な場合だけ参照する。
2. 課題の優先順位、影響範囲、Done条件、方針、Before/Afterを確定してから実装する。
3. 調査で見つけた懸念は、既存課題に紐付けるか、ユーザー承認を得て課題化する。
4. 実装後は未修正成果物、再現コマンド、SHA-256、verifier結果を記録する。
5. 文書内の過去エージェント名は歴史的事実として残してよいが、現在の依頼先・判断主体はCodexと明記する。

## 文書改版ルール

- 設計変更はBD、DD、Issue Tracker、Checklist、関連テストを同じ変更単位で更新する。
- 現在値には必ず最終更新日、対象範囲、根拠artifactを付ける。
- 評価結果は `candidate` / `observed` / `validated` / `done` / `accuracy` 等のclaim stateを明記する。
- 歴史資料を書き換えて現在の結果に見せない。誤りを訂正する場合は訂正記録を追記する。
- 参照されていない中間資料は直ちに削除せず、まず `historical` または `retired` として棚卸しする。

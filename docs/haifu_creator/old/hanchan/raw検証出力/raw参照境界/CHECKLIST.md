# raw参照禁止と事後評価の境界を守れる

最終更新: 2026-08-09（ISSUE_TRACKER.mdおよび実コードと突合済み。`ARCH-009`自体は`review`のまま）
対応課題: `ARCH-009`（P1, `review`）, `EVAL-001`（P0, 依存: `ARCH-009`。ステータス: `open`）, `EVAL-002`（P0, 依存: `ARCH-009`。ステータス: `open`）

## 完了条件

- `ARCH-009`: 映像成果物のfreeze、hash、評価開始条件、学習用データの`productionInputEligible`が一貫する。
- `EVAL-001`: ツモ、打牌、鳴きの時刻区間とactorを事後評価用に保持する。生成入力には使用しない。
- `EVAL-002`: 学習・較正・評価動画が分離され、牌単位・動作単位の指標が出る。

## 現状

`[../../../frozen_evaluation/PLAN.md](../../../frozen_evaluation/PLAN.md)`が、教師集合と評価対象動画の分離、freeze前後のGround Truth使用禁止、自動成果物のSHA-256固定などraw参照境界の運用ルールを定義し、実際に凍結runとして実行されている（コード・実行記録を確認済み）。ただし`EVAL-001`/`EVAL-002`自体（評価用ラベルの汎用的な保持形式や、動画単位分離の指標出力の一般化）はISSUE_TRACKER上`open`のままであり、frozen_evaluationの枠組みとは別に整備が必要。

## 小項目（素案・未フォルダ化）

- [ ] 映像成果物のfreeze・hash記録の仕組みを維持・一般化する
- [ ] 評価用ラベル（時刻区間・actor）を生成入力から分離して保持する
- [ ] 学習・較正・評価動画を分離し、牌単位・動作単位の指標を出す

証拠ゲート付き報告の運用自体は`docs/haifu_creator/BUG_KNOWLEDGE_BASE.md`の[BUG-020](../../../BUG_KNOWLEDGE_BASE.md#bug-020-候補生成や件数一致を検証完了として報告した)が起点であり、`skills/evidence-gated-reporting/`と`CLAUDE.md`の証拠ゲート規定はこのインシデントの再発防止として追加された。raw参照境界の遵守状況を報告する際は同スキルの適用が前提になる。

Codex実装確認後、各小項目を実際の関数・ファイルへ紐づけてTICKET.md化する。

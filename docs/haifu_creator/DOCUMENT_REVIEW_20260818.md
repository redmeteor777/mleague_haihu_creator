# ドキュメント査読・Codex一本化計画

## 査読結果

### 維持する現役文書

- `old/policy_20260820/BD_video_haifu_generation.md`
- `old/policy_20260820/DD_video_haifu_generation.md`
- `ISSUE_TRACKER.md`
- `IMPLEMENTATION_CHECKLIST.md`
- `CURRENT_IMPLEMENTATION_STATUS.md`
- `BUG_KNOWLEDGE_BASE.md`
- `REJECTED_APPROACHES.md`
- `PIPELINE_STAGE_EVALUATION.md`
- `hanchan/**/CHECKLIST.md`
- `skills/evidence-gated-reporting/SKILL.md`

これらは、設計・課題・進捗・評価・不具合・工程ゲートを分担しており、重複を減らしながら相互リンクを維持する。

### 歴史資料として保持する文書

- `CLAUDE_DESIGN_REVIEW.md`
- `CLAUDE_DESIGN_REVIEW_ASSESSMENT.md`
- `CODEX_DOC_SYNC_CONFIRMATION_20260815.md`
- `review/**`
- `frozen_evaluation/**`
- `CHI_FINE_SCAN_REPORT.md`
- `PON_FINE_SCAN_REPORT.md`
- `RIVER_STATE_COUNT_EXPERIMENT.md`
- `TURN_TIMELINE_FORMAT_REPORT.md`
- `CONFIDENCE_SAMPLING_REPORT.md`
- `EAST1_CURRENT_ANALYSIS_VIEW.md`

これらは評価・設計判断の来歴として価値があるため削除しない。ただし、現行方針の正本ではなく、現在の作業指示にも使わない。Claude固有の依頼文は歴史的記録として扱い、現行依頼先をCodexへ読み替える。

### 統合・改版する文書

- `AGENTS.md` と `CLAUDE.md`: `AGENTS.md`を正本にし、`CLAUDE.md`は互換案内へ縮小する。
- `docs/agent_reporting_incidents.md`: Claude固有の表現を「AIエージェントの報告インシデント」へ一般化する。
- `SORTING_ACCURACY_EVALUATION.md`: Claude目視診断の章は「診断担当者またはAIエージェント」に一般化し、正式評価はevidence-gated-reportingへ委譲する。
- `TMP_CATALOG.md`: 2026-08-18の削除記録と新出力規約を参照する。

### 削除しないもの

証拠artifactを参照する文書、実映像評価のrun記録、Ground Truthの来歴、BUG Knowledge Base、Rejected Approachesは、冗長に見えても削除しない。削除候補にする場合は参照を機械的に確認し、代替先と移管記録を先に作る。

## Codex一本化後の運用

- 判断主体: ユーザーが最終承認し、Codexが調査・設計・実装・検証・文書更新を担当する。
- 作業入口: `AGENTS.md` → `ISSUE_TRACKER.md` → `IMPLEMENTATION_CHECKLIST.md`。
- 設計入口: BD/DD。レビュー資料は設計判断の入力であり、正本ではない。
- 評価入口: `skills/evidence-gated-reporting/SKILL.md`。肯定的な完了・精度報告にはverifier PASSを必須とする。
- 不具合入口: `BUG_KNOWLEDGE_BASE.md`。新しい実害はIssue Trackerにも紐付ける。
- 作業終了条件: コード、テスト、未修正artifact、claim manifest、関連文書の状態が一致していること。

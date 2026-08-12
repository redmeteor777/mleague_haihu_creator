# 放送動画牌譜生成機能 Claude設計レビュー（2026-07-23）

## 0. 文書情報

| 項目 | 内容 |
|---|---|
| レビュー対象 | [ISSUE_TRACKER.md](./ISSUE_TRACKER.md) 12章の依頼事項10問 |
| 参照文書 | ISSUE_TRACKER.md, BD_video_haifu_generation.md, DD_video_haifu_generation.md, IMPLEMENTATION_CHECKLIST.md, CONFIDENCE_SAMPLING_REPORT.md |
| 参照実装 | `src/mleague_haihu_creator/`（46ファイル、約12,458行）、`tests/`（55ファイル） |
| 方法 | 設計文書の通読に加え、実装本体を走査し、設計上の記述と実コードの一致・不一致を確認した |

## 1. 全体診断

このプロジェクトの各部品は個別に見ると水準が高い。`meld_inventory.py`の匿名副露者クラスと候補対モデル、`kan_evidence.py`の槓種解決、`beam_search.py`の合法性優先探索、`tile_classifier.py`のraw較正データ隔離ガード、`fact_check.py`のハッシュ固定は、いずれも設計文書の記述とほぼ一致する形で実装済みである。

しかし東1局で観測されている症状（手牌完全一致0/40、人物別候補数`9/14/22/12`、河top3一致0/14）の主因は、牌認識精度そのものよりも先に、**「明らかに不可能な入力を機械的に検出して止める最も安い仕組みが実装されていない」**ことにある。具体的には次の2点が根本原因に直結している。

1. `resolve_subject()`（`subject_tracking.py`）は手番合法性・手牌連続性・点棒・ネームプレート色を統合する設計どおりの関数として実装済みだが、唯一の呼び出し元`hand_recognition.py:540`ではネームプレート色だけが渡され、`legal_turn_players`・`hand_continuity_players`・`score_players`は渡されていない。手番数を機械的に制約する最強のシグナルが未接続のまま、色だけで人物候補を出しているため、`9/14/22/12`のような1局内であり得ない配分がそのまま後段へ流れた。
2. `turnStartCount`/`discardCount`という設計文書自身が定義した不変条件（IMPLEMENTATION_CHECKLIST.md「直近の受入条件」）は、`src/`のどこにも実装されていない（grep 0件）。したがって「57画面候補」のような明らかにおかしい数字を、ビーム探索を1回も走らせる前に安価な算術チェックだけで弾く仕組みが存在しない。

一方で`beam_search.py`＋`state_reconstruction.py`＋`turn_tracking.py`等（合計約1,200行）は完全にCLI（`reconstruct`/`run`）へ配線済みで、合法性剪定・重複排除・探索予算管理まで実装されている。つまり**「安価な入力検査を飛ばして、高価で精巧な仮説探索を壊れた入力に対して律儀に実行している」**状態である。ARCH-010が懸念する「上流観測が未成立の段階で探索機能が肥大化した」は、探索アルゴリズム自体の設計ミスではなく、この配線漏れ・ゲート欠如が原因と判断する。

## 2. 依頼事項10問への回答

### Q1. ARCH-001: 物理動作タイムライン方式は妥当か。より単純で堅牢な主軸があるか。

妥当であり、採用を推奨する。ただし「タイムラインオブジェクトを新規に設計する」のではなく、**まず`turnStartCount`/`discardCount`の算術検算を実装する**ことを最優先にすべきである。これは牌種認識・人物確定・順序復元のいずれにも依存せず、局全体の「動作の個数」だけで健全性を判定できる最も安いテストであり、`9/14/22/12`のような破綻を秒未満のコストで検出できた。フルタイムラインの構築はこの検算が通ってから着手する。

### Q2. ARCH-002: 動作数不変条件の一般化に漏れ・二重計上はないか。

IMPLEMENTATION_CHECKLIST.mdの式（`turnStartCount = normalDrawCount + chiPonCallCount + daiminkanStartCount`、`discardCount = turnStartCount - terminalWithoutDiscardCount`）自体は暗槓・加槓を同一手番内遷移として除外し、大明槓後の嶺上ツモを別カウンタに逃がす設計で、ツモ和了・槍槓の`terminalWithoutDiscardCount=1`も含めて筋は通っている。ただし2点未定義・要確認がある。

- 嶺上ツモ数の検算式が定義されていない。`rinshanDrawCount == ankanCount + kakanCount + daiminkanCount - chankanInterruptedCount`のような対応する不変条件を追加し、カン関連イベントの二重計上・欠落も同じ枠組みで検出できるようにすべきである。
- BD第14章の状態仮説除外リストは「複数家和了」を途中流局系と同列に除外している。Mリーグ実際のルールがダブロン（二家和了）を有効な結果として認める場合、この除外は正しい仮説を機械的に棄却するバグになる。ルール文書上の根拠（条文番号等）を`RuleProfile`に明記してから、RESULT-001・EXPORT-001を複数和了を含む局へ適用すべきである。

### Q3. 固定fpsとイベント駆動の二段走査をどう構成すべきか。必要fpsをどう評価すべきか。

現状の`scene_scan.py`はfpsパラメータを持たず、FFmpegのキーフレーム抽出のみを行っている（DD 8.1の粗走査に相当し、ここは設計どおり）。一方、DD 8.3が想定する「対局区間だけ8fps」の行動走査や、河・手牌の動作トリガー型細走査は`scene_scan.py`には実装されておらず、`meld_inventory.py`のfineScanWindowと`kan_evidence.py`のbuild-kan-windowsだけがこのパターンを実装済みである。

推奨する三段構成は次のとおり。

1. 粗走査（実装済み）：局・場面境界の確定のみ。
2. 対局区間内の中密度固定fps（例: 4〜8fps）：手牌ROI・河ROI・副露小窓ROIそれぞれの差分エネルギーを候補動作時刻として拾う軽量パス。まだ実装なし。
3. 動作候補時刻±1〜2秒の高fps細走査（既存の副露・槓細走査と同じパターンを河・ツモへ拡張する）。

必要fpsの決定は、独立の精度指標を新設せず、Q1で導入する`turnStartCount`/`discardCount`検算をそのまま評価指標に使うことを推奨する。東1局で不変条件が閾値内に収まる最小のfps・トリガー構成を採用し、他局でも同条件が保たれるか確認する。

### Q4. 河への設置動作・ツモ取得動作・副露在庫のどれを手番境界の第一根拠にすべきか。

**河への設置動作（打牌）を第一根拠にすることを推奨する。** 理由は次のとおり。

- 打牌は（ツモ和了・槍槓で終わる手番を除き）すべての手番を終端させる唯一のイベントであり、1手番=1打牌という最も単純な1:1対応を持つ。
- 打牌は卓上の静的領域に新規の不透明な牌が出現するという空間的に局所化された大きな変化であり、理牌中の手内移動と紛れやすいツモ検出よりも信号対雑音比が高い。
- 副露在庫（`meld_inventory.py`）は既に成熟しているが、副露を伴わない手番はカバーしない。副露証拠は打牌ベースの手番境界に対する交差検算として使うのが適切であり、第一根拠にはできない。

**ツモは直接検出を第一根拠にしないことを推奨する。** 算術的に`normalDrawCount = discardCount + terminalWithoutDiscardCount - chiPonCallCount - daiminkanStartCount`として導出できるため、DRAW-001の課題設定を「全ツモを直接検出する」から「導出値と、取得できた範囲の直接観測（HAND-002のツモ後フェーズ）を突き合わせる副次検算にする」へ縮小できる。これは現在ボトルネックである河検出（15/56）へ開発資源を再配分する根拠にもなる。

### Q5. 画角・座席・ROIをハードコード、年度プロファイル、画像追跡のどこで管理すべきか。

DD 4.1のSeasonProfile例YAMLには既に`broadcast: {roundOverlayRoi, handSearchRoi, nameplateRoi, localScoreRoi, resultRoi}`という設定面が定義されているが、実装した`season_profile.py`の`SeasonProfile`はルール・予定情報のみで、この`broadcast`セクションに相当するフィールドを持たない。`river_tracking.py`の`RiverLayout`はCLI引数から都度組み立てる単一の固定ROIであり、画角クラスの概念自体が`src/`に存在しない。

推奨は「**設計文書が既に指定済みだが未実装の設定面を実装する**」ことであり、新規設計は不要である。

- `SeasonProfile.broadcast`を単一ROIから、画角クラスごとの名前付きROIセット（`cameraAngles: [{id, detectionSignature, handSearchRoi, nameplateRoi, riverRoi, meldInsetRoi}]`）のレジストリへ拡張する。
- 画角検出は`scene_scan.py`の`assign_round_clusters`が既に使っている署名クラスタリングの仕組みを再利用し、画角クラスへ流用する（新規アルゴリズムを追加しない）。
- 画像追跡（カメラのパン・ズームへの連続追従）は最もコストが高い選択肢であり、後回しにすべきである。放送は少数の固定カメラプリセットの切替が主体である可能性が高く、まず対局区間内フレームの署名クラスタ数を実測し、プリセット数が少数（数個〜十数個程度）であることを確認してから、追跡の要否を判断すべきである。

### Q6. 匿名副露所有者と`(caller,target)`候補対のモデルに不足はないか。

モデル自体に大きな不足はない。`meld_inventory.py`は`ownerClassCandidates`・`callerTargetCandidates`をDDの記述とほぼ一致する形で実装しており、4枚制約を候補生成時に適用しない設計判断も明文化されている。**このモデルは変更せず維持することを推奨する。**

残る不足は、DD 13.2が定義する`CallSequenceEvidence`（`targetDiscardRef`→`exposureRef`→`callerDiscardRef`の時系列連結）に相当する実装が確認できなかった点である。これはCALL-004の残作業そのものであり、Q4で優先順位を上げる河検出（DISC-001）が改善しないと構築できない。モデルの再設計ではなく、依存順序どおりDISC-001を先に進めることを推奨する。

### Q7. 人物同定におけるハード制約と確率的スコアの境界は適切か。

設計としては適切である。`resolve_subject()`は手番合法性を優先し、色だけで確定させない構造を持つ。**問題は設計ではなく配線である。** 唯一の呼び出し元`hand_recognition.py:540`では`legal_turn_players`が既定値（全4人非制約）のまま呼ばれ、`hand_continuity_players`と`score_players`（`score_identity.score_player_candidates`、呼び出し元ゼロ）も渡されていない。設計されたハード制約のうち実際に効いているのはネームプレート色のみであり、これは`9/14/22/12`という不可能な配分を許した直接原因である可能性が高い。

対応は新規実装ではなく結線であり、既存のテスト済み部品（`turn_tracking`の状態、`hand_continuity.rank_hand_owner_candidates`、`score_identity.score_player_candidates`）を`resolve_subject`の呼び出しへ渡すだけで済む。コストの割に効果が最も大きい修正の一つである。

### Q8. 現在のビーム探索・状態復元は過剰設計か。削除・延期すべき機能は何か。

削除は推奨しない。合法性剪定・重複排除・探索予算管理を備えた約1,200行の実装は成熟しており、テストも揃っている。ARCH-010自身が述べるとおり、複雑性削減の判断は物理動作タイムラインが確定してから行うべきであり、現時点で「壊れている」と判断できる根拠はない。

推奨するのは**凍結**である。Q1の`turnStartCount`/`discardCount`検算が東1局で通過するまで、`beam_search.py`・`state_reconstruction.py`へ新しいペナルティ項や候補展開ロジックを追加しない。特に、壊れた上流入力に対して正解らしき仮説を拾わせるために`beamWidth`や閾値を緩めるような調整は、上流のバグを隠しつつ実行時間だけを悪化させるため避けるべきである。閾値の本格的なチューニングは、上流が信頼できる入力を出せるようになった後に行う。

### Q9. 各工程の入力ゲート、失敗時の差戻し先、`needs_review`の粒度は適切か。

`needs_review`の粒度方針（CONFIDENCE_SAMPLING_REPORT §6の4段階：シーン誤検出→合法列ゼロ→複数合法列の残存→証拠不足）はDD 22.3と整合しており妥当と判断する。ただしこれは各モジュールに分散した`reasonCode`として非公式に実装されているのみであり、`classify_review_trigger()`のような共通関数へ統一し、レビュー件数を計測・報告可能にすることを推奨する（REVIEW-001・EVAL-003の前提になる）。

入力ゲートには明確な欠落がある。GATE-001（不可能なイベント列を状態探索前に拒否する）は実装がゼロであることをコード走査で確認した。`validation.py`は復元**後**の結果を`TurnTracker`で再生する事後検証のみで、探索**前**に「1人の候補件数が局内で成立し得る最大手番数を超えていないか」を見る安価なチェックは存在しない。これがQ7の配線漏れと合わさって、`9/14/22/12`が診断成果物として人の目に触れるまで誰にも止められなかった直接の理由である。`assert_feasible_event_counts()`のような算術のみの関数を`assemble`直後・`reconstruct`直前に追加することを最優先で推奨する。

また、`review.py`の`ReviewImage.role`は`"before"`/`"after"`を型として持つが、`src/`のどこからも生成されていない（grep 0件）。ARCH-007が要求する「各動作に前・動作・後フレームが必須」は現状満たされていない。フレーム自体は`HandShot.evidence`等で既に取得されている場合が多いため、新規取得ではなく既存の取得箇所で既存のroleタグを付け始めるだけで前進できる。

### Q10. rawを生成入力へ漏らさず、開発評価には有効利用するデータ分離方針は十分か。

中核メカニズムは十分に強固である。`tile_classifier.py`は`productionInputEligible is not False`または`positionLabelsVerified is not True`の較正manifestをロード時に`ValueError`で拒否しており、`fact_check.py`は比較前にvideo-only成果物をハッシュ固定し、最終昇格前に再ハッシュ照合する。この2箇所は設計文書の意図どおり実装されており、**変更不要**と判断する。

残る改善余地は横展開である。同じ「ロード時に`productionInputEligible`を検査して拒否する」パターンが、現状この2箇所にだけ個別実装されている。今後、較正・参照データに触れるモジュールが増えるたびに同じガードを再実装するのではなく、`artifacts.py`等に`require_production_eligible(manifest)`のような共有ユーティリティを一つ用意し、全モジュールがそれを呼ぶ形に一般化することを推奨する。あわせて、`score_identity.py`のように現在未使用の部品を将来配線する際、参照raw由来のデータを開発中にうっかり本番経路へ混入させない設計上の縛りを、配線時にレビューチェックリストへ明記すべきである。

## 3. 重大度付き指摘一覧

| 重大度 | 対象 | 指摘 | 根拠 | 推奨対応 |
|---|---|---|---|---|
| Critical | ID-001 / ARCH-005 | `resolve_subject()`は4シグナル統合可能だが、唯一の呼び出し元で色シグナルしか渡していない | `hand_recognition.py:540` | `legal_turn_players`・`hand_continuity_players`・`score_players`を結線する |
| Critical | GATE-001 / COUNT-001 | 不可能なイベント数を探索前に拒否する仕組みが未実装。`turnStartCount`/`discardCount`はsrc内0件 | grep結果、`validation.py`は事後検証のみ | 算術のみの`assert_feasible_event_counts()`を`assemble`後・`reconstruct`前に追加する |
| High | DISC-001 | 河検出が15/56（27%）で他の多くの課題（CALL-004、HAND-002、COUNT-001実測）の律速になっている | ISSUE_TRACKER §3 | meld/kanの追加精緻化より河検出密度向上を優先する |
| Medium | ARCH-004 / SEASON-001 | DD 4.1が既に定義したSeasonProfile.broadcast ROI面が未実装。画角クラス概念がコードに存在しない | `season_profile.py`, `river_tracking.py` | DDが既に指定済みの設定面を実装する（新規設計不要） |
| Medium | ARCH-007 | `ReviewImage.role="before"/"after"`が型定義のみで生成コードが0件 | grep結果 | 既存フレーム取得箇所で既存roleタグを付け始める |
| Medium | ID-001 | `score_identity.score_player_candidates`は実装・テスト済みだが呼び出し元0件 | grep結果 | Q7の配線と同時に接続する |
| Low | ARCH-002 | 嶺上ツモ数の検算式が未定義（カン数との対応） | DD/CHECKLIST該当箇所 | `rinshanDrawCount`不変条件を追加定義する |
| Low | ARCH-002 / RESULT-001 | 「複数家和了」を途中流局と同列に除外しているが、実ルールでのダブロン許否が未確認 | BD第14章 | `RuleProfile`にルール根拠を明記し確認する |
| Info | — | `meld_inventory.py`・`kan_evidence.py`・`tile_classifier.py`のraw隔離ガード・`fact_check.py`のハッシュ固定は設計どおり成熟済み | コード走査 | 変更不要。同じ品質基準を他モジュールへ横展開する参考にする |

## 4. 採用・変更・凍結の設計判断

- **採用（現状維持）**: ARCH-001物理動作タイムライン方式への転換／meld_inventoryの匿名所有者クラス＋候補対モデル／kan_evidenceの多信号槓種解決／tile_classifierとfact_checkのraw隔離メカニズム。
- **変更**: 手番境界の第一根拠を打牌（河）にし、ツモは算術導出＋副次検算へ縮小する／SeasonProfileへ画角ROIレジストリを実装する／`resolve_subject`の全シグナルを結線する／GATE-001を新設する／`productionInputEligible`ガードを共有ユーティリティへ一般化する。
- **凍結（削除ではない）**: `beam_search.py`／`state_reconstruction.py`への新規機能追加・閾値本チューニングは、COUNT-001検算が東1局で通過するまで停止する。画像追跡ベースの動的ROIは画角プリセット数の実測結果が出るまで着手しない。
- **要判断保留**: `action_tracking.py`の`rank_removed_slots`/`predict_oriented_tile`はパイプライン未配線のまま孤立している。河検出強化（DISC-001）に組み込むか、明示的にアーカイブするかを決める。

## 5. 推奨パイプライン図

BDの10ステージ構成は維持しつつ、ステージ4（選手・座席解決）とステージ5（状態復元）の間に新設ゲートを挿入する。

```text
0 入力登録 → 1 対局識別 → 2 場面索引
                                │
        ┌───────────────────────┴───────────────────────┐
        │                                                 │
3A 副露先行走査（既存・成熟）              3B' 河・打牌トリガー細走査（新規強化）
        │                                                 │
        └───────────────────────┬───────────────────────┘
                                 ↓
                    3C 画面観測（手牌・河・ネームプレート・点数）
                                 ↓
        4 選手・座席解決（resolve_subjectへ全シグナル結線）
                                 ↓
        4.5 [新設] GATE-001: turnStartCount/discardCount検算
            不可能な人物別件数・打牌数を算術のみで拒否
                                 │ 通過
                                 ↓
        5 状態復元（ビーム探索、当面は凍結・チューニング停止）
                                 ↓
        6 検証 → 7 レビュー → 8 互換変換 → 9 事後比較 → 10 確定出力
```

## 6. P0課題の推奨実装順と受入条件

ISSUE_TRACKER.mdの各IDの完了条件はそのまま正とする。ここでは着手順序と、コード走査で判明した追加の受入条件のみを補足する。

1. **COUNT-001 / GATE-001**（新規最優先）: 牌種認識・映像走査の改善を待たずに着手可能。受入条件はCHECKLIST記載の式に加え、`rinshanDrawCount`の検算式を追加する。
2. **ID-001（配線修正）**: `resolve_subject`呼び出しへ`legal_turn_players`/`hand_continuity_players`/`score_players`を接続し、既存テストが通ることに加え、東1局の人物別候補数が局の巡目上限を超えないことを受入条件に追加する。
3. **DISC-001 / DISC-002**: meld/kanの更なる精緻化より優先する。受入条件はISSUE_TRACKER記載のとおり。
4. **SCAN-001**: 副露・槓で実装済みのfineScanWindowパターンを河・ツモへ拡張する。
5. **EVENT-001**: 1〜4適用後に過分割・誤統合が実際にどこまで縮小するか再評価してから着手範囲を確定する。
6. **DRAW-001**: Q4の算術導出方針へ課題定義を縮小し、直接検出は副次検算に位置づける。
7. **CALL-004 / KAN-001仕上げ**: DISC-001改善後、`CallSequenceEvidence`相当の連結を実装する。
8. **HAND-002**: 改善された動作境界を使い、打牌前・ツモ後・打牌後のフェーズ分離を実装する。
9. **TILE-001 / RIVER-001**: 1〜8適用後に再計測する。上流が壊れた状態での分類器チューニングは避ける。
10. **TIMELINE-001 / RECON-001**: 1〜9を東1局へ通しで適用し、再評価する。

## 7. 追加で必要なサンプル・教師データ

- 東1局と同一放送・同一カメラ構成で条件の異なる別局（画角プリセット数の仮定を1局だけの偏りで判断しないため）。
- 明瞭な前後証拠を伴うチーを含む局（現状「目視では園田1チー」の域を出ない）。
- ダブロン（複数家和了）が実在するか、または存在しないことを確認できるサンプル、もしくは公式ルール条文の引用（Q2）。
- 対局区間内でカメラプリセットが切り替わる区間のフレーム（Q5の画角レジストリ較正用、2〜3プリセット分）。
- CONFIDENCE_SAMPLING_REPORT §9で目視確認済みの誤検出7件（選手引き画・壁・河の誤切出し）を、説明で終わらせず回帰用フィクスチャとして`tests/fixtures/`へ保存する。
- 較正に使っていない未見対局の短尺区間（TILE-001/RIVER-001の本番相当精度を測るため。現状の分類器較正は同一放送内に限られる）。

## 8. 現時点で正しく機能している部分（参考）

以下は設計文書と実装が高い水準で一致しており、今回の指摘の対象外である。手を入れる優先度は低い。

- `meld_inventory.py`（匿名所有者クラス、候補対、加槓置換、安定スナップショット化）
- `kan_evidence.py`（4枚組・既存ポン・直前打牌・嶺上ツモ・追加ドラの多信号統合）
- `tile_classifier.py`のraw較正データ隔離ガード
- `fact_check.py`のハッシュ固定・再照合による事後比較境界
- `turn_tracking.py`の手番状態機械

## 9. 本書に対する査読での訂正・追加指摘（2026-07-23）

本書自体を、ISSUE_TRACKER.mdとあわせてコード再走査で検証した。以下は「実装が悪い」ではなく「本書の記述を実装に照らして修正すべき」箇所である。検証方法は、本書中の具体的主張（行番号・grep結果・呼び出し有無）をgrep/Readで再確認する形で行った。

### 9.1 訂正が必要な記述

| 該当箇所 | 本書の記述 | 検証結果 | 推奨修正 |
|---|---|---|---|
| Q9 / §3重大度表 ARCH-007 | `ReviewImage.role`の`"before"`/`"after"`は「`src/`のどこからも生成されていない（grep 0件）」 | 誤り。`hand_recognition.py:465`の`role="context" if index == 1 else "before"`により`"before"`は実際に生成されている。生成箇所が0件なのは`"after"`のみ | 「`"before"`は`hand_recognition.py`で部分的に生成済みだが、`"after"`は生成箇所が存在しない」と訂正する。ARCH-007の「前・動作・後フレーム必須」への未達は、後フレーム側にのみ残る課題として記述し直す |
| §4 要判断保留 | `action_tracking.py`の`rank_removed_slots`/`predict_oriented_tile`は「パイプライン未配線のまま孤立している」 | 誤り。`predict_oriented_tile`は`river_tracking.py:386`から実際に呼び出されており、DISC-001（河検出）の実装パスに既に組み込まれている。孤立しているのは`rank_removed_slots`のみで、`tools/inspect_first_turn.py`（診断用スクリプト）とテストから参照されるのみ。`src/`のパイプライン本体からは未呼出 | 対象を`rank_removed_slots`のみに絞り、「`predict_oriented_tile`は`river_tracking.py`で使用中、`rank_removed_slots`は診断ツール専用で孤立」と訂正する |
| §0 文書情報 | 参照実装「46ファイル、約12,458行」、`tests/`「55ファイル」 | 行数(12,458)は`wc -l`で完全一致。一方`src/mleague_haihu_creator/*.py`は実測52ファイル、`tests/*.py`は実測56ファイル | ファイル数の集計基準（`__init__.py`等の除外有無）を明記するか、数値を52/56へ更新する |

### 9.2 ISSUE_TRACKER.md側の発見（本書は指摘していないが査読で判明）

ISSUE_TRACKER.md §2「課題数」の集計値と、§4〜§10で個別issueに付与された実際のステータスを突き合わせて再集計したところ、次の不一致が判明した。

| 集計軸 | §2表記載値 | 実測値（§4〜§10の47件を再集計） |
|---|---:|---:|
| `open` | 22 | 21 |
| `blocked` | 5 | 6 |

全課題数(47)、優先度別内訳(P0 31 / P1 10 / P2 6)、`review`(10)、`in_progress`(10)はいずれも実測と一致しており、`open`と`blocked`のみ1件ずつ食い違っている（合計47は変わらない）。いずれか1件のissueで`open`/`blocked`の集計を取り違えた可能性が高い。該当issueを特定し§2を修正することを推奨する。

### 9.3 再確認して正確だった主要な主張（参考）

- `resolve_subject()`の唯一の呼び出し元(`hand_recognition.py:540`)がネームプレート色のみを渡し、`legal_turn_players`/`hand_continuity_players`/`score_players`を渡していない点（Critical指摘）。
- `turnStartCount`/`discardCount`が`src/`に実装0件である点。
- `score_identity.score_player_candidates`の呼び出し元が0件である点。
- GATE-001相当の事前算術チェック（`assert_feasible_event_counts`等）が`src/`に存在しない点。
- `season_profile.py`の`SeasonProfile`に`broadcast`セクションが存在しない一方、DD 4.1のYAML例には`broadcast.roundOverlayRoi`等が明記されている点。
- BD第14章が「複数家和了」を九種九牌・四風連打等と同列の途中流局系リストに含めている点（ダブロン取扱いへの指摘は妥当）。
- テスト285件・実装約12,458行（`pytest --collect-only`・`wc -l`で再測し一致）。

### 9.4 追加の改善提案

1. ISSUE_TRACKER.md §2の集計値は手動保守されており、今回のようなドリフトが再発しうる。各セクションの表からステータス別件数を機械的に再計算し§2と突き合わせる簡単なチェック（スクリプトまたはpre-commit）の導入を推奨する。
2. 本書のコード上の主張は大半が正確だったが、2件は「呼び出し・生成が0件」という否定的主張が実際には部分的に真であった（`"before"`ロール、`predict_oriented_tile`）。今後の同種レビューでは、否定的主張ほど対象シンボルをモジュール単位で再度grepし、部分的な生成/呼び出しの見落としを防ぐことを推奨する。

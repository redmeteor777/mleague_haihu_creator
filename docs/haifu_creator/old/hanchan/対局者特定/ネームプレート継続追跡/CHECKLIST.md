# 手牌画面のネームプレートから対局中継続して人物を追跡できる

最終更新: 2026-08-02（実コード・既使用動画回帰確認済み）
対応課題: `ID-002`（依存: `ARCH-005`）

## 目的・完了条件

各クラスに実プレートcropが複数あり、未見フレームで混同行列を評価できる状態にする（ISSUE_TRACKER原文）。

## 実装（`src/mleague_haihu_creator/nameplate_clustering.py`）

3段構成になっている。

1. `cluster_nameplate_descriptors` — 決定論的なk-medoidsで、距離指標（`nameplate_classifier.descriptor_distance`）に基づき記述子集合を`class_count`（既定4）クラスへ分割する。medoidの初期選択・更新も決定論的（乱数なし）。
2. `cluster_event_nameplates` — 最初のイベント集合から4クラスのprototypeを生成する。各イベントは複数`sourceFrames`の記述子を中央値集約してから距離計算に使う（多フレーム集約）。クラスごとに観測された`nameplateColors`が2色以上混在していれば`colorConflict`を立て、1件でもあれば全体ステータスを`needs_more_evidence`にする（`inferred`を安易に返さない）。
3. `classify_event_nameplates_from_prototypes` — 確定済みのprototype（上記の出力）を固定し、以降のイベント集合をprototypeとの距離だけで分類する。prototype自体はこの関数内では更新されない（drift防止）。ステータスは常に`inferred`（`confirmed`を返す経路がそもそもない）。

いずれの関数も、best/second-best距離の`margin`を成果物へ残しており、閾値未満のmarginを事後的に「low margin」として弾ける形にしてある。

追加した学習経路:

1. `nameplate_training.py` — 自動人物対応成果物から時刻を離した正立化プレートを、試合内匿名4グループの`review_pending`へコピーする。自動結果を`accepted`へ入れない。
2. `nameplate_pair_classifier.py` — 複数試合のレビュー済み`accepted/plate_XX`から、同一グループをpositive、同じ試合の別グループをnegativeとして「同一プレート／別プレート」を学習する。40人固定クラスは作らない。
3. CLI `export-nameplate-training-candidates`、`train-nameplate-pair-model`を追加した。

## 現状

旧色主判定は物理画面を`2 / 17 / 17 / 0`へ誤分類したため廃止した。[BUG-006](../../../BUG_KNOWLEDGE_BASE.md#bug-006-傾いた物理ネームプレートを矩形cropのままocrしていた)修正として、年度profileの4点から物理プレート面を台形補正し、開局パネルで取得済みの4氏名だけを候補にOCRする。

既使用動画の68候補では、直接OCRが高宮17・竹内14を解決した。残る37候補の正立化プレートは16件／21件の2クラスとなり、補助色投票は南家13/16（81.25%）、西家21/21（100%）。75%以上かつ残り2氏名との一対一割当を満たしたため`inferred`として補完した。最終的な59候補は4実名へ割当済みで人物対応ゲートも成功したが、未使用動画の混同行列評価は未実施であり、精度達成とはしない。

## 小項目

- [x] 2025-26固定画角の物理プレート面を台形補正してOCR候補画像を生成する
- [x] 開局時に解決した4氏名だけを候補とし、score/marginを通ったOCR結果だけを人物確定に使う
- [x] OCR未解決時の色特徴を補助証拠へ限定し、色単独では人物確定しない
- [x] 同一動画で作成・評価したクラスタを診断専用とし、actor確定・ゴール判定に使用しない
- [ ] 初期グループ化イベント集合から`cluster_nameplate_descriptors`/`cluster_event_nameplates`でdeterministicな4クラスprototypeを生成する
- [ ] クラスごとの`colorConflict`診断を運用し、矛盾があれば`needs_more_evidence`のまま先へ進めない
- [ ] 確定したprototypeに対し、`classify_event_nameplates_from_prototypes`で残りのイベント集合をdriftなしで分類する
- [ ] `margin`（best/second-best距離差）の閾値運用を決め、低marginイベントを棄却またはレビューへ回す
- [ ] 完全未使用動画で混同行列を作成し評価する
- [x] 4席中1席でも観測0なら人物対応ゲートを閉じる
- [x] 物理プレートを台形補正して4氏名候補OCRを主判定にする
- [x] OCR不能分のみプレート画像分類し、色はクラス命名の補助投票に限定する
- [x] 試合内匿名グループの教師候補抽出を実装し、自動候補とレビュー済み教師を分離する
- [x] レビュー済み匿名グループから同一／別プレート分類器を学習する処理を実装する
- [ ] [40人固定分類を使わず同一・別プレートを学習する](./同一別プレート学習/TICKET.md)
- [ ] 複数試合の実データをレビューし、試合分離した検証データで同一／別判定精度を評価する

Codex実装確認後、各小項目の実運用値（実際に使われている`class_count`、margin閾値の有無等）を埋めてTICKET.md化する。

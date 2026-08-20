# 40人固定分類を使わず同一・別プレートを学習する

最終更新: 2026-08-02
対応課題: `ID-002`

## 目的

選手氏名を40クラスとして学習せず、任意の2枚が同一の物理ネームプレートかを判定する汎用モデルを作る。選手移籍、年度変更、スポンサー表示変更時に全クラスを作り直す依存を避ける。

## 教師データ

試合単位の匿名`plate_01`～`plate_04`を使用する。同一試合・同一グループの組をpositive、同一試合・別グループの組をnegativeとする。試合をまたぐ組は、同一人物が別意匠を使用する可能性があるため自動でnegativeにしない。

自動抽出は`review_pending`にだけコピーし、`accepted`へ自動投入しない。人が確認した`accepted`だけを学習入力にする。手動レビュー結果は学習用であり、自動精度またはゴール判定には使わない。

## 実装

- `src/mleague_haihu_creator/nameplate_training.py`
- CLI `export-nameplate-training-candidates`
- `src/mleague_haihu_creator/nameplate_pair_classifier.py`
- CLI `train-nameplate-pair-model`

## 現状

既使用動画の人物対応成果物から、5秒以上離した59枚を匿名4グループ`16 / 15 / 16 / 12`として`review_pending`へコピーした。`accepted`は空であり、モデルの実データ学習はまだ行っていない。

## 完了条件

- 複数試合のレビュー済み4グループがある。
- 試合単位で学習・検証・テストを分離する。
- 未見試合でsame/differentのprecision、recall、棄却率を報告する。
- 学習済みモデルを試合内クラスタリングへ接続し、固定閾値で4人を分離する。

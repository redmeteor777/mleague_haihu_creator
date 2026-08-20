# 下部パネルから4席の氏名をOCRで取得する

最終更新: 2026-07-31
対応課題: `ID-003`（親: [../CHECKLIST.md](../CHECKLIST.md)）

## 仕様

- 年度別ROI（`season_profile.py`）で4席分の氏名領域を個別に切り出す。
- `participant_panel.build_single_ocr_patch`で席ごとに拡大・正規化した独立画像を生成する。1枚のシートへ4席をまとめて並べない（初回実装はまとめて並べたため、西家の氏名が`仲田花奈 / 中田花奈 / 欠落 / ノイズ`へ分散する不具合があった）。
- `windows_ocr.ps1`経由でWindows標準日本語OCRを呼び出す（`participant_panel.windows_ocr`）。
- 複数フレームでOCRし、`_consensus` / `_normalize_player_name`で多数決を取って1氏名へ確定する。

## 完了条件

未見動画で4席の氏名が手動補正なしで一意に確定する（多数決の合意数を含めて成果物へ保持する）。

## 現状

既使用動画で4/4席が解決（合意5/5, 4/5, 3/5, 5/5）。西家は初回のシート方式で失敗し、席別独立画像へ変更後に解決した。

## 課題・残課題

- 完全未使用動画での評価が未実施。
- 姓名の文字数・フォントサイズが大きく異なる選手、または半透明表示背景での認識精度が未評価。
- OCR合意数が低い場合（例: 3/5）の追加フレーム取得または再走査条件が未定義。

## 関連ファイル

- `src/mleague_haihu_creator/participant_panel.py`（`build_panel_ocr_sheet`, `build_single_ocr_patch`, `windows_ocr`, `read_panel_frame`, `_consensus`, `_normalize_player_name`）
- `tests/test_participant_panel.py`
- [BUG-003](../../../../BUG_KNOWLEDGE_BASE.md#bug-003-4つの座席枠を4選手取得済みと誤認した)

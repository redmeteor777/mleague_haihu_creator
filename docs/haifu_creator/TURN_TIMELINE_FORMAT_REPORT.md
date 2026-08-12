# 東1局 牌種未確定手番形式の検証

最終更新: 2026-07-25

## 結論

東1局の選手別河状態56件、副露4件および終局ツモ1件から、牌種未確定の57手番を生成した。

各手番は次を保持する。

- 全体時系列の`turnIndex`
- `actor`と選手内の`playerTurnIndex`
- 開始種別`draw / chi / pon / daiminkan`
- 副露時の`target`
- 終了種別`discard / tsumo`
- 牌種未確定値`tile=null, tileStatus=unclassified`
- 河状態、副露イベントおよび確認画像への参照
- actorの規則導出、河人物照合、副露caller照合を分離した`actorResolution`

同じ成果物に、rawの各選手の`drawsAndCalls`と`discardsAndDeclarations`へ1対1対応する選手別投影を保持する。牌種が未確定なので、この段階の成果物自体は互換rawではない。

## 東1局の結果

| 項目 | 映像側手番骨格 | 参照raw | 一致 |
|---|---:|---:|---|
| 全手番 | 57 | 57 | yes |
| 全打牌 | 56 | 56 | yes |
| 選手別手番 | 16 / 16 / 13 / 12 | 16 / 16 / 13 / 12 | yes |
| 選手別打牌 | 16 / 16 / 12 / 12 | 16 / 16 / 12 / 12 | yes |
| ポン | 3 | 3 | yes |
| チー | 1 | 1 | yes |
| 時系列`actor/startKind/endKind` | 57件 | 57件 | 57/57 |

副露開始は次の手番に入った。

| turnIndex | actor | start | target | end |
|---:|---|---|---|---|
| 14 | 石井一馬 | pon | 下石戟 | discard |
| 20 | 石井一馬 | pon | 下石戟 | discard |
| 26 | 石井一馬 | pon | 下石戟 | discard |
| 44 | 園田賢 | chi | 下石戟 | discard |
| 56 | 園田賢 | draw | — | tsumo |

## データ分離

生成CLIと評価CLIを分離した。

```text
build-turn-timeline
  -> 映像成果物だけから牌種未確定手番を生成

compare-turn-timeline
  -> 固定した手番成果物を参照rawと事後比較
```

初回比較ではチー開始が2手番後ろにあり、55/57一致だった。映像を再査読すると、旧候補は既存チー面子の再表示を新規公開と誤認していた。正しい下石打牌、園田の面子公開、園田打牌を370～378秒の30fps映像から取り直し、再比較で57/57になった。

ただし、再査読窓の選択には事後raw差分を使った。このため本結果は、手番形式と状態遷移がrawへ正しく写像できることの検証には使うが、未見動画に対する認識精度には数えない。成果物にも`productionAccuracyEligible=false`を記録した。

## 成果物

- [映像側手番骨格](../../tmp/full_sample/turn_timeline/east1_turn_timeline_video_only.json)
- [raw構造比較](../../tmp/full_sample/turn_timeline/east1_turn_timeline_reference_evaluation.json)
- [訂正後チー証拠](../../tmp/full_sample/pon_fine_scan/east1_chi_sequence_video_only.json)
- [チー細走査報告](./CHI_FINE_SCAN_REPORT.md)

## 次段

手番形式は固定できたため、以後は同じ57行を維持したまま次を埋める。

1. 通常ツモ開始と人物の自動同定精度
2. `start.tile`のツモ牌または取得牌
3. 副露の消費牌と横向き取得牌
4. `end.tile`の打牌
5. 配牌13枚、リーチ宣言、ツモ切り属性

牌種が揃った後、既存の状態検証器を通し、最後に互換rawへエンコードする。

## 追補: 人物根拠と牌候補

actorは各checkpointの人物ラベルをそのままコピーせず、親・通常順・副露割込みから導出し、checkpoint人物と一致しない場合は停止する。東1局は57/57件を規則から一意に導けるが、河状態統合と副露証拠が目視レビュー済みなので全件`inferred（補完あり）`であり、完全自動件数は0件である。

また、既存の親第一手観測を明示bindingでturn 0へ接続した。

- 第一ツモ: `46 / 31 / 29 / 21 / 22`の5候補、`needs_review`のため未選択
- 第一打: `43 / 44 / 11`の3候補、映像観測側が`confirmed`のため`43`を選択

[牌候補接続後の手番成果物](../../tmp/full_sample/turn_timeline/east1_turn_timeline_with_candidates.json)に保持している。

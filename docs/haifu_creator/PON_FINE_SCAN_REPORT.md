# 東1局 ポン区間細走査

最終更新: 2026-07-25

## 結論

東1局に存在する石井一馬のポン3件を30fpsで細走査した。3件すべてで次の並びを映像から直接確認できた。

```text
下石戟の打牌前
  -> 下石戟の打牌設置動作
  -> 打牌後
  -> 石井一馬の副露公開動作
  -> 石井一馬の打牌設置動作
  -> 打牌後
```

したがって、この3件については鳴かれて河から除かれる対象打牌も取りこぼしていない。横向き副露牌からの遡及復元は直接観測が欠けた場合の補完および直接観測との相互検証に使用できる。

| イベント | 下石の打牌動作 | 石井の副露公開 | 石井の打牌動作 | 判定 |
|---|---:|---:|---:|---|
| `east1-pon-001` | 242.233秒 | 243.567秒 | 245.900秒 | 全区間あり |
| `east1-pon-002` | 260.900秒 | 262.233秒 | 265.733秒 | 全区間あり |
| `east1-pon-003` | 283.567秒 | 284.900秒 | 287.233秒 | 全区間あり |

時刻は30fps固定抽出のnominal gridであり、最大約0.0167秒のサンプリング不確実性を持つ。牌種分類はまだ実施していない。

## 証拠

- [3件のbefore/action/after一覧](../../tmp/full_sample/pon_fine_scan/pon_sequences_30fps.jpg)
- [イベントJSON](../../tmp/full_sample/pon_fine_scan/east1_pon_sequences_video_only.json)
- [1件目6fps一覧・前半](../../tmp/full_sample/pon_fine_scan/pon1/annotated_1.jpg)
- [1件目6fps一覧・後半](../../tmp/full_sample/pon_fine_scan/pon1/annotated_2.jpg)
- [2件目6fps一覧・前半](../../tmp/full_sample/pon_fine_scan/pon2/annotated_1.jpg)
- [2件目6fps一覧・後半](../../tmp/full_sample/pon_fine_scan/pon2/annotated_2.jpg)
- [3件目6fps一覧・前半](../../tmp/full_sample/pon_fine_scan/pon3/annotated_1.jpg)
- [3件目6fps一覧・後半](../../tmp/full_sample/pon_fine_scan/pon3/annotated_2.jpg)

## 確認できた設計判断

- 河状態の更新から見つけた`下石 -> 石井`の通常順外遷移3件は、実際のポン3件だった。
- 副露開始は通常ツモと異なり、手牌から対子を出して公開面子を作る長い動作として観測できる。
- Mリーグの「副露を晒してから打牌」の順序を、3件すべてで映像上確認できた。
- `targetDiscardAt < callExposureAt < callerDiscardAt`が3件すべてで成立する。
- 安定河状態だけでなく、打牌設置動作を併用すれば鳴かれて消える牌を直接イベントとして残せる。

## 次の作業

1. 同じ方式で園田賢のチー1件を細走査する。
2. 4副露について、横向き牌位置から取得元を自動分類する。
3. 対象打牌、副露面子、caller打牌の牌patchを切り出して牌種分類へ渡す。
4. 残りの通常打牌についてもbefore/action/afterを自動抽出する。

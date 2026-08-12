# レビュー結果: BD/DD_video_haifu_generation.md

## 1. レビュー対象と方法

| 項目 | 内容 |
|---|---|
| 対象 | [../BD_video_haifu_generation.md](../BD_video_haifu_generation.md)、[../DD_video_haifu_generation.md](../DD_video_haifu_generation.md) |
| 実施日 | 2026-07-17 |
| 観点 | 文書内の一貫性、BD/DD間の整合性、実装（`src/mleague_haihu_creator/`）との整合性、他の設計文書（`docs/detailed_design.md`、`docs/raw_log_spec.md`）との整合性 |
| 方法 | 両文書の全文精読に加え、`src/mleague_haihu_creator/`配下の全モジュール、`cli.py`のサブコマンド定義、`season_profile.py`、`scene_scan.py`等の実装コードを突き合わせて確認した |

以下、重要度が高い順に記載する。

## 2. 【高】新旧2つの詳細設計書が並存し、どちらが正か判別できない

- `docs/detailed_design.md`（旧）と`docs/haifu_creator/DD_video_haifu_generation.md`（新、対象実装として`src/mleague_haihu_creator/`を明記）は、同一の実装対象を指しているにもかかわらず、パッケージ構成がまったく異なる。
  - 旧: `src/mleague_haihu_creator/{cli.py, config.py, domain/, metadata/, video/, vision/, tracking/, rules/, output/, storage/}`というサブパッケージ構成（旧DD §5）
  - 新: `video.py, schedule.py, season_profile.py, identity.py, scene_scan.py, ...`というフラットなモジュール構成（新DD §3）
  - 実際のコード（`src/mleague_haihu_creator/*.py`、25ファイル）はフラット構成であり、新DDと一致する。旧DDの構成は採用されていない。
- `SeasonProfile`のYAML例も両者で食い違う。旧DD §6は`date_match_roi/round_roi/lower_third_roi`（snake_case）、新DD §4.1は`roundOverlayRoi/handSearchRoi/nameplateRoi/localScoreRoi/resultRoi`（camelCase）で、キー名・項目数とも別物。
- `README.md:55`と`docs/raw_log_spec.md:36`はいずれも旧`docs/detailed_design.md`のみにリンクしており、新しい`docs/haifu_creator/`配下のBD/DDへの導線がない。逆に新BD/DDからも旧文書への言及（廃止宣言や参照）は一切ない。
- このままでは、実装者・レビュアーがどちらを正として読むべきか判断できず、今後さらに2文書が食い違ったまま更新され続けるリスクがある。

**推奨**: 旧`docs/detailed_design.md`を廃止（アーカイブ移動 or 先頭に「本書は`docs/haifu_creator/BD_DD_video_haifu_generation.md`へ移行済み」と明記）し、`README.md`と`docs/raw_log_spec.md`のリンク先を新文書へ張り替える。旧文書にしか定義がない情報（§3で後述するsceneClass列挙値など）は、廃止前に新DDへ移植する。

## 3. 【中】DD §3 パッケージ構成表が実装中の主要モジュールを網羅していない

DD §3（L23-48）は「現在の実装を次の責務として扱う」としているが、実際の`src/mleague_haihu_creator/`にある25ファイルのうち7つが表に記載されていない。

| 未記載モジュール | 実装内容（コード確認済み） | 指摘 |
|---|---|---|
| `domain.py` | `ScheduleCard`等、`cli.py`/`identity.py`/`schedule.py`が共有する中核データクラス | 複数モジュールが依存する最も基礎的な部分が未記載 |
| `teams.py` | チーム名の表記ゆれ正規化 | 下記参照。対局識別に直結する重要ロジックだが設計章にも記述がない |
| `action_tracking.py` | 牌候補と物理牌枚数の二部マッチング（`maximum_candidate_matching`等） | 手牌連続性・副露差分（BD §11-12、DD §13）を支える中核ロジックだが、どのモジュールが担うか本文から読み取れない |
| `nameplate.py` | ネームプレートの色矩形候補検出 | `nameplate_classifier.py`（4クラス分類）とは別モジュールだが、表には`nameplate_classifier.py`のみ記載 |
| `evaluation.py` | 候補と正解の多重集合一致率計算等 | DD §29.3の指標算出やDD §26の事後比較に relate するが未記載 |
| `errors.py` / `cli.py` | 例外階層 / CLIエントリポイント | 軽微だが、CLI章（DD §27）とcli.pyの対応が文書上明示されていない |

特に**`teams.py`の欠落**は内容面でも問題がある。旧`docs/detailed_design.md` §7.3には`TEAM RAIDEN / 雷電`のようなチーム名表記ゆれの正規化辞書について明記されているが、新BD §8（対局識別）・新DD §7（対局識別と採番）にはこの観点が一切登場しない。しかし実装（`teams.py`）は既に存在し使われている。対局識別（採番）は出力ゲート項目1（BD §19）に直結する重要機能であり、正規化の方針（辞書の管理方法、未知表記の扱い等）が新しい設計文書に説明されていないのは設計文書としての抜けと言える。

**推奨**: DD §3の表に上記7モジュールを追加する。特に`teams.py`についてはBD §8/DD §7へチーム名正規化の方針を1節追加する。

## 4. 【中】Observationモデルの`sceneClass`列挙値がdocs/haifu_creator内で定義されていない

- DD §9（Observationモデル、L206-232）は`"sceneClass": "hand_closeup"`という値を例示するが、`docs/haifu_creator/`内のどこにも`sceneClass`の許容値一覧（enum）が定義されていない。
- BD §9（L131-146）は「卓全体」「手牌クローズアップ」「スコアボード」等、日本語の分類名を列挙しているが、これがそのままDDのenum文字列（`hand_closeup`等）にどう対応するのか、対応表が存在しない。
- この列挙値の唯一の定義は旧`docs/detailed_design.md` §9（`table_overview / hand_closeup / scoreboard / round_result / match_result / commentary / replay / commercial / unknown`の9クラス表）にある。2.の通り新文書には旧文書への参照がなく、かつ`scene_scan.py`の実装を確認したところ、この分類自体がまだコード化されていない（`hand_closeup`等の文字列はコード中に一つも存在しない）。つまり現時点でこの列挙値は「旧文書にのみ存在する仕様」であり、2.の推奨に従って旧文書を廃止すると仕様が失われる。

**推奨**: DD側（例えば§9の直前）に`sceneClass`の正式な列挙値表を追加する。旧文書の該当表をそのまま移植すればよい。

## 5. 【低〜中】ビーム探索候補のスコアフィールドの符号規則が未定義

- DD §16.2 TransitionProposal（L423-436）は`"cost": 0.3`というフィールドを持つ。
- 一方、DD §17 GameState（L440-459）の`hypothesisScore`、および§18.2 スコア式（L477-491）は「対数確率の合計から各種ペナルティを引く」＝**大きいほど良い**スコアとして定義されている。
- `cost`という語は一般に「小さいほど良い」（距離・ペナルティ的な）量を指すことが多く、`score`/`hypothesisScore`とは符号の向きが逆の可能性がある。本文には、個々の`TransitionProposal.cost`が累積`hypothesisScore`へどう合成されるか（単純加算か、符号反転が必要か）についての説明がなく、実装時に符号を取り違えるリスクがある。

**推奨**: `cost`の定義（`hypothesisScore`との関係式・符号）を明記するか、フィールド名を`score`または`logProbability`など§18.2のスコア系用語に統一する。

## 6. 【低】gameId仕様の確度表現がBDと他文書で揺れている

- BD §8.1（L119）は「推奨`gameId`は次とする」と“推奨”という語を使い、まだ確定していないニュアンスで記述している。
- 一方、DD §7.1やraw_log_spec.md §2（L21-25）は同一フォーマットを断定的に（ヘッジなしで）提示している。
- 同じ仕様に対する確度レベルの表現が文書間で不統一であり、読者が「これは確定仕様か、まだ検討中の案か」を誤解しうる。

**推奨**: BD側も断定表現に揃えるか、意図的に初期案であることを明示した上でDD/raw_log_specにもその旨を反映する。

## 7. 【情報】BD §20とDD §31の未解決事項リストがほぼ重複している

- ネームプレート初期ラベリング、skippedTurn探索上限、ビーム幅、河ROI較正、リプレイ判定、カン確定順序、confirmed/inferred閾値など、BD §20「レビュー時の主要論点」（L293-304）とDD §31「現時点の未解決事項」（L745-756）でほぼ同じ論点が重複して列挙されている。
- BDは基本設計レベルの論点、DDは実装レベルの詳細という切り分けを意図しているように読めるが、その役割分担が本文に明示されておらず、片方だけ更新されるともう片方が古いまま残るリスクがある。

**推奨**: 各論点はどちらか一方の文書だけに置き、他方からは相互参照（リンク）する形に整理する。

## 8. 確認した結果、問題がなかった点（参考）

- DD §4.2（L73-87）の`nameplateMinimumAgreement: 0.6667`、`nameplateMinimumMargin: 0.08`は、§10.3（L263）の「一致率2/3以上かつ距離マージン0.08以上」と数値が一致しており、設定値と本文説明の間に矛盾はなかった。
- DD §12.2の手牌枚数式（`13 - 3m` / `14 - 3m`）と、対応する`1/2, 4/5, 7/8, 10/11, 13/14`枚という記述は計算上正しく整合していた。
- DD §24.3「raw検証」が`raw_log_spec.md`第12章を参照している点は、実際の章番号（§12 生成時の必須検証）と一致しており正しい。
- CLI（DD §27, L644-660）の`mleague-haihu observe-round ...`は、実装済みの`cli.py`のサブコマンド名（`observe-round`）と一致していた（現時点で実装済みなのは`schedule fetch` / `probe` / `scan` / `observe-round` / `identify`の5系統で、DD §27記載のうち`recognize`以降は未実装だが、これはDD §30「実装順序」のPhase 1-2段階に相当し矛盾ではない）。

## 9. その他の軽微な指摘

- BD §6のASCII構成図で、「対局識別」からの矢印が「状態仮説探索」へ向かう分岐と、下側で「映像のみイベント列」の合流点へ再度接続する分岐の2箇所へ出ているように見え、対局識別の出力が最終的にどの経路で`raw/evidence出力`に渡るのか（状態仮説探索を経由するのか、直接合流するのか）が図だけでは一意に読み取りにくい。文章側（§7 処理ステージ表）と合わせて読めば意味は取れるが、図単体の精度を上げる余地がある。

## 10. まとめ

BD/DD単体の技術的な設計（観測と推定の分離、複数候補保持、ハード制約による枝刈り、confirmed/inferred/needs_reviewの3段階確度、状態機械等）は一貫しており、麻雀ルールとの整合性チェックも精読した範囲で誤りは見つからなかった。主な改善余地は「文書自体の設計」ではなく、**旧設計文書との関係整理**と**実装済みモジュールとの対応表の網羅性**にある。優先度としては、2.（新旧文書の整理）と4.（sceneClass列挙値の所在確保）を先に対応することを勧める。この2点を放置すると、2.で旧文書を将来削除した際に4.の情報が失われる、という順序依存のリスクがある。

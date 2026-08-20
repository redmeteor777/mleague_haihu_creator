# 放送動画牌譜生成機能 詳細設計

## 1. 文書情報

| 項目 | 内容 |
|---|---|
| 機能名 | 放送動画牌譜生成（`video_haifu_generation`） |
| 文書種別 | 詳細設計（DD） |
| 基本設計 | [BD_video_haifu_generation.md](./BD_video_haifu_generation.md) |
| raw出力仕様 | [../raw_log_spec.md](../raw_log_spec.md) |
| 対象実装 | `src/mleague_haihu_creator/` |

## 2. 設計原則

1. 画像認識結果を確定イベントとして直接保存しない。
2. 牌種、選手および行動の上位候補を保持する。
3. 画像スコアと麻雀上の合法性を分離する。
4. ハード制約違反の仮説は画像スコアに関係なく除外する。
5. raw、公式結果および評価用正解データを生成入力へ混入させない。
6. すべての判断から元動画のPTS、フレームおよびROIへ遡れるようにする。
7. 2025-26固有の座標、HTMLおよび画面特徴をシーズンプロファイルへ隔離する。

## 3. パッケージ構成

現在の実装を次の責務として扱う。将来、サブパッケージへ分割しても責務境界を維持する。

| モジュール | 責務 |
|---|---|
| `__main__.py` | CLIブートストラップ |
| `cli.py` | コマンド定義とステージのオーケストレーション |
| `domain.py` | `VideoSource`、`ScheduleCard`、`GameIdentity`等の共有モデル |
| `errors.py` | 入力、予定、識別および動画処理の例外階層 |
| `video.py` | 動画プローブ、SHA-256 |
| `schedule.py` | 公式予定取得・解析 |
| `teams.py` | チーム別名辞書と正規名へのフェイルクローズな変換 |
| `season_profile.py` | シーズン固有設定 |
| `identity.py` | 対局識別、gameId生成 |
| `scene_scan.py` | キーフレーム走査、場面・局候補 |
| `hand_vision.py` | 手牌列の粗検出 |
| `tile_faces.py` | 手牌幾何補正、牌分割 |
| `tile_classifier.py` | 牌種候補分類 |
| `hand_recognition.py` | 複数フレームの牌候補統合、可変手牌枚数仮説、正規化観測生成 |
| `action_tracking.py` | 牌スロット差分と向きを考慮した打牌候補分類 |
| `dora_overlay.py` | 2025-26左上表示の追加ドラ枠を連続フレームから検出 |
| `meld_overlay.py` | 2025-26右下の赤枠副露小窓を検出し、牌種確認用ROIを生成 |
| `meld_inventory.py` | 局全体の面子スナップショットを安定化し、新規副露・加槓更新と細走査区間を生成 |
| `meld_content.py` | 右下小窓の斜め表示を正立化し、面子牌分類用の代表画像を生成 |
| `kan_evidence.py` | 4枚組、既存ポン、直前打牌、嶺上ツモ、追加ドラを統合した槓種解決 |
| `nameplate.py` | ネームプレート色領域の粗候補抽出。人物確定には使用しない |
| `nameplate_classifier.py` | 対局内4クラスのネームプレート分類 |
| `score_identity.py` | 点棒表示と選手候補の対応 |
| `round_observation.py` | 局内の手牌カット索引 |
| `hand_continuity.py` | 手牌多重集合の合法遷移判定 |
| `river_tracking.py` | 河の持続変化候補 |
| `subject_tracking.py` | 選手候補制約の統合 |
| `turn_tracking.py` | 通常手番・副露・カンの手番状態機械 |
| `turn_timeline.py` | 河状態・副露順序から未知牌付き手番列を生成し、rawの選手別配列形へ投影・事後比較 |
| `liability.py` | 大三元・大四喜・四槓子のパオ責任者候補追跡 |
| `round_state.py` | チョンボ再競技を含む局試行・結果・罰則状態 |
| `attempt_boundary.py` | 同一局の状態初期化・牌背色切替・裁定証跡による再競技境界判定 |
| `state_reconstruction.py` | 観測からイベント遷移候補を生成 |
| `beam_search.py` | 複数状態仮説の展開、スコアリング、枝刈り、探索予算管理 |
| `reconstruction_pipeline.py` | 正規化観測manifestの局別ビーム探索、結果解決、レビュー成果物生成 |
| `manifest_assembly.py` | 4人の配牌shot割当と局別認識成果物の再構築manifest化 |
| `result_observation.py` | 局結果・点棒候補の相互検算、確度判定、局試行への接続 |
| `raw_encoding.py` | 確定イベント列からmleague_analyzer互換17要素payloadへの変換 |
| `game_export.py` | 半荘raw、チョンボ試行sidecar、レビュー出力ゲート |
| `export_pipeline.py` | 検証済み再構築成果物と対局specからの確定raw出力接続 |
| `validation.py` | 再構築イベント再生、物理牌・手番・副露・結果の独立検証 |
| `review.py` | レビュー項目モデル |
| `artifacts.py` | 中間成果物の読み書き |
| `evaluation.py` | 映像のみ成果物を固定した後の多重集合・候補一致評価 |

今後追加する主な責務は、ビーム探索、局結果認識、rawエンコードおよびステージキャッシュである。

## 4. 設定

### 4.1 SeasonProfile

```yaml
season: 2025-26
seriesIds:
  regular: S022
  semifinal: S023
  final: S024
schedule:
  urlTemplate: "https://m-league.jp/games/?mly={year}&mlm={month}#schedule"
  targetPattern: "^key(?P<date>[0-9]{8})-(?P<ordinal>[0-9]+)$"
broadcast:
  roundOverlayRoi: [0.02, 0.03, 0.24, 0.13]
  handSearchRoi: [0.05, 0.25, 0.95, 0.86]
  nameplateRoi: [0.58, 0.42, 0.91, 0.66]
  localScoreRoi: null
  resultRoi: null
rules:
  competition: m_league_main
  ruleProfile: m_league_2025_26
  allowAbortiveDraw: false
  maximumKansPerRound: 4
  allowTobiEnd: false
```

座標はフレーム幅・高さに対する正規化値とする。未較正ROIは`null`とし、自動認識へ使用しない。

### 4.2 ReconstructionConfig

```yaml
detailedScanFps: 8
handShotScanFps: 2
minimumStableFrames: 2
maximumTileCandidates: 3
maximumSubjectCandidates: 4
beamWidth: 64
maximumSkippedTurns: 2
maximumExpandedHypothesesPerObservation: 4096
maximumReconstructionSecondsPerRound: 300
confirmedFrameAgreement: 0.8
inferredScoreMargin: 0.15
nameplateMinimumAgreement: 0.6667
nameplateMinimumMargin: 0.08
```

閾値と探索上限は設定ファイルと成果物へ保存し、コードへ埋め込まない。上記は初期値であり、評価結果に基づき決定する。探索上限は環境差を監査できるよう、到達有無と実際の展開数・処理時間も保存する。

## 5. 中間成果物

```text
work/{videoSha256Prefix}/
  source.json
  config.snapshot.yaml
  identity.json
  participants.json
  scenes.json
  observations.jsonl
  reconstructed.json
  validation.json
  review_queue.json
  fact_check.json
  frames/
  crops/
  exports/
    candidate.json
```

共通ヘッダーは次とする。

```json
{
  "schemaVersion": 1,
  "artifactType": "round_observations",
  "producerVersion": "0.1.0",
  "createdAt": "2026-07-17T00:00:00+09:00",
  "inputHashes": {},
  "configHash": "...",
  "modelVersions": {}
}
```

## 6. 動画登録

### 6.1 VideoSource

```json
{
  "path": "input/game.mp4",
  "sha256": "...",
  "sizeBytes": 123456789,
  "durationSeconds": 4512.4,
  "width": 1920,
  "height": 1080,
  "frameRate": 59.94,
  "frameRateRaw": "60000/1001",
  "timeBase": "1/90000",
  "codecName": "h264",
  "formatName": "mov,mp4,m4a,3gp,3g2,mj2"
}
```

可変フレームレートを許可する。イベント時刻の正はフレーム番号ではなくPTSとする。

## 7. 対局識別

### 7.1 ScheduleCard

```json
{
  "sourceKey": "key20250925-7",
  "date": "2025-09-25",
  "ordinal": 7,
  "teams": ["...", "...", "...", "..."],
  "sourceUrl": "...",
  "fetchedAt": "..."
}
```

公式予定取得時は結果欄を採番入力へ使用しない。抽出後、キー内日付、表示日付、異なる4チーム、キー重複および`(date, teamSet)`一意性を検証する。

### 7.2 GameIdentity

```json
{
  "gameId": "ML_S022_20250925_07_01",
  "season": "2025-26",
  "series": "regular",
  "seriesId": "S022",
  "date": "2025-09-25",
  "scheduleOrdinal": 7,
  "matchNumber": 1,
  "teams": ["EARTH JETS", "赤坂ドリブンズ", "KONAMI麻雀格闘倶楽部", "TEAM RAIDEN / 雷電"],
  "scheduleSourceKey": "key20250925-7",
  "scheduleSourceUrl": "https://m-league.jp/games/?mly=2025&mlm=9#schedule",
  "scheduleFetchedAt": "2025-09-01T09:00:00+09:00"
}
```

日付、試合番号およびチーム集合から候補が1つになる場合だけ確定する。牌背色は対局識別へ使用しない。

### 7.3 チーム名の正規化

`teams.py`の別名辞書はシーズンごとに版管理し、予定画面・放送画面の表記をrawで使用する正規チーム名へ変換する。完全一致または登録済み別名だけを許可し、未知名、1つの別名が複数チームへ対応する状態、および同一カード内の正規名重複は`ScheduleFormatError`として停止する。

### 7.4 出場選手と座席の解決

対局識別で確定するのは参加チーム集合までであり、rawの`players[]`に必要な実名、チームおよび座席順は`ParticipantIdentity`として別に解決する。

```json
{
  "players": [
    {"seat": 0, "visualClass": "np-2", "name": "選手A", "team": "チームA", "status": "confirmed"},
    {"seat": 1, "visualClass": "np-0", "name": "選手B", "team": "チームB", "status": "confirmed"},
    {"seat": 2, "visualClass": "np-3", "name": "選手C", "team": "チームC", "status": "confirmed"},
    {"seat": 3, "visualClass": "np-1", "name": "選手D", "team": "チームD", "status": "confirmed"}
  ],
  "evidenceRefs": ["obs-opening-lineup-001"],
  "status": "confirmed"
}
```

候補情報の優先順位は、放送内の出場選手・席順表示、手牌と同時に映る下段選手表示またはネームプレート、事前取得可能な公式ラインアップ、親位置と通常ツモ順・手牌連続性・点棒表示の順とする。ネームプレート4クラスは対局内人物の追跡キーであり、それ単独では実名を与えない。

2025-26放送の東1局開始画面では、下部4選手パネルを左から`seat=0（東家）`、`seat=1（南家）`、`seat=2（西家）`、`seat=3（北家）`として取得する。各slotには選手名、チーム名、表示点、パネルpatchおよび根拠フレームを保持する。複数フレームで同じ4分割配置が観測された場合に席順を確定し、OCRまたは公式ラインアップとの照合が未完了なら実名だけを未確定のまま残す。

この取得は打牌・手元カメラ接続より前の独立ゲートとする。`extract-opening-participants`は年度profileで定義した4席それぞれのチーム名、選手名、点数ROIを分離拡大し、Windows標準日本語OCRを複数フレームへ適用する。

- チーム名は全正規チームまたは事前に与えた4参加チームとの文字列類似度を計算し、4席で重複しない最大スコア割当を採用する。
- 選手名は席ごとの独立画像としてOCRする。4席を同じOCR画像へ並べると類似漢字が相互干渉した実例があるため、氏名認識を一括シートだけで確定しない。
- 点数は数字列を複数フレーム投票で統合する。開局時の25,000点を認識結果へ強制代入しない。
- 各席で規定フレーム数、氏名多数決、チームスコア、点数多数決を満たし、4氏名・4チームが一意な場合だけ`gatePassed=true`とする。
- 1席でも未解決なら、理由とOCR生値を保持して停止する。打牌候補との連結で人物同定を補完しない。
- 公式結果ページ、rawまたは人による読み取り結果を生成入力に使用しない。

```json
{
  "source": "opening_lower_player_panels",
  "players": [
    {"seat": 0, "panelIndex": 0, "team": "チームA", "player": "選手A", "points": 25000, "status": "resolved"},
    {"seat": 1, "panelIndex": 1, "team": "チームB", "player": "選手B", "points": 25000, "status": "resolved"},
    {"seat": 2, "panelIndex": 2, "team": "チームC", "player": "選手C", "points": 25000, "status": "resolved"},
    {"seat": 3, "panelIndex": 3, "team": "チームD", "player": "選手D", "points": 25000, "status": "resolved"}
  ],
  "gatePassed": true,
  "manualLabelsUsed": false
}
```

`visualClass → seat`は、下部パネルのチーム色・ロゴ・氏名と手牌画面の物理ネームプレートを照合して解決する。最初の4打牌候補を4席へ順番に割り当てる方式は使用しない。最初の4候補には1巡目のポン・カンによる割込み、打牌候補の欠落、場面分類の欠落が入り得るためである。

公式結果ページの順位、最終点および局結果は、映像のみ成果物の固定前には使用しない。4席すべてが異なる実名と正規チームへ一意に対応しない限り`ParticipantIdentity.status`を`confirmed`にせず、raw出力ゲートを閉じる。

## 8. フレーム走査

場面分類は、実装済みの粗分類と状態復元で使う詳細分類を分離する。

```text
ScanSceneClass = table | cutaway | non_match | unknown
SceneClass = table_overview | hand_closeup | scoreboard | round_result
             | match_result | commentary | replay | commercial | unknown
```

`scene_scan.py`はまず`ScanSceneClass`を出力し、詳細分類器が`SceneClass`候補へ変換する。粗分類の`table`を`hand_closeup`として扱わない。`Observation.sceneClassCandidates`は候補とスコアを保持し、確定前に単一値へ潰さない。

局表示があり、下部4選手パネルが検出されたフレームは対局映像である。ただし下部パネルは卓全体画面にも表示されるため、それ単独で`hand_closeup`へ確定しない。卓緑色率、物理ネームプレート領域および手牌幾何と組み合わせる。2026-07-30凍結動画では小林剛選手の初打牌区間を緑色率だけで`cutaway`へ誤分類したため、下部パネルと物理ネームプレートを粗分類の補助証拠へ追加する。

### 8.1 粗走査

FFmpegのキーフレーム抽出を使用し、動画全体の画面クラスと局表示署名を索引化する。

### 8.2 境界走査

局表示署名の変化前後を1〜2fpsで再走査する。連荘では局名が変わらないため、本場表示を別署名として扱う。

### 8.3 行動走査

対局区間だけを初期値8fpsで取得する。同一画面の連続フレームから、手の遮蔽が少なく、牌矩形数と幾何が安定したフレームを選ぶ。

### 8.4 カット境界

以下のいずれかで手牌カットを分割する。

- 検出なし期間が設定フレーム数を超える
- 低解像度HSV署名の距離が閾値を超える
- 高信頼のネームプレート4クラスが変化する
- 場面クラスが手牌クローズアップ以外へ変わる

色だけの変化は補助境界とし、最終的には4クラス分類と画像署名を使用する。

## 9. Observationモデル

```json
{
  "observationId": "obs-1z1-000123",
  "timestampSeconds": 331.25,
  "framePts": 29812500,
  "sceneClassCandidates": [
    {"value": "hand_closeup", "score": 0.91},
    {"value": "table_overview", "score": 0.07}
  ],
  "subjectCandidates": [
    {"player": 2, "score": 0.72},
    {"player": 0, "score": 0.21}
  ],
  "handCandidates": [
    {
      "tiles": [11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 31, 31, 31],
      "score": 0.41,
      "visibleCount": 13,
      "partial": false
    }
  ],
  "regions": [
    {"type": "hand", "box": [100, 200, 900, 450]},
    {"type": "nameplate", "box": [600, 240, 860, 340]}
  ],
  "evidence": {
    "frame": "frames/frame_001234.jpg",
    "crops": []
  }
}
```

観測時点では`player`、`tiles`および`sceneClass`を確定値として扱わない。後続節で単に「場面クラス」と記す場合は、詳細分類の`SceneClass`を指す。

## 10. ネームプレート4クラス分類

### 10.1 方針

日本語文字OCRではなく、同一対局に存在する4種類の個体識別とする。特徴量は次を含む。

- HSV色ヒストグラム
- プレートとスポンサー領域の色配置
- 文字輪郭の空間配置
- チームロゴのエッジ
- プレート外形

### 10.2 ネームプレート代表画像の登録

プロトタイプ登録を、見た目のクラスタを作る工程と、そのクラスタを実際の選手へ結び付ける工程に分離する。

1. 対局内の各`visualClass`につき複数の明瞭なpatchを収集し、実名未割当の4クラスタへ分類する。
2. patchの明瞭さ、クラスタ内一致率および他クラスとの距離を`prototypeQuality`として評価する。
3. `visualClass → seat → player`の対応を、直接表示または状態推定から別に解決する。

選手ラベルの根拠は次の優先順位とする。

1. 東1局開始時の下部4選手パネルと、同じカットまたは追跡可能な連続カットにある物理ネームプレート
2. チームロゴと事前に確定した出場選手・座席情報
3. 同一手牌の連続性、親位置、通常ツモ順および点棒表示を組み合わせた一意推定
4. 一意にならない場合は初期登録レビュー

`prototypeQuality`と選手ラベルの`bindingStatus`は独立に保持する。明瞭なpatchから高品質な4クラス分類器を作れても、誰のクラスか未確定なら`bindingStatus=unresolved`である。直接表示から対応した場合は`confirmed`、状態制約だけで一意になった場合は`inferred`とする。

`bindingStatus=inferred`の対応だけを根拠にした選手識別は`confirmed`へ昇格させない。ただし、後続の直接表示で対応が確認できた場合はbindingを`confirmed`へ更新し、依存する観測を再評価できる。4つの根拠がすべて揃うことを必須とはせず、各根拠を一律に不確定として扱うものでもない。

### 10.3 複数フレーム投票

各手牌カットで複数フレームを分類し、多数クラス、一致率および1位・2位距離差を保存する。初期値では一致率2/3以上かつ距離マージン0.08以上を自動候補とする。

## 11. 点棒表示による選手候補

サンプルの自動卓表示は100点単位であり、`0250`を25000点として扱う。

```text
displayedPoints = displayedUnits × 100
```

現在の4選手点数と一致するスロットを候補とする。

- 一意な点数：候補1人
- 同点：一致する全員
- 全員25000：4人
- リーチ棒投入中、結果移動中、読取不安定：制約なし

表示器は7セグ形状として複数フレーム合意で認識する。点数状態と矛盾する読取値は自動補正せず`needs_review`とする。

## 12. 手牌領域

### 12.1 幾何検出

牌表面だけでなく次を手牌列の幾何検出へ使用する。

- 上部の白領域
- 上部の牌背色領域
- 最左牌側面の白領域
- 最左牌側面の牌背色領域
- 牌間の縦境界

牌背色は同一画角内の幾何検出だけに使用し、卓または対局識別へ使用しない。

左端が手で隠れる場合は、前回安定フレームの射影変換、右端、上部帯、牌幅および期待枚数から補完する。初出カットで端点が得られなければ部分観測とする。

打牌を抜いた空隙等により手牌が複数の物理ブロックへ分かれる場合、全体外接矩形を等分しない。牌背色の上部帯が連続する区間を最大4ブロックまで検出し、総立て牌数に対する正整数の枚数配分を列挙する。各ブロックの`区間幅 / 仮定枚数`が共通牌幅へ最も整合する配分を採用するため、`4+9`等の配分値はハードコードしない。

各ブロックでは、外側左端から最初の側面・正面境界を探索し、その側面幅だけ固定幅区間を右へ補正してから牌patchへ分割する。複数ブロックを安定検出できなければ単一ブロックを試し、上部帯自体が不明瞭な場合だけ従来の白領域による単一列分割へフォールバックする。

### 12.2 手牌枚数

画像観測値と局状態値を次のように分離する。

| 値 | 意味 | 状態変更への使用 |
|---|---|---|
| `observedFaceCount` | 画像から分割できた牌面patch数 | 不可。検出診断と候補採点のみ |
| `observedFaceCountCandidates` | 枚数別の画像尤度 | 不可。レビューと再分割に使用 |
| `logicalConcealedCount` | ルール状態上の隠し手牌枚数 | 可。確定済み副露数と手番から算出 |
| `meldCount` | 公開面子・暗槓を含む成立済み面子数 | 可。副露順序検証後にだけ増加 |

成立済み副露数を`m`とする。

```text
打牌後の立て牌数 = 13 - 3m
ツモ牌あり       = 14 - 3m
```

副露直前の成立済み面子数を`m`とした公開副露の途中状態は次のとおりである。

| フェーズ | `logicalConcealedCount` | 次の処理 |
|---|---:|---|
| チー・ポン直前 | `13 - 3m` | 手牌から2枚を公開する |
| チー・ポン露出直後 | `11 - 3m` | 副露者が1枚打牌する |
| チー・ポン打牌後 | `10 - 3m` | `m + 1`面子の安定状態 |
| 大明槓露出直後 | `10 - 3m` | 嶺上牌をツモる |
| 大明槓嶺上ツモ後 | `11 - 3m` | 1枚打牌する |
| 大明槓打牌後 | `10 - 3m` | `m + 1`面子の安定状態 |

復元器が安定フレームだけを入力として途中状態を画像観測できない場合でも、内部行動列は必ずこの順序で適用する。

対応枚数は`1/2, 4/5, 7/8, 10/11, 13/14`である。`logicalConcealedCount`を期待値として画像分割候補を採点するが、検出できた牌面数で期待値を上書きしない。期待枚数より少ない場合は`partialObservation=true`および`missingFaceCount`を記録する。

`countBestLogScore / observedFaceCount`は画像観測内の比較にだけ使用する。`13→10→7→4→1`の枚数経路探索から副露を生成する処理は廃止する。`track-visible-counts`は枚数別画像尤度と見かけ上の枚数変化を診断成果物へ保存するだけで、`baseTileCount`、`finalBaseTileCount`または`inferredCalls`を出力しない。

副露による論理枚数の3枚減少は、§13.2以降の副露順序解決器が副露イベントを成立させた後にのみ適用する。見かけ上の枚数低下は補強情報にもできるが、副露候補の生成条件にはしない。

低枚数時は通常の13枚手牌より短いため、卓中央の壁・河を誤って牌列としやすい。ネームプレート相対位置、上部の白領域・背面色領域、最左牌側面を起点とした候補を優先し、選手引き画の下段表示や卓中央の牌山から得た候補はシーンゲートで除外する。

### 12.3 牌分類

初期分類器は描画牌テンプレートとの字形比較、汎用画像埋め込み、および実牌教師patchとの比較を切り替え可能とする。実牌教師patchは複数ピクセル平行移動を許容したコサイン類似度、または画像埋め込みで比較し、同一放送画角における描画牌と実牌の見た目の差を吸収する。余白と撮影距離が異なる実ショットでは、位置確認済み教師patchを使った画像埋め込みを優先候補とする。

既存raw等からラベルを得た実牌教師manifestは`productionInputEligible=false`を必須とし、モデル・分類器の校正以外の本番観測として読み込まない。raw内の配牌配列は画面上の理牌順を保証しないため、多重集合の正解としてだけ使用する。patchごとの位置ラベルは目視または独立した確定根拠で検証し、`positionLabelsVerified=true`があるmanifestだけを実牌分類器へ登録する。同一対局の教師patchを用いた結果はcalibration参考値であり、未見対局のproduction相当精度とは区別する。

各牌矩形を34種＋赤5三種へ分類し、上位候補を保持する。赤5はraw記録では区別し、手牌連続性の同種判定では通常5へ正規化する。

手牌カット内では、鮮明度、手牌幾何スコアおよびネームプレート観測を用いて品質上位のフレームを最大7枚保持し、最良フレームを位置合わせの基準とする。全フレームを無条件に平均しない。理牌中は各牌が局所的に移動するため、手牌列全体のECC位置合わせに合格したフレームだけを時系列集約する。独立射影・独立分割方式も評価用設定として保持するが、自動採用は評価結果に基づいて決める。

手牌全体の組合せ候補だけでなく、物理位置ごとの牌種上位候補と距離を`tilePositionCandidates`として保存する。これにより、正解牌が分類器の上位候補に存在しなかった場合と、手牌候補ビームの上限で組合せだけが脱落した場合を区別する。組合せ上限、牌位置ごとの候補数、時系列位置合わせ方式およびECC閾値はCLIから変更可能とし、認識成果物の`recognitionConfig`へ記録する。

`assemble`後も、元画像、位置別候補および認識確度を`recognitionEvidence`として初期手牌・後続観測へ引き継ぐ。復元器はこれを牌の確定値として扱わないが、`needs_review`の確認対象と再調整に利用する。

理牌順は識別根拠にせず、多重集合として比較する。

### 12.4 手番内の高密度再走査とツモ牌の代替観測

ツモ後手牌の採用条件、有限探索区間、通常ツモ・副露・各カンの取得イベント、盲牌したままのツモ切りを河牌から補完する条件、および証拠状態の詳細は[手牌構築CHECKLIST](./hanchan/牌認識/手牌構築/CHECKLIST.md#ツモ後手牌を得るための手番内再走査設計2026-08-15)を正本とする。

粗走査で採用画像を得られない場合は、前後の物理イベントで閉じた同一手番内だけを10～30fpsで再走査する。区間外へ探索を延長せず、区間内の全候補が不採用なら`needs_review`または別証拠による`inferred`とする。最初に閾値を超えた画像は即採用せず、区間内候補の完全性、時間的一貫性および合法な手牌遷移を比較する。

牌面を見せない盲牌ツモ切りでは、同じ取得牌を手牌へ入れず河へ運んだ動作連続性が確認できる場合に限り、河で認識した打牌を`discard_backfill`としてツモ牌へ補完する。副露後の打牌には通常ツモがないため適用せず、カン成立後は嶺上ツモの補完として扱う。

## 13. 手牌連続性

### 13.1 通常手番

隣接した同一選手の観測について、正規化した多重集合差分を計算する。

```text
removed = before - after
added   = after - before
```

通常の隣接観測では次を合法とする。

| before→after | 候補 |
|---|---|
| 同枚数、removed=1、added=1 | ツモ＋打牌 |
| 1枚増加、added=1 | ツモ後観測 |
| 1枚減少、removed=1 | 打牌後観測 |
| 変化なし | 未行動または手牌列へ入らないツモ切り |

観測間に同一選手の複数手番が入り得る場合は、上記直接差分では確定しない。`maximumSkippedTurns`以内の合法行動列を展開する。

### 13.2 チー

摸打復元より前に`meld_inventory.json`を生成する。入力となる各時刻の面子観測は、完全一致を1件へ固定せず、actor、面子種別、牌種、横向き牌位置の候補を保持する。連続する同一在庫は`minimumStableObservations`以上で安定スナップショットへ昇格する。

安定スナップショット間の差分は次の規則でイベント化する。

| 差分 | イベント候補 |
|---|---|
| 順子が1組増加 | チー |
| 同種3枚が1組増加 | ポン |
| 同種4枚が1組増加 | 大明槓または暗槓 |
| 既存の同種3枚が同種4枚へ変化 | 加槓 |
| 面子が消失 | カメラ・ROI不良または局境界。副露取消として状態変更しない |

各イベントは`lastAbsentAt`、`firstSeenAt`、`ownerClassCandidates`、`actorCandidates`、`targetCandidates`、`callerTargetCandidates`、`kindCandidates`、`tileCandidates`、`sourceObservationRefs`および`needsFineScan`を保持する。細走査区間は既定で`lastAbsentAt - 3秒`から`firstSeenAt + 3秒`とし、粗走査間隔より短い場合でも負の時刻を作らない。

`ownerClassCandidates`は右下小窓単位の匿名副露者クラスであり、選手スロットではない。同じ小窓内の全面子を同じクラスへ割り当て、在庫の包含関係と時系列から最大4クラスの単調な系譜を作る。加槓だけは同一クラス内のポンから4枚組への置換とする。クラスと選手スロットの対応が一意になるまで、クラスをactorへ変換しない。

`callerTargetCandidates`は次の形で候補対を保持する。

```json
[
  {"actor": 0, "target": 1, "kind": "pon"},
  {"actor": 0, "target": 2, "kind": "pon"},
  {"actor": 0, "target": 3, "kind": "pon"}
]
```

- ポン・大明槓: `actor != target`を満たす全候補対から開始する。対象打牌者が未確定なら、4人全候補では12対を保持する。
- チー: 席スロットが通常ツモ順に増加する定義では、各actorについて`target = (actor - 1) mod 4`だけを生成する。
- 暗槓: 他家の打牌を取得しないため候補対を生成しない。
- 加槓: 新しい対象打牌を取得しない。元のポンに保存されたtarget候補を履歴として継承するが、加槓イベント自体の対象打牌とは扱わない。

牌の4枚制約は`callerTargetCandidates`生成時の人物確定に使わない。対象打牌、各選手の直前手牌および公開面子が十分な確度で復元された各状態仮説に対してのみ、5枚目が生じる候補を棄却する。河・手牌の分離が失敗している段階では候補を残し、`needs_review`または後続証拠待ちとする。

チー・ポン・大明槓の共通前提として、`CallSequenceEvidence`に次を保持する。

```json
{
  "targetDiscardRef": "discard-0012",
  "targetDiscardAt": 12.40,
  "exposureRef": "meld-exposure-0003",
  "exposedAt": 12.85,
  "callerDiscardRef": "discard-0013",
  "callerDiscardAt": 14.10,
  "actor": 2,
  "target": 1,
  "kindCandidates": ["chi"],
  "calledTileCandidates": [37],
  "meldTileCandidates": [[35, 36, 37]]
}
```

`targetDiscardAt < exposedAt < callerDiscardAt`を必須とする。公開面子の新規出現は、副露前後の副露領域差分または宣言時の全画面アップで検出する。宣言瞬間が欠落し、後続安定フレームだけで公開面子増加を確認した場合は論理上の`exposedAt`を対象打牌と後続打牌の間へ置くが、状態を`inferred`から昇格させない。

`CallSequenceEvidence`がない場合、手牌差分がチー・ポン・大明槓と整合しても副露遷移を生成しない。見かけ上の3枚減少は`observed_count_drop`レビュー情報にだけ残す。

`CallSequenceEvidence`は候補対ごとに生成する。actorまたはtargetの片側だけが確定しても他方を補完せず、横向き牌位置、取得前後の河、割込み後の打牌者および匿名副露者クラスとの整合で候補対を減らす。actorとtargetが確定した候補は、両者の席間関係と副露後手番を人物同定器へフィードバックする。

対象打牌が安定河スナップショットへ残らない場合は、新規公開面子から`RecoveredCalledDiscard`を生成する。必要な証拠は、公開面子の所有者、面子種別、横向き牌の牌種および横向き牌位置である。横向き牌位置をactor基準の取得元相対位置へ変換し、次を復元する。

```json
{
  "actor": 2,
  "target": 1,
  "tileCandidates": [37],
  "source": "meld_sideways_tile",
  "observedAt": [12.40, 12.85],
  "exactDiscardAtObserved": false,
  "status": "inferred"
}
```

牌種、actorおよびtargetが画像から一意でも、設置瞬間を直接観測していない時刻は`lastAbsentAt < discardAt < firstSeenAt`の区間推定として保持する。後から一時的な河観測が見つかった場合は、牌種、targetおよび時刻順が一致する1件へ統合し、`discardActionCount`を増やさない。ポン・大明槓は横向き牌位置から取得元を復元し、チーは上家限定制約とも一致することを検査する。加槓は新しい対象打牌を発生させず、暗槓にはtargetがない。

直前打牌を`x`とすると、同じ数牌の次の消費候補を生成する。1および9の境界外は除外する。

```text
(x-2, x-1)
(x-1, x+1)
(x+1, x+2)
```

消費2枚が副露者の直前手牌に存在し、かつ副露者が打牌者の下家である場合だけ合法とする。副露後の安定手牌では、さらに打牌1枚が除かれる。

### 13.3 ポン

直前打牌と同種の2枚が副露者の直前手牌に存在することを必須とする。副露後の安定手牌では、さらに打牌1枚が除かれる。

ただし、この必須条件は復元仮説の最終的な合法性条件であり、認識途中のactor決定規則ではない。正常に分離・分類できていない手牌や河を「存在しない牌」と数えてactor候補を落とさない。直前打牌者と牌種が直接観測または十分な前後証拠から確定した後でも、callerは小窓の匿名所有者、横向き牌、割込み後打牌等と合わせて決定する。

### 13.4 大明槓

直前打牌と同種の3枚を消費する。副露後は追加ドラ、嶺上ツモおよび打牌へ接続する。嶺上ツモが手牌列へ入り別牌を打った場合、消費3枚に加えて最大1枚の追加と1枚の除去を許す。

### 13.5 暗槓・加槓

暗槓は同種4枚の消費、加槓は既存ポンと同種1枚の追加を検証する。槍槓解決前に嶺上ツモへ進めない。

### 13.6 槓専用の映像証拠

可視手牌枚数の3枚減少または追加ドラだけで槓種を決定してはならない。2025-26の実映像では宣言動作と選手アップのカメラ切替が重なるため、次の証拠を時系列で統合する。

| 槓種 | 必須となる種別証拠 | 共通の補強証拠 |
|---|---|---|
| 大明槓 | 開いた4枚組と、他家の直前打牌が同種 | 嶺上ツモ、追加ドラ枠 |
| 暗槓 | 同一選手が同種4枚を伏せて出す形 | 嶺上ツモ、追加ドラ枠 |
| 加槓 | 開いた4枚組と、同一選手・同種牌の既存ポン | 嶺上ツモ、追加ドラ枠 |

開いた4枚組だけでは大明槓と加槓を区別しない。既存ポン履歴と直前打牌履歴が競合する場合は`needs_review`とする。追加ドラ枠と嶺上ツモだけで槓の存在までは補強できるが、槓種と牌種は確定しない。

左上の追加ドラ枠は`dora_overlay.py`で検出する。単一フレームの白背景を誤検出しないよう、対象枠の直前ベースラインが低く、設定数以上の連続フレームで占有率が閾値を超えた場合だけ候補を生成する。座標と閾値は`m_league_2025_26`専用であり、2026-27へ無検証で流用しない。

右下の赤枠副露小窓は`meld_overlay.py`で検出し、枠内を副露牌の牌種・向き候補生成へ渡す。ただし宣言瞬間に全画面の4枚組へ切り替わる例があるため、小窓が消えたことを副露不在と解釈しない。追加ドラ候補の前方区間について、小窓ROIと全画面4枚組候補の双方を走査する。

`build-kan-windows`は追加ドラ枠の出現時刻から既定20秒前、5秒後を細走査区間として生成する。加槓では宣言から追加ドラ表示まで時間差があったため、追加ドラ直前の数フレームだけへ狭めてはならない。生成区間は4fps以上で再走査する。

## 14. 河変化

同一画角の前後で、緑の卓面が明るい牌面へ変わり、その状態が確認フレームにも残る領域を候補とする。

河ROI、除外領域および差分成分から牌全体へ広げる余白は、固定ピクセルではなくフレーム幅・高さに対する比率でカメラ画角ごとに定義する。差分成分は牌全体ではなく文字や白面の一部だけになるため、単一矩形へ即決せず複数の余白候補でpatchを生成する。寝た河牌の向きは0、90、180、270度を評価し、牌種ごとの最良スコアを保持する。

次を除外する。

- 河ROI外
- ROI境界へ接する不完全成分
- 牌1枚の想定寸法から大きく外れる成分
- 1フレームだけの手やテロップ
- 時刻近接かつ矩形が重なる重複候補

河候補は単独で打牌を確定せず、手牌差分、打牌者、時刻および後続河状態と一致する場合に証拠へ追加する。

河牌分類の上位候補は`discardCandidates`として手牌観測IDへ紐づける。検出矩形、全patch矩形、前後・確認フレームおよび向き別分類結果も`riverRecognitionEvidence`へ残す。分類1位と2位の差は診断値として保持するが、単独では`needs_review`にしない。手牌差分・選手・手番と統合した後も最終rawへ影響する複数仮説が残る場合にレビュー対象とする。

同一カメラshot内のフレーム列では、隣接3フレームの持続変化を走査し、時刻と矩形IoUで同じ打牌をまとめる。打牌前にはcluster開始直前、打牌直後にはcluster開始、残存確認・分類にはcluster終了直後のフレームを自動採用する。patchの起点は影で膨らんだ単一成分に依存せず、cluster内矩形の座標中央値とする。異なるカメラshotをまたいで走査しない。

### 14.1 河に残置される牌枚数の上限

成立したカンの回数を`kanCount`、現在4人の河に残置されている牌の合計を`riverRemainingTileCount`とする。これは、河から鳴かれて回収された牌も履歴に残す`discardActionCount`とは別の値である。

```text
局進行中および全終局:
riverRemainingTileCount <= 70 - kanCount

荒牌流局:
riverRemainingTileCount = 70 - kanCount

打牌動作履歴との関係:
discardActionCount
  = riverRemainingTileCount
  + removedFromRiverDiscardCount
```

カン1回につき王牌から嶺上牌を補充し、その分だけ通常のツモ山を1枚残して荒牌流局となるため、上限を1回減らす。ここで数えるカンは、宣言候補ではなく、嶺上補充へ進んだ成立カンである。槍槓等で成立しなかった加槓候補を加算しない。

チー・ポン・大明槓で取得された打牌は河から1枚減る。一方、鳴いた選手は通常ツモを行わず、その手番の打牌によって河へ1枚追加する。このためチー・ポン等は`riverRemainingTileCount`を差し引きで変えない。ただし、鳴かれて消えた牌を捨てた事実は`discardActionCount`に残し、`removedFromRiverDiscardCount`にも1件加える。ロンで取得された放銃牌も`removedFromRiverDiscardCount`へ含める。リーチ宣言牌と横向き表示は通常打牌と別の打牌動作として二重計上しない。

この式は河の残置牌検出に対するハードゲートであり、打牌動作候補の総数へ直接適用しない。`riverRemainingTileCount`が上限を超えた場合は、同じ河牌の重複検出、リーチ横向き表示の二重計上、河以外の誤検出等を疑い、牌種復元へ進まない。上限以下であっても欠落を否定できない。荒牌流局時だけは等号を使って河牌の欠落も検査する。

### 14.2 手牌shotのイベント統合

手やツモ牌の移動で手牌画像差分が大きくなっても、同一人物の1回の摸打が複数の麻雀イベントになってはならない。時刻間隔、手牌矩形IoUおよびプレートの粗い色候補が連続するshotを、牌種復元より前に1つの手牌イベント候補へまとめる。牌列仮説が全滅し、実画像も選手引き画や説明用牌アップである観測はイベント列から除外し、前後イベントをその観測越しに結合しない。

プレートは対局内4クラスを上限とするが、4種類すべての明瞭な標本が揃う前に4クラスを強制生成しない。高信頼の実検出矩形を優先し、粗い色が明確に異なる標本が同じクラスへ入った場合は`needs_more_evidence`として選手確定に使わない。未観測クラスは後続の明瞭な標本から追加する。

## 15. 手番状態機械

通常状態は次とする。

```text
WAIT_DRAW → WAIT_DISCARD → WAIT_CALL → WAIT_DRAW
```

副露時は次とする。

```text
WAIT_CALL → CALLED → WAIT_DISCARD
```

カン時は次とする。

```text
ANKAN / KAKAN / DAIMINKAN
  → WAIT_CHANKAN_RESOLUTION
  → WAIT_DORA_REVEAL
  → WAIT_RINSHAN_DRAW
  → WAIT_DISCARD
```

実装上の最低検証は次である。

- 通常ツモは現在手番者のみ
- 通常打牌はツモ後の現在手番者のみ
- チーは直前打牌者の下家のみ
- ポン・大明槓は直前打牌者以外
- チー・ポン後は通常ツモなしで副露者が打牌
- 大明槓後は副露者が嶺上ツモ
- 和了後に同局イベントを追加しない

## 16. 状態復元候補

### 16.1 ProposedAction

```json
{
  "type": "pon",
  "actor": 0,
  "target": 1,
  "tile": 46,
  "consumed": [46, 46]
}
```

### 16.2 TransitionProposal

```json
{
  "player": 0,
  "actions": [],
  "status": "inferred",
  "cost": 0.3,
  "reasons": [
    "concealed hand matches legal pon consumption",
    "call target is P1's latest discard"
  ]
}
```

1つの手牌観測に対し、通常手番、チー、ポンおよび大明槓を各選手について生成する。選手4値分類は候補の事前除外またはスコアに使うが、画像分類だけで副露者を決めない。

`TransitionProposal.cost`は非負のコストで、小さいほど望ましい。画像尤度等の「大きいほど望ましい」値とは別に保持し、状態へ累積するときだけ減算する。

手牌差分から得た打牌候補と、同時間帯の河差分から分類した`discardCandidates`を照合する。一致する打牌には河候補のlog scoreを加算し、候補集合に存在しない打牌には`discardEvidenceMismatchPenalty`を減算する。河観測自体がない場合は加点・減点しない。赤牌は手牌連続性と同様に通常5へ正規化して照合する。

## 17. GameState

```text
roundId
roundAttemptIndex
honba / kyotaku
scores[4]
dealerSlot
currentTurn / turnPhase
concealedHandCandidates[4]
drawnTileCandidates[4]
rivers[4]
melds[4]
reachState[4]
agariForfeit[4]
doraIndicators
remainingTileCounts
remainingLiveWallTiles
kanCount
lastDiscard
eventHistory
unresolvedObservations
hypothesisScore
```

未知牌を単一の`unknown`へ潰さず、候補集合と確率を保持する。

### 17.1 河更新による手番境界

局開始時の`currentTurn`は`dealerSlot`とする。時系列順に確定または推定された河更新`discard[i]`を適用し、次の規則で手番骨格を生成する。

```text
currentTurn = dealerSlot

for each discard[i]:
    close turn(currentTurn) with discard[i]

    if discard[i] is won by ron:
        end round
    else if chi / pon / daiminkan consumes discard[i]:
        currentTurn = call.actor
        open turn(currentTurn, start=call)
    else if live wall is exhausted:
        end round
    else:
        currentTurn = (discard[i].actor + 1) mod 4
        open turn(currentTurn, start=draw)

if currentTurn wins by tsumo:
    close turn(currentTurn) without discard
    end round
```

各`discard[i].actor`は、その時点で更新された河の席およびネームプレート人物分類から得る。通常順から期待される`currentTurn`と一致しない場合、直前打牌への副露割込み、リプレイ混入、河状態の欠落または人物誤分類を疑い、自動補正せずレビューへ送る。

手番成果物の`actor`は、親から開始する手番規則と副露割込みから導出する。河checkpointの人物分類は独立した照合信号として保持し、規則上の期待actorと一致した場合だけ手番を成立させる。現状の東1局では河状態統合と副露区間が目視レビュー済み入力なので、actorは`inferred / 補完あり`、`automated=true`、`inputReviewDependency=true`とする。入力まで自動化できた場合だけ`fullyAutomatic`へ昇格する。

チー・ポンはcall開始後にツモせず打牌する。大明槓はcall開始後の嶺上ツモを同じ手番内の補充動作として扱う。暗槓・加槓とその嶺上ツモは現在手番を維持し、新しい手番を作らない。リーチは打牌の属性であり通常順を変えない。鳴かれて安定河checkpointに残らない打牌は`RecoveredCalledDiscard`として順序列へ挿入する。

ここでいう河`checkpoint`は麻雀イベントではなく、遮蔽が少ないフレームから選んだ**河状態確認画像**である。checkpointの代表時刻を打牌時刻として扱わない。

細走査で更新前の河を最後に確認した`lastOldStateAt`と、更新後の河を最初に確認した`firstNewStateAt`を取得し、打牌時刻を`lastOldStateAt < discardAt <= firstNewStateAt`の区間値として保持する。論理上の順序が確定しても、設置瞬間を直接観測していない限り単一点の時刻を`confirmed`として出力しない。現在の東1局目視実験は更新後の代表画像を中心に保持しており、全56件の両端時刻抽出は未完了である。

副露時は、通常ツモの代わりに河の牌を取得し、公開面子を晒してから打牌する一連の動作を使う。

```text
targetの打牌
  -> callerが河の牌を取得
  -> 公開面子の新規出現
  -> callerの打牌
```

通常ツモは壁牌方向への取得動作、副露開始は河方向への取得動作と公開面子増加を伴うため、actorが通常次家と同じチーでも開始種別を区別できる。公開面子を晒してから打牌する時間幅を、前後の河更新を結ぶ副露区間として抽出する。

### 17.2 牌種未確定の手番出力

牌種認識の完成を待たず、手番境界が成立した時点で`tile_unknown_turn_timeline`を出力する。1手番はrawの選手別`drawsAndCalls[i]`と、同じ添字の`discardsAndDeclarations[i]`へ対応する。

```json
{
  "turnIndex": 14,
  "actor": 0,
  "playerTurnIndex": 4,
  "start": {
    "kind": "pon",
    "tile": null,
    "tileStatus": "unclassified",
    "target": 1
  },
  "end": {
    "kind": "discard",
    "tile": null,
    "tileStatus": "unclassified"
  }
}
```

`start.kind`は`draw / chi / pon / daiminkan`、`end.kind`は`discard / tsumo / ron / exhaustive_draw`を基本とする。暗槓・加槓・嶺上ツモ・リーチは手番を増やさず、同じ手番内の追加イベントまたは打牌属性として保持する。

この成果物はrawと同じ選手別配列添字へ1対1投影できるが、`tile=null`を含むため互換rawではない。`outputContract.rawCompatible=false`を必須とし、牌種、配牌、宣言および結果詳細が確定した後だけ`raw_encoding.py`へ渡す。

生成と評価はCLIでも分離する。

```text
build-turn-timeline
  映像由来の河状態・副露証拠だけを入力し、手番列を固定する

compare-turn-timeline
  固定後の手番列と参照rawを比較し、actor・開始種別・終了種別・
  選手別配列長の一致を評価する
```

参照比較で不一致箇所を再査読した成果物は、修正値を映像から取得しても`productionAccuracyEligible=false`とする。形式・状態遷移の回帰には使用できるが、未見映像精度には数えない。

牌候補は`attach-turn-observations`で後付けする。時刻の近さだけで手番へ割り当てず、別artifactの`eventId -> turnIndex + start/end`明示bindingを必須とする。`needs_review`の候補は`tileCandidates`へ保持するが`tile=null`のままとし、`confirmed`だけを選択値へ昇格させる。

## 18. ビーム探索

### 18.1 展開

各観測について次を行う。

1. 選手候補ごとに前回手牌との差分を評価する。
2. 現在状態が`WAIT_CALL`なら通常次手番と全副露候補を生成する。
3. 牌種上位候補ごとに合法な状態遷移を生成する。
4. 手牌枚数、牌の物理枚数、手番、副露元およびリーチ制約で違法枝を除外する。
5. 観測スコアを加算し、状態遷移コストを減算する。
   手牌差分の打牌と河牌候補がある場合は、この段階で河一致スコアも加算する。
6. 同一状態へ到達した枝を統合する。
7. 上位`beamWidth`件を残す。

### 18.2 スコア

`hypothesisScore`は大きいほど望ましい。概念上、遷移後スコアを次のように計算する。

```text
nextHypothesisScore =
  previousHypothesisScore
  + tileRecognitionLogProbability
  + nameplateClassLogProbability
  + temporalAgreementScore
  + riverAgreementScore
  + localPointAgreementScore
  - transitionProposal.cost
  - inferredTransitionPenalty
  - skippedObservationPenalty
  - reviewPenalty
```

すべての`cost`および`Penalty`は非負で、小さいほど望ましい。尤度・合意スコアは大きいほど望ましい。ハード制約違反は減点ではなく枝削除とする。

### 18.3 確定

次のいずれかでイベントを確定する。

- 合法な仮説が1件だけ残る。
- 上位仮説間の差が設定閾値を超え、差分がrawへ影響する全フィールドで一致する。

上位仮説が異なる牌種、選手、行動順または局結果を持つ場合は`needs_review`とする。

### 18.4 探索上限への到達

各観測の展開前後で`maximumExpandedHypothesesPerObservation`を、各局の処理中に`maximumReconstructionSecondsPerRound`を検査する。どちらかへ到達した場合は次を行う。

1. 上限到達時点の上位仮説、未展開枝数、対象観測範囲、展開数および経過時間を保存する。
2. 対象区間に`search_budget_exceeded`の`ReviewItem`を作る。
3. 打切りで除外された枝とraw影響フィールドが一致すると証明できない限り、残った最上位仮説を`confirmed`または`inferred`へ昇格させない。
4. 上限値の変更または対象局だけの再実行を可能にする。

通常の`beamWidth`による枝刈りでも、閾値外に落とした枝とraw影響フィールドが異なり得る場合は、枝刈り発生をevidenceへ残す。スコア差だけを根拠に合法候補の存在を隠さない。

## 19. リプレイ・補助表示

次の条件を組み合わせて新規イベント生成を抑止する。

- リプレイまたは解説表示の画面クラス
- 右下小窓等、シーズンプロファイルで定義した補助ROI
- 河または点数状態の巻き戻り
- 既出の手牌・河状態が短時間で再登場
- 局内時刻とイベント因果関係の逆行

抑止できない場合はイベントへ採用せず`possible_replay_duplicate`として隔離する。

## 20. 局開始

局開始時に次を取得する。

- 場風、局、親、本場、供託
- 4選手の開始点
- ドラ表示牌
- 4選手の配牌候補
- 座席循環順

親の配牌はツモ前13枚と第一ツモ後14枚の双方を候補として扱う。放送カットにより第一ツモが既に加わっている可能性を画像枚数だけで決めない。

レギュラー、セミファイナルおよびファイナルでは座席決定規定が異なり得る。特にファイナル最終戦の座席をチームポイントから本システム内で再計算せず、公式の事前座席情報、起家表示または放送内席順表示を根拠として確定する。規定変更は`SeasonProfile.rules.ruleProfile`を更新して適合試験する。

## 21. 局結果

内部の`resultTypeCandidates`で許可する値は次とする。

| value | 意味 | 互換raw |
|---|---|---|
| `agari` | ツモまたはロンによる和了 | `和了` |
| `exhaustive_draw` | 牌山を取り切った荒牌流局 | `流局` |
| `chombo` | 審判裁定による試行終了と再競技 | sidecarのみ |

Mリーグでは途中流局がないため、九種九牌、四風連打、四家立直、複数家和了または四槓散了等の結果候補を生成しない。途中流局に見える画面遷移は、リプレイ、カット欠落、誤認識または審判裁定として`needs_review`へ送る。

局結果観測は次を保持する。

```json
{
  "resultTypeCandidates": ["agari"],
  "winnerCandidates": [2],
  "discarderCandidates": [],
  "isTsumoCandidates": [true],
  "scoreDeltaCandidates": [[-1000, -500, 2000, -500]],
  "scoresAfterCandidates": [[24000, 24500, 27000, 24500]],
  "detailTextCandidates": ["30符2飜500-1000点"]
}
```

点棒移動表示と次局開始点を独立に認識する。符・翻・役名を安定して読めない場合は、互換rawへ必要な最小表現とsidecarの未確定情報を分離する。

### 21.1 チョンボ

公式規定に従い、チョンボを和了・流局とは別の試行終端`chombo`として扱う。同じ表示局が再開されるため、内部識別子は次とする。

```text
roundAttemptId = {roundId}@{attemptIndex}
```

```json
{
  "resultTypeCandidates": ["chombo"],
  "offenderCandidates": [2],
  "basePenaltyPointCandidates": [-20.0],
  "intentionalPenaltyMultiplierCandidates": [1],
  "validAgariPresentCandidates": [false],
  "replay": {
    "sameRound": true,
    "sameDealer": true,
    "honbaIncrement": 0
  },
  "scoresBeforeCandidates": [[25000, 25000, 25000, 25000]],
  "scoresAfterCandidates": [[25000, 25000, 25000, 25000]],
  "kyotakuAfterCandidates": [0]
}
```

チョンボの検出根拠は、審判裁定または放送テロップ、同じ場・局・親・本場の再出現、卓上状態の初期化および前後点数とする。実況音声だけでは確定しない。同じ局表示の再出現だけではリプレイ映像と区別できないため、裁定表示または状態初期化が確認できなければ`needs_review`とする。

罰則は通常1人につきマイナス20ポイント、故意と裁定された場合は3倍とする。複数のチョンボ者がいれば各人へ適用し、同じ試行に正当なアガリがあって罰を免れた場合は`penalties[]`を発生させない。いずれも映像内の裁定または事後の公式情報で確認し、行為映像だけから故意性や免責を推測しない。

チョンボ試行のイベント履歴は監査用に保持するが、再競技の`GameState`へ適用しない。再競技開始時の点数と供託は新たに観測し、前試行の開始値へ無条件に巻き戻さない。罰則ポイントは卓上点数の`scoreDelta`へ混ぜず、`penalties[]`へ保存する。

チョンボ試行は統計入力へ渡さない。`roundAttempt.resultType == "chombo"`の試行は、総局数、リーチ率、副露率、アガリ率、放銃率、ツモ・打牌・カン回数その他の通常指標について、分母・分子の双方から除外する。sidecarのイベントは監査および認識精度評価専用とし、統計ジョブが参照してはならない。再競技後の最終有効試行だけを元の`roundId`の1局として渡す。

### 21.2 パオ

`LiabilityCandidate`は次を保持する。

```text
kind = daisangen | daisushi | suukantsu
winner
liablePlayer
triggerEventRef
triggerTile
status
evidenceRefs
```

大三元は三種類目の三元牌、大四喜は四種類目の風牌、四槓子は四つ目の大明槓を他家に成立させた副露イベントから責任者候補を生成する。暗槓を含む既存面子数、取得元および最終和了役と接続できる場合だけ確定する。

パオ適用時は、ツモなら責任者の全額払い、別の放銃者がいるロンなら責任者と放銃者の折半払いとなり得る。積み場は責任者が負担する。したがって通常の親子ツモ分布またはロンの一人払いを仮説除外条件にせず、画面上の4人delta、前後点数、delta合計および責任者候補を相互検算する。rawには観測したdeltaを出力し、パオ固有情報はevidenceへ保存する。

### 21.3 アガリ放棄・カード・その他裁定

先ヅモ、多牌・少牌、食い換え、空行為および錯行為等について審判裁定を確認した場合、対象選手の`agariForfeit`を当該`roundAttempt`終了まで`true`にする。以後、その選手についてチー、ポン、カン、リーチおよびアガリの遷移候補を生成しない。通常のツモ・打牌は継続する。

錯チー・錯ポン・錯カン等の不成立行為は確定イベント列へ入れず、元へ戻した観測と裁定を`adjudications[]`へ保存する。イエローカードは局結果や卓上点数を変更しない。レッドカード等のポイント罰則は`penalties[]`へ保存する。映像から裁定内容を確定できない場合は、行為だけから反則種別を推測せず`needs_review`とする。

## 22. 確度

### 22.1 confirmed

- 対象が映像に直接表示されている。
- 複数フレームで同じ値を得る。
- 画面クラス、ROIおよび認識器が対象情報に適合する。
- 他のハード制約と矛盾しない。

### 22.2 inferred

- 対象が直接見えない、または一部しか見えない。
- 前後状態から合法候補が1つだけ残る。
- 推定理由を列挙できる。

### 22.3 needs_review

- 複数の合法候補が残る。
- 直接観測間に矛盾がある。
- 認識マージンまたはフレーム合意が不足する。
- シーズンプロファイル外の画面構成を検出する。

数値confidenceだけで`confirmed`へ昇格させない。

## 23. レビューキュー

```json
{
  "reviewId": "review-1z1-0042",
  "status": "open",
  "targetRef": "event-1z1-0042.tile",
  "reasonCode": "ambiguous_tile_classification",
  "question": "打牌は5索か赤5索か確認してください",
  "checklist": [],
  "candidates": [],
  "images": [
    {
      "imageId": "...",
      "path": "crops/...jpg",
      "role": "before",
      "timestampSeconds": 331.2,
      "roiPixels": [0, 0, 100, 100]
    }
  ],
  "resolution": null
}
```

最低限、元画面、対象cropおよび状態差分の前後画像を付ける。レビュー解決時は元候補を残し、`resolution`へ採用値と監査情報を追記する。

## 24. 検証

### 24.1 観測検証

- PTSが動画範囲内で単調非減少
- ROIがフレーム内
- 候補牌コードが有効
- 選手候補が4スロット内
- 手牌候補枚数が部分観測または副露数と説明可能

### 24.2 状態検証

- 各通常手番がツモまたは副露後の打牌で終わる
- チー、ポン、カンの消費牌と対象打牌が一致する
- 同種牌が赤牌正規化後に4枚を超えない
- リーチ棒、本場、供託および点数が局間で接続する
- カン回数と追加ドラ数が一致する
- 暗槓、加槓および大明槓の合計が1局4回を超えない
- 途中流局の結果候補が存在しない
- 海底牌ツモ後のリーチおよびカン、河底牌に対するチー・ポン・カンが存在しない
- `agariForfeit=true`の選手によるチー、ポン、カン、リーチまたはアガリが存在しない
- パオ時は通常支払分布を強制せず、観測deltaと責任者候補が接続する
- 和了または流局後に同局イベントが続かない
- チョンボ後は同じ場・局・親・本場で`roundAttemptIndex`だけが増える
- チョンボ試行のイベントと罰則ポイントが再競技の卓上点数へ混入しない

### 24.3 raw検証

[../raw_log_spec.md](../raw_log_spec.md)第12章を正とする。内部イベント列が合法でもrawエンコード後の必須検証に失敗した場合は出力ゲートを閉じる。

## 25. rawエンコード

内部イベントを時刻および因果順で整列し、各選手のツモ・副露列と打牌・宣言列へ変換する。副露によるグローバル順序変更は内部イベント列で解決済みとし、raw側の列だけから再推定しない。

赤5、ツモ切り記号、チー、ポン、各種カンおよび結果文字列はraw仕様の表現へ変換する。

この時点の出力は`exports/candidate.json`とし、公式比較前の評価・レビュー用候補であることをファイル名と共通ヘッダーに明記する。第24章の検証、第26章の比較およびレビュー解決を経て出力ゲートを通過した後にだけ、`{gameId}.json`として確定出力する。

チョンボで無効となった`roundAttempt`は互換rawの`rounds[]`へ出力せず、再競技後に和了または流局で確定した試行だけを元の`roundId`で出力する。無効試行、裁定および罰則ポイントはevidenceの`roundAttempts[]`と`penalties[]`へ残す。

## 26. 公式結果・評価rawとの比較

映像のみの`reconstructed.json`を内容ハッシュ付きで固定した後に比較する。

比較項目は次とする。

- 対局識別
- 局境界
- 配牌多重集合
- 全ツモ牌
- 全打牌
- ツモ切り／手出し
- 副露種別、actor、target、取得牌、消費牌
- リーチ
- 局結果
- 点棒移動

不一致を生成値へ自動上書きしない。評価用途では修正前成果物を保存する。

### 26.1 不一致の重大度

| 重大度 | 例 | 出力ゲート |
|---|---|---|
| `major` | 対局・選手の取り違え、最終順位または最終持ち点の不一致、局間点数が接続しない不一致 | 閉じる |
| `minor` | 表示文言、公式ポイントの丸め等、rawの牌イベントと点数へ影響しない差 | 開閉に影響させず記録 |

公式側に各局結果が公開されている場合、和了者、放銃者、流局および点棒移動の不一致も`major`とする。ただし、公式情報の粒度が不足して比較不能な項目は不一致ではなく`not_comparable`とする。

### 26.2 重大不一致の解決

`major`を検出した場合は`reasonCode=official_result_mismatch`のレビュー項目を作成し、自動上書きせず次のいずれかを人が選択する。

1. 証拠フレームを確認し、映像認識または状態復元を対象局から再実行する。
2. チーム、選手または試合番号の取り違えを訂正し、対局識別以降を再実行する。
3. 公式値を選手名、最終順位等のメタデータへ採用する。ただしツモ・打牌・副露の生成には使用しない。
4. 公式側の訂正待ちまたは比較不能として、根拠付きで未解決のまま出力を保留する。

`resolution`には選択、採用前後の値、根拠URL、レビュアー、日時および再実行成果物のハッシュを残す。修正後に状態検証、raw検証および公式比較を再実行し、`major`が0件になった場合だけ出力ゲートを開く。

## 27. CLI

提供状況は次のとおりとする。

| 状態 | コマンド |
|---|---|
| 実装済み | `probe`, `schedule fetch`, `identify`, `scan`, `observe-round`, `detect-dora-increases`, `detect-meld-insets`, `extract-meld-contents`, `build-meld-inventory`, `build-kan-windows`, `recognize`, `assemble`, `reconstruct`, `validate`, `export`, `fact-check` |
| 一部実装 | `run`（正規化済み観測manifest以降の再開可能な一括実行） |

最終的に次のインターフェースへ統一する。

```text
mleague-haihu probe VIDEO
mleague-haihu schedule fetch --season 2025-26 --month YYYY-MM
mleague-haihu identify ...
mleague-haihu scan VIDEO --output-dir WORK
mleague-haihu observe-round ...
mleague-haihu detect-dora-increases --frames-dir WORK --fps FPS --output dora.json
mleague-haihu detect-meld-insets --frames-dir WORK --fps FPS --output meld-insets.json
mleague-haihu extract-meld-contents --insets meld-insets.json --output-dir WORK/meld-contents --output meld-contents.json
mleague-haihu build-meld-inventory --observations meld-snapshots.json --output meld-inventory.json
mleague-haihu build-kan-windows --dora dora.json --meld-insets meld-insets.json --output kan-windows.json
mleague-haihu recognize VIDEO ...
mleague-haihu reconstruct VIDEO ...
mleague-haihu validate VIDEO ...
mleague-haihu fact-check VIDEO ...
mleague-haihu export VIDEO ...
mleague-haihu run VIDEO ...
```

現行の`run`は正規化済み観測manifest、出力specおよび元動画を入力とし、`reconstruct`、`validate`、候補`export`、任意の`fact-check`、確定昇格を一括実行する。動画登録から観測manifest生成までの前半工程は、実映像の認識精度確定後に同コマンドへ接続する。

終了コードは次とする。

| code | 意味 |
|---:|---|
| 0 | 成功 |
| 1 | 実行エラー |
| 2 | 入力または設定不正 |
| 3 | `needs_review`あり |
| 4 | 公式情報または画面・HTML形式不一致 |

## 28. 例外処理

次はフェイルクローズする。

- 公式予定HTMLがプロファイルと一致しない
- 対局候補が一意にならない
- 動画プローブまたはデコードに失敗する
- 局境界が接続しない
- 4選手または座席循環順が確定しない
- 合法な状態仮説が0件になる
- raw必須検証に失敗する

認識候補が複数残ること、または探索上限へ到達することは実行例外ではなく、`needs_review`を含む正常な中間成果物とする。探索上限到達時は互換rawの確定出力だけを停止する。

## 29. テスト

### 29.1 単体テスト

- 公式予定キー、チーム正規化、gameId
- 動画メタデータ
- 局表示署名と本場変化
- 手牌枚数候補
- 手牌幾何、牌分割
- 赤5正規化と多重集合差分
- ネームプレート4クラス分類と複数フレーム投票
- 点棒表示からの選手候補
- 通常1枚交換
- チー消費候補
- ポン・大明槓消費
- 手番状態機械
- 河持続変化と重複除去
- レビュー項目の直列化

### 29.2 結合テスト

- 親の配牌、第一ツモ、第一打牌
- 2局を含む短尺動画
- ポンを含む局
- チーを含む局
- 暗槓、加槓、大明槓を含む局
- リプレイ、小窓、観客席を含む通し動画
- 和了、流局および点棒移動
- チョンボ裁定、同一局・同一本場の再競技および罰則sidecar

正解rawは認識実行前に読み込まず、映像のみ成果物を固定した後に比較する。

### 29.3 指標

```text
対局識別正解率
局境界正解率
選手識別正解率
配牌多重集合一致率
ツモ・打牌完全一致率
副露完全一致率
点棒遷移一致率
誤ったconfirmed率
needs_review率
1局完全一致率
```

最優先指標は誤った`confirmed`率とする。

## 30. 実装順序

1. 入力、予定、対局識別、局分割
2. 手牌カット、ネームプレート4クラス、点棒表示
3. 手牌幾何、牌種上位候補
4. 通常手番差分、副露差分、手番状態機械
5. ビーム探索とレビューキュー
6. 局結果、点棒、ドラ、リーチ、カン
7. rawエンコーダーと出力ゲート
8. 通し動画の評価と閾値調整

## 31. 現時点の未解決事項

- 初期4クラスの完全自動ラベル付け精度
- 暗色ネームプレートおよび強い反射への正規化
- 7セグ点棒表示ROIと桁方向の自動較正
- 牌種分類器の学習データと採用モデル
- 複数手番分の観測欠落を許容する探索量
- 河ROIの選手・カメラ別較正
- リプレイと生映像の最終判定
- カンおよび追加ドラの詳細な時刻同期
- パオ役の結果表示と責任者候補を確定する閾値
- アガリ放棄・カード等の裁定テロップ認識範囲
- ビーム幅、確定マージンおよびレビュー閾値
- 2026-27以降のHTML・放送画面変更

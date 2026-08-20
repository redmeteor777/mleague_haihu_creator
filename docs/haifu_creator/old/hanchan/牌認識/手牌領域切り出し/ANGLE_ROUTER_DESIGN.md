# 共通A/B画角判定器の設計

最終更新: 2026-08-15
対応課題: `HAND-001`（依存: `SCAN-001`）、`HAND-002`が定義する採用条件（`../手牌構築/CHECKLIST.md`「アングルA/Bが既知で、対応する画角別ROIを通っている」）が本設計に依存する。

本書はA/B画角判定の設計正本である。画像単独の下位判定器`hand_angle_router.py`と年度別卓線profileに加え、2026-08-15に決定した「対局者・利き手属性・物理ネームプレート角度」を統合する共通上位ルータ`hand_angle_upper_router.py`を実装し、自動仕分けの`participant_nameplate`経路へ接続した。本番牌譜経路への接続、独立実画像評価、学習時ルーティングへの適用は未実施である。

## 1. 配置先の妥当性確認

指示書は候補パスとして`docs/haifu_creator/hanchan/牌認識/手牌領域切り出し/ANGLE_ROUTER_DESIGN.md`を提示していた。既存の役割分担を確認した結果、このパスのままでよいと判断する。

- `../手牌領域切り出し/CHECKLIST.md`（本チェックリスト）は「画像から手牌ROIを切り出す」工程全体（PLAN.mdの**牌切り出し**段）を扱い、既に「A/B画角判定の実装順」節（同ファイル118-126行）でA/B判定を明示的にこの工程の一部として位置づけている。画角判定はROI切り出しより前段だが、ROI切り出し全体の一部であるため、同じ中項目のサブ設計書として置くのが自然である。
- `../手牌長分類/CHECKLIST.md`は画角判定**後**の品質・枚数帯分類（`hand_band.py`が扱う段）の正本であり、画角判定そのものの設計を置く場所ではない。同書はA/B分岐を「入力契約」として参照するだけで、判定ロジック自体は扱わないと明記されている（同ファイル54行）。
- したがって本書は「手牌領域切り出し」チェックリストの子文書とし、「手牌長分類」チェックリストからはリンクのみで参照する。

## 2. 調査結果：既存資産の再利用可否

### 2.1 初版調査時に存在しなかったもの（履歴）

初版設計時に`src/`配下を`seam`・`継ぎ目`・`table_edge`・`卓縁`・`angle_b`等で検索した時点では、次はコード上に存在しなかった。現在は`hand_angle_router.py`と`season_profile.py`へ画像単独のA/B卓線判定を実装済みであり、本項を現在状態として読んではならない。

- 牌山昇降部の開口部の切れ目（seam）を画像から検出する処理
- 卓縁・卓境界線を検出する処理
- アングルA/Bを判別する処理（二値分類・幾何判定のいずれも）
- `angle_b`という文字列を含むコード（コメント・定数名を含め0件）

`tile_faces.py`内の`seam`という語（584-700行付近）は牌列内の**個々の牌同士の境界**（牌を1枚ずつ分割するための内部境界）を指しており、卓の開口部の継ぎ目とは無関係の別概念である。

### 2.2 存在するもの（再利用可能）

- `hand_band.py`の`ANGLE_A_HAND_SEARCH_ENVELOPE`（60-70行）・`ANGLE_A_HAND_SEARCH_GUARD_FRACTIONS`（71行）・`trim_quadrilateral_horizontally()`（74-108行）: アングルAの手牌探索台形を正規化座標の**固定値**として保持し、左右ガード（透視幅10%〜84%）を斜辺上で補間して切る関数。切れ目を**検出**するのではなく、過去の目視較正で得た固定座標を使う。この関数自体（TL/TR/BR/BLの補間ロジック）は画角に依存しない汎用処理であり、そのまま再利用できる。
- `tile_faces.rectify_normalized_quadrilateral()`: 正規化座標の四角形を長方形へ透視補正する。台形→長方形変換はそのまま流用できる。
- `tile_faces.detect_row_geometry()`: 補正済み帯の中で牌行の上下線を検出する。画角に依存しない後段処理として流用できる。
- `hand_band._hand_face_box_in_rectified_band()`（159-189行）: 補正帯内で低彩度・高輝度の牌面連結成分を探す。角度判定そのものではないが、手牌行候補の重心位置を得る手段として流用できる。
- `season_profile.BroadcastVisionProfile`（`season_profile.py`9-146行）・`SeasonProfile`・`get_season_profile()`（153-282行）: 放送映像の季節依存ジオメトリ（正規化ROI、閾値）を一元管理する**既存の確立された仕組み**。`identity_roi`・`river_roi`・`physical_nameplate_quadrilateral`等、本設計が必要とするのと同種の「正規化座標＋閾値」を既に保持している。**重要な発見**: `hand_band.py`の`ANGLE_A_HAND_SEARCH_ENVELOPE`等は、この`BroadcastVisionProfile`の外にある独立したモジュール定数であり、既存の一元管理の仕組みに乗っていない。本設計では新規に3つ目の設定機構を作らず、`BroadcastVisionProfile`を拡張する（詳細は7節）。

### 2.3 プロジェクト側の既存方針との整合

`../手牌領域切り出し/CHECKLIST.md`「A/B画角判定の実装順」（118-126行）に、次の実装順序が既に文章として合意されている。

1. 開口部の継ぎ目と卓境界の幾何検出を先に実装する
2. 上下境界の傾き、左右継ぎ目、台形の遠近方向、手牌行候補の重心位置からA/Bプロファイル一致度を計算する
3. 一致度の差が十分なら幾何判定だけでA/Bを決める。差が小さい場合は`angle_unknown`とする
4. 幾何判定だけで不足する場合に、広い元フレームを入力とするA/B二値分類モデルを追加する
5. 分類モデルも不確実ならA/B両プロファイルで切り出し、手牌行の幾何スコアが明確に高い側を採用する

これは初版時点の実装順であり、画像単独の下位判定器まで実装された。B短手牌診断と左利き選手という事前条件を踏まえ、本番の主判定順は8.0節へ改訂済みである。既存文書の「`angle_unknown`」は`not_a_hand`へ統合する。

## 3. Before / After

**Before**: `hand_band.build_hand_band_model_input()`は、入力画像が実際にどちらの画角かを判定せず、常にアングルAの固定探索台形（`ANGLE_A_HAND_SEARCH_POLYGON`）を適用する。アングルB画像は、たまたま`detect_row_geometry`が失敗すれば`needs_review`に落ちるが、これは意図された判定ではなく偶然の副作用である。座席位置・卓構図がアングルAに近い一部のアングルB画像は、誤ったROIのまま枚数帯分類へ進み得る。

**After**: 元フレームは共通A/B画角判定器を最初に通る。判定器は`angle_a`・`angle_b`・`not_a_hand`のいずれかと、判定根拠（検出した継ぎ目・境界線・信頼度）を返す。`angle_a`/`angle_b`の場合のみ、対応する画角別プロファイルでROI生成へ進む。`not_a_hand`の場合はそれ以降の処理（品質分類・枚数帯分類）を実行しない。学習・自動仕分け・本番推論はすべて同じ判定器を呼び、判定ロジックの重複や乖離が発生しない。

## 4. 処理フロー

```text
元スナップショット（480x270想定、解像度はクラス条件にしない）
  │
  ▼
[共通A/B画角判定器]  ← 本設計の対象
  │
  ├─ not_a_hand ─────────────────────────────→ 終了（後段を実行しない）
  │
  ├─ angle_a ─→ アングルA用ROIプロファイルで切り出し・透視補正
  │                          │
  └─ angle_b ─→ アングルB用ROIプロファイルで切り出し・透視補正
                             │
                             ▼
                   共通length_row_rgb相当（hand_band.py既存）
                             │
                             ▼
                   共通品質分類（valid_hand / not_a_hand / exclude）
                             │
                        exclude → exclude_a または exclude_b
                             │
                        valid_hand
                             ▼
                   共通枚数帯分類（13–14 / 10–11 / 7–8 / 4–5 / 1–2）
                             │
                             ▼
                   最終13クラス（count_10_11_a等）
```

`not_a_hand`は判定器の入口と品質分類の出口の2箇所に現れる。8節で一本化の扱いを定義する。

## 5. 公開API案

新規モジュール`src/mleague_haihu_creator/hand_angle_router.py`（配置理由は6節）。

```python
from dataclasses import dataclass
from typing import Literal

import numpy as np

AngleClass = Literal["angle_a", "angle_b", "not_a_hand"]

NotAHandReasonCode = Literal[
    "seam_not_detected",
    "geometry_matches_neither_profile",
    "geometry_matches_both_profiles",
    "unsupported_frame_format",
    "hand_region_off_screen_or_occluded",
]


@dataclass(frozen=True)
class LineEvidence:
    detected: bool
    # Normalized (0-1) endpoint coordinates in the ANGLE_A/B envelope's own
    # coordinate space, not raw pixels. None when detected is False.
    start: tuple[float, float] | None
    end: tuple[float, float] | None
    # Per-line confidence contribution, independent of the final angle score.
    strength: float


@dataclass(frozen=True)
class HandRowCentroidEvidence:
    detected: bool
    # Normalized centroid within the full frame, not within a cropped band.
    centroid: tuple[float, float] | None
    strength: float


@dataclass(frozen=True)
class AngleRouterEvidence:
    left_seam: LineEvidence
    right_seam: LineEvidence
    upper_boundary: LineEvidence
    lower_boundary: LineEvidence
    hand_row_candidate: HandRowCentroidEvidence


@dataclass(frozen=True)
class AngleRouterResult:
    angle_class: AngleClass
    # Margin-derived score in [0, 1] from geometric evidence agreement.
    # This is NOT a calibrated ML probability in stage 1-3 (see 9節).
    confidence: float
    evidence: AngleRouterEvidence
    profile_version: str
    reason_code: NotAHandReasonCode | None  # populated only when not_a_hand


def detect_table_geometry(rgb: np.ndarray, *, profile: "AngleGeometryProfile") -> AngleRouterEvidence:
    """Pure function. Locates seams/boundaries/hand-row centroid. No I/O."""


def route_camera_angle(
    rgb: np.ndarray, *, profile: "AngleGeometryProfile"
) -> AngleRouterResult:
    """Pure function combining detect_table_geometry() and scoring.

    Single entry point used identically by training, auto-sort, and
    production inference. No file I/O, no image copying/moving.
    """
```

- 上記は現在実装済みの**画像単独の下位判定器**である。初版では学習・自動仕分け・本番推論の唯一の入口とする予定だったが、8.0節の本番方針決定後は、対局者成果物と選手属性完全性ゲートを受け取る上位の共通ルータを別途実装し、その内部から必要な画像幾何部品だけを呼ぶ。本番利用箇所が`route_camera_angle()`を直接呼んで事前条件を迂回してはならない。
- 上位ルータの入力には、少なくとも未修正の`opening_participants`成果物、シーズンを明示した選手属性マスタ、元RGB画像、`BroadcastVisionProfile`を含める。公開関数名・戻り値拡張は実装チケットで確定する。
- 学習時に上位ルータを適用するかは未決定である。適用する場合も個別ツールが独自判定を書かず、同じ上位共通ルータを使う。
- `profile`引数は`season_profile.SeasonProfile.broadcast_vision`から取得する（7節）。判定器自身がプロファイルを保持しない。
- 副作用なし。ファイルコピー・移動・削除を一切行わない（指示書「特に確認してほしい設計上の論点」への回答は8節）。

## 6. 配置先モジュールの判断

指示書の論点「既存`hand_band.py`へ追加するか、独立モジュールへ分けるか」への回答: **独立モジュール`hand_angle_router.py`に分ける**。

理由:

1. 入力契約が異なる。`hand_band.py`の全関数は「手牌候補として既に大まかに切り出された領域」を前提とする（`quality_row_rgb()`は`detect_hand_row()`の出力box、`length_row_rgb()`は固定探索台形が対象）。画角判定は逆に**まだ何も切り出していない元フレーム全体**を入力とし、卓全体の構図を見る必要がある（指示書4節「手牌ROIだけを入力にせず、卓、手牌位置、左右余白を含む構図を特徴として使う」）。入力契約が異なる処理を同一ファイルへ混在させると、`hand_band.py`の「教師フォルダへ格納する画像は元スナップショット」という既存契約（同ファイル30-43行）の説明が破綻する。
2. 既存の分割方針と整合する。`hand_vision.py`（粗いフィルタ）・`tile_faces.py`（行ジオメトリ・牌分割）・`hand_band.py`（品質・枚数帯分類）は、それぞれ異なるパイプライン段を担う独立モジュールとして既に分かれている。画角判定は「元フレーム→画角別ROI」という新しい段であり、同じ粒度で独立させるのが一貫している。
3. 依存方向が単純になる。`hand_angle_router.py`は`tile_faces.rectify_normalized_quadrilateral`等の下位ユーティリティにのみ依存し、`hand_band.py`側が`hand_angle_router.py`をimportして`build_hand_band_model_input()`の前段に置く形にできる。逆方向（`hand_band.py`が肥大化し画角判定を内包する）にすると、将来`hand_band.py`単体を差し替える際に画角判定まで巻き込まれる。

## 7. 設定値の一元管理（SeasonProfile統合）

指示書の論点「2026–27以降の画面変更をSeasonProfileでどう吸収するか」への回答: **`season_profile.BroadcastVisionProfile`を拡張する。新しい設定機構は作らない。**

現状、`hand_band.ANGLE_A_HAND_SEARCH_ENVELOPE`等はモジュールレベル定数であり、`BroadcastVisionProfile`（`identity_roi`・`river_roi`・`physical_nameplate_quadrilateral`等、同種の正規化ジオメトリを既に保持する既存クラス）の外にある。これは本設計以前からの既存の不整合であり、本設計のスコープでは新規追加分（角度判定用の継ぎ目・境界線ジオメトリ）だけを`BroadcastVisionProfile`側へ追加し、既存の`ANGLE_A_HAND_SEARCH_ENVELOPE`自体の移設は行わない（10節「変更してはいけない範囲」）。ただし後続チケットでの統合（旧定数を`BroadcastVisionProfile`のフィールドとして再定義し、`hand_band.py`側は`get_season_profile()`経由で参照する）を推奨事項として明記する。

追加するフィールド案（`AngleGeometryProfile`という新しいdataclassを`BroadcastVisionProfile`の1フィールドとして追加、既存フィールドとの命名衝突を避ける）:

```python
@dataclass(frozen=True)
class AngleGeometryProfile:
    profile_version: str
    angle_a_envelope: tuple[tuple[float, float], ...]  # 既存ANGLE_A_HAND_SEARCH_ENVELOPEと同形
    angle_a_guard_fractions: tuple[float, float]
    angle_b_envelope: tuple[tuple[float, float], ...]  # 未定。8.2節で採取方針を述べる
    angle_b_guard_fractions: tuple[float, float] | None
    seam_search_band: tuple[float, float, float, float]  # 継ぎ目探索の正規化ROI
    minimum_seam_strength: float
    minimum_angle_margin: float  # angle_aとangle_bのスコア差がこれ未満ならnot_a_hand
```

`BroadcastVisionProfile`へ`angle_geometry: AngleGeometryProfile`フィールドを追加し、`_PROFILES["2025-26"]`のコンストラクタ呼び出しへ実値を渡す。`get_season_profile(season)`は変更しない（既存のシーズン非対応拒否の挙動をそのまま利用できる）。

2026-27シーズンで画面構成が変わった場合、`_PROFILES`へ新しいシーズンキーを追加し、`angle_geometry`を含む全フィールドを再定義することが既存の`get_season_profile`の設計により強制される（未定義シーズンは`ConfigurationError`）。本設計はこの既存の強制力にそのまま乗る。

## 8. A/B/not_a_hand判定規則

### 8.0 本番判定の前提ゲート（2026-08-15追記）

本書の初版は画像の卓ジオメトリだけからA/Bを判定する構成を中心に設計した。その後の実画像診断で、`_b`フォルダの13–14枚には反応する一方、同フォルダの7–8枚・4–5枚をAまたは`not_a_hand`へ出力した。当初これを短手牌依存の失敗と説明したが、A/B判定は枚数を参照せず、物理ネームプレート判定でも当該13件中12件がA方向となったため、その説明を撤回する。枚数帯と画角は独立した分類軸であり、人手フォルダ名は正式な画角Ground Truthではない。また、放送上のアングルBは左利き選手への撮影対応であり、2025-26とその直前シーズンの確認範囲では鈴木大介選手だけが対象であるという、画像外の強い事前条件が得られた。

このため、本番判定は次の順序へ改める。共通上位ルータと自動仕分け経路までは実装済みだが、本番牌譜経路は未接続である。`route_camera_angle()`自体は画像単独の下位判定器として残る。

1. `opening_participants`成果物を独立ゲートで検証し、東1局下部パネル由来の4氏名が一意に解決していることを必須にする。ゲートが閉じた場合はA/B判定へ進まない。
2. 4氏名を選手属性マスタへ照合する。実装に`鈴木大介`という氏名を直書きせず、`leftHanded`または将来定義する`angleBEligible`属性を参照する。
3. 当該シーズンのB対象選手が同卓していなければ`angle_a`を返す。
4. B対象選手が同卓している場合だけ、元フレーム中の卓上物理ネームプレートの長辺角度・位置・遠近方向を測る。
5. 物理プレートがBプロファイルへ一致した場合だけ`angle_b`、Aプロファイルへ一致した場合は`angle_a`、見切れ・遮蔽・拮抗時は`not_a_hand`を返す。

B対象選手が同卓する半荘でも、他3選手の手牌画面はAになり得るため、選手属性だけで全フレームをBにしない。B判定は「B対象者が同卓」かつ「物理ネームプレートがB角度」のAND条件である。

選手属性マスタの欠落は右利きを意味しない。否定条件に利用するには、当該シーズンの全選手の利き手属性が確認済みであるか、B対象者一覧が完全であることを機械判定できる来歴・更新状態が必要である。現行`PLAYER_ATTRIBUTES.json`は参考データであり、この完全性ゲートは未実装である。

物理ネームプレート判定では文字列・チーム色を使わず、年度別`BroadcastVisionProfile`に保持する正規化ROIと幾何を使う。下部4人パネルは参加者取得用、卓上物理ネームプレートは角度取得用であり、役割を混同しない。

既存の卓4辺・継ぎ目scoreは、ネームプレート角度検出の診断とROI切り出しの補助に残す。ただし、本番で物理プレートが不明な画像を卓線scoreだけでBへ昇格させない。学習時にこの事前ゲートを適用するかは未決定だが、適用する場合は本番と同じ共通APIを使い、学習専用の別判定を作らない。

### 8.1 not_a_handとexcludeの境界（指示書の要求どおり実装）

- 画角判定器が卓構図（継ぎ目・境界線）を確認できない、またはA/B両プロファイルに同程度に一致する／どちらにも一致しない → `not_a_hand`（判定器の出力）。後段の品質・枚数帯分類は実行しない。
- 画角は判定できるが、手・指・袖・ユニフォーム・倒牌・副露途中・打牌途中のスキマ等により手牌画像として不適切 → 画角判定器は`angle_a`または`angle_b`を返し、後段の品質分類が`exclude_a`/`exclude_b`を返す。判定器自体はexclude判定を行わない。
- 画角を判定でき、手牌も正常 → `angle_a`/`angle_b`→ 枚数帯分類。

この境界は指示書の要求と一致しており、実装上は「画角判定器のnot_a_hand」と「品質分類器のnot_a_hand（`QUALITY_CLASSES`の既存クラス）」という**同名だが異なる段の出力**が生じる。呼び出し側（`hand_band.build_hand_band_model_input`相当の統合関数)は、画角判定器がnot_a_handを返した時点で品質分類を呼ばず、最終出力の`predictedBand`に`not_a_hand`をそのまま使う。両者の`reason`は結合して保存し、どちらの段で`not_a_hand`と判定されたかを区別できるようにする（`stage: "angle_router"` or `"quality"`をJSONへ残す）。

### 8.2 unknownを設けない設計（指示書の要求どおり）

既存チェックリストの「A/B画角判定の実装順」は`angle_unknown`という中間状態に触れていたが、指示書は`unknown`クラスを禁止している。本設計では次のように統合する。

- 幾何証拠が不足、またはA/Bが拮抗する場合は、既存文書の`angle_unknown`に相当する状態をすべて`not_a_hand`（`reason_code`で原因を区別）として扱う。
- これにより出力は3値に固定される。下流（`hand_band.py`・`recognize_hand_frames`等）は「A/B確定」か「後段を実行しない」かの2分岐だけを扱えばよくなり、`angle_unknown`という第4の状態を各利用箇所が個別に処理する必要がなくなる。

### 8.3 二択を強制しない（指示書の要求どおり）

`route_camera_angle()`は必ずどちらかを選ぶmax-margin方式ではなく、`minimum_angle_margin`（`AngleGeometryProfile`のフィールド）未満のスコア差なら`not_a_hand`（`reason_code="geometry_matches_both_profiles"`または`"geometry_matches_neither_profile"`）を返す。

## 9. 幾何特徴・検出方法（段階1〜3、指示書2節への回答）

機械学習を使わない幾何判定（実装順1-3相当）で最低限使う特徴:

1. **左右継ぎ目**: 牌山昇降部の開口部境界。暗い縦方向の線分として、既存の`_hand_face_box_in_rectified_band`と同様のHSV輝度・彩度条件（低輝度・低彩度の帯）をエッジ検出（Cannyまたは`tile_faces.py`が既に持つエッジ積分手法の再利用）と組み合わせて探す。単一ピクセル・固定色に依存しない（指示書の禁止事項）。
2. **上下境界線（既存の「ピンク線」相当）**: 卓手前の帯を区切る2本の線。既に`ANGLE_A_HAND_SEARCH_ENVELOPE`で定義済みの上下エッジ形状を、固定値ではなく検出結果として得る。
3. **境界線の傾き方向**: チェックリスト既述の通り、A/Bで長い境界線の傾き方向が大きく異なることが有力な判別材料（`../手牌領域切り出し/CHECKLIST.md`121行）。傾きの符号だけでも一定の判別力を持つと想定されるため、最初のスコアリング項に含める。
4. **台形の遠近方向**: 左右継ぎ目の収束方向（左右どちらが手前/奥か）。
5. **手牌行候補の重心位置**: `_hand_face_box_in_rectified_band`相当の処理を画面全体（透視補正前）に緩く適用し、白い牌面らしき成分の重心が画面のどちら寄りかを見る。

スコアリングは各証拠に`strength`（0-1）を持たせ、`angle_a`用プロファイルとの整合度・`angle_b`用プロファイルとの整合度をそれぞれ加重和で計算し、`confidence = |score_a - score_b|`をmarginとして正規化する。重みの初期値はプレースホルダとし、8.4節の合成テストおよび段階2診断で調整する。**この重みは`AngleGeometryProfile`が持つフィールドとして一元管理し、コード中に散らばらせない。**

### 9.1 誤反応要因への配慮（既存文書と同じ考慮を流用）

- 手・牌山で継ぎ目の一部が隠れた単一フレームを即失敗にしない（既存文書99行の方針を判定器にも適用）。残存する境界線分だけからでも部分スコアを計算できる設計にする（指示書「特に確認してほしい設計上の論点」の1つ目・2つ目への回答: 片側の継ぎ目しか見えない場合も、`strength`を下げた上でスコアリングに使ってよい。ゼロか百かの二値にしない）。

## 10. 各利用箇所との接続

次表は初版の接続案を、8.0節の決定に合わせて更新したものである。個別に判定ロジックを複製しない。

| 利用箇所 | 現状 | 変更内容 |
|---|---|---|
| 教師データ前処理 | `hand_band.build_hand_band_model_input()`が常にアングルAを仮定 | 上位ルータを学習時にも使うかは未決定。使用する場合は本番と同じ共通APIを呼ぶ |
| モデル学習（`train_hierarchical_hand_band_classifier.py`） | `training_root/<band>/`から直接読む | 画角別サブディレクトリ（`training_data/hand_band/count_13_14_a`等、既に正本で定義済み）ごとに対応するプロファイルで特徴抽出する |
| 自動仕分け（`classify_hand_candidates_hierarchical.py`） | 画角を判定せず単一プロファイル | 学習時適用方針の決定後、上位共通ルータを使用して`_a`/`_b`付き出力へ移行する |
| 本番`recognize`経路（`hand_recognition.py`） | 未接続（`HAND-001`未解決事項） | 検証済み`opening_participants`・選手属性完全性・物理ネームプレート角度を受ける上位共通ルータを必須経路とする。画像単独判定器を直接呼ばない |
| 動画スナップショット抽出 | 画角を区別しない | 抽出時点では判定せず、元スナップショットのまま保存する（判定は下流の共通APIに一本化し、抽出時点で重複判定しない） |
| 診断・評価ツール | 個別に目視 | `route_camera_angle()`の出力を読むだけで、独自の画角判定ロジックを実装しない |
| コンタクトシート・overlay生成 | なし | 判定結果（`evidence`）を描画するだけとし、diagnostic側で再判定しない（指示書の要求） |

## 11. テスト戦略

1. **合成データ単体テスト**（段階1相当）: 既知の継ぎ目位置・境界線傾きを持つ合成画像（`np.zeros`ベースに直線を描画したもの）でA用・B用それぞれのプロファイルに対し正しい`angle_class`が出ることを検証する。境界線の一部を隠した合成画像でも部分スコアが機能することを検証する。証拠がどちらにも一致しない合成画像で`not_a_hand`になることを検証する。
2. **既存A/B仕分け済み画像による回帰**（段階2相当、診断専用）: `training_data/hand_band/`の`_a`系・`_b`系フォルダ、および`tmp/hand_label_material/sort_by_count/b_side/`（アングルB候補、移行前資産）に対し予測を実行し、既存の人手ラベルとの診断的一致率を出す。これは正式精度ではなく診断（`SORTING_ACCURACY_EVALUATION.md`と同じ区分規律に従う）。
3. **凍結評価**（段階3相当）: 動画単位で分離した凍結評価集合（`frozen_evaluation/`の既存方針、セミファイナル/ファイナル区分）で正式精度を測る。学習・閾値調整に使った動画を評価分母へ入れない。

## 12. 評価データ分離方針

- 学習・閾値較正に使った動画または対局は、そのまま未見評価の分母に入れない（指示書の要求）。分離単位は画像ではなく**動画または対局**とする（同一shotの近接フレームが学習側と評価側に跨がることを防ぐため）。
- アングルBはサンプルが少ない（40人中1人）ため、閾値較正用と凍結評価用を同じ登板対局から取ると事実上分離できない可能性がある。この制約は14節の限界として明記し、対局単位の分離が本当に可能かはサンプル収集完了後に再確認する。

## 13. 段階別Done条件・停止条件

以下は画像単独の幾何判定器を診断・較正する段階表として残す。本番A/B確定の昇格条件は、8.0節の参加者・属性・物理ネームプレートを含む上位ルータについて別途定義する必要があり、画像単独の表を満たしただけでは本番昇格しない。

| 段階 | Done条件 | 次段階へ進めない停止条件 |
|---|---|---|
| 1. 合成テスト | 継ぎ目・境界線の合成パターンに対し、単体テストが全件成功する | 合成テストが不安定（同じ入力で結果が揺れる）場合は幾何抽出ロジックを見直す |
| 2. 既存仕分け済み画像診断 | `_a`系・`b_side`（診断専用）に対する診断的一致率が算出され、誤判定傾向が分類される | 診断的一致率がおおむね偶然水準（クラス比率から期待される値）を超えない場合、幾何特徴の選定から見直す。**具体的な数値基準はユーザー判断が必要（15節）** |
| 3. 凍結評価 | 動画単位で分離した凍結集合で、confusion matrix・precision/recall/F1が算出される | `not_evaluable`が評価集合の大半を占める場合、または特定条件（供託あり等）で系統的に悪化する場合は本番接続を保留する |
| 4. 自動仕分け経路への診断接続 | `predictions.json`へ`angle_class`が追加され、`tmp/hand_band_auto_sort/`のフォルダ名が`_a`/`_b`分岐する | 3の基準未達なら接続しない |
| 5. 本番経路への機能フラグ付き接続 | `recognize`に機能フラグ（既定OFF）で接続され、フラグON時のみ動作する | 3の基準未達、またはフラグOFF時の既存回帰テストが1件でも変化する場合は接続しない |
| 6. 機能フラグOFFとの回帰確認 | フラグOFF時に既存の全テスト・既存精度指標が変化しないことを確認する | 変化がある場合は既定経路への昇格を保留する |
| 7. 既定経路への昇格 | 3の基準を満たし、6の回帰確認が通っている | 未達なら昇格しない |

具体的な数値基準（段階2・3の合格ライン）は本書では確定しない。指示書の指示（「数値基準は勝手に確定せず、誤判定コストを説明した上で候補値として提示する」）に従い、15節でユーザー判断事項として提示する。

## 14. 既知の限界

- アングルBの実サンプルは現時点でごく少数（40人中1人、鈴木大介選手の登板対局のみ）。幾何閾値の較正自体がこの1選手のデータに過適合するリスクがある。他の左利き選手が将来加入した場合の汎化は未検証。
- 継ぎ目・境界線検出は照明条件・カメラの微妙な設置ズレに影響され得る。放送日・スタジオ差による頑健性は合成テストだけでは確認できない。
- `minimum_angle_margin`等の閾値は初期値をプレースホルダとしており、実データでの較正が段階2以降で必要。
- 供託リーチ棒・下段顔アイコン等、既存文書が挙げる誤反応要因が画角判定にも影響し得るかは未検証（既存文書はROI切り出し段のみで検証済み）。

## 15. 実装対象ファイル候補

- 新規: `src/mleague_haihu_creator/hand_angle_router.py`
- 変更: `src/mleague_haihu_creator/season_profile.py`（`AngleGeometryProfile`追加、`BroadcastVisionProfile`へのフィールド追加、`_PROFILES["2025-26"]`への実値追加）
- 変更: `src/mleague_haihu_creator/hand_band.py`（`build_hand_band_model_input()`の先頭で`route_camera_angle()`を呼ぶよう変更。ただし本設計フェーズでは変更しない。実装チケットでのみ変更する）
- 新規テスト: `tests/test_hand_angle_router.py`
- 変更対象外（後続チケット）: `tools/train_hierarchical_hand_band_classifier.py`・`tools/classify_hand_candidates_hierarchical.py`・`src/mleague_haihu_creator/hand_recognition.py`

## 16. 変更してはいけない範囲（本設計フェーズ）

- コード変更なし。本書はMarkdownのみを追加する。
- `hand_band.py`の`ANGLE_A_HAND_SEARCH_ENVELOPE`等の既存定数は変更・移設しない（統合は後続チケットの推奨事項に留める）。
- `training_data/hand_band/`・`tmp/hand_label_material/sort_by_count/`配下の画像は移動・変更しない。
- 既存モデル（`hierarchical_hand_band_classifier_20260811.joblib`等）は変更しない。
- `tools/classify_hand_candidates_hierarchical.py`・`tools/train_hierarchical_hand_band_classifier.py`は変更しない。

## 17. 未決事項とユーザー判断が必要な事項

1. **段階2・3の合格ライン（数値基準）**: 診断的一致率・precision/recall/F1のどの水準を「幾何判定だけで十分」「分類モデルが必要」の分岐点にするか。指示書は「誤判定コストを説明した上で候補値として提示する」ことを求めているが、A→B誤ルーティングとB→A誤ルーティングでコストが非対称かどうか（例: Bを間違ってAへ流すと誤ったROIで枚数帯を誤分類するが、Aを誤ってBへ流した場合の実害の大きさ）はドメイン判断が必要であり、本書では提示のみに留め確定しない。
2. **`AngleGeometryProfile`を`BroadcastVisionProfile`へ統合するタイミング**: 本設計は新規追加分だけを統合し、既存の`ANGLE_A_HAND_SEARCH_ENVELOPE`の移設は後続チケット送りとした。今回の実装チケットに含めるか、別チケットに分けるかはユーザー判断を要する。
3. **アングルBサンプル収集の完了基準**: `../手牌領域切り出し/CHECKLIST.md`「アングルBのサンプル収集」節が定める収集方針に、量的な完了基準（最低件数等）がまだない。段階2診断に着手できる最低サンプル数を決める必要がある。
4. **機能フラグの名称・既定値・格納場所**: 段階5で使う機能フラグの具体的な実装方式（CLI引数か設定ファイルか）は本書で決めていない。
5. **左右継ぎ目が完全に隠れた場合の扱い**: 9.1節で「片側だけでもスコアリングに使う」と方針化したが、両側とも完全に隠れた場合に上下境界線・重心だけで判定を続けるか、無条件で`not_a_hand`にするかは、実データでの誤判定傾向を見てから決めるべきであり、本書では確定しない。

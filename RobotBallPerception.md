# B-Human のボール・ロボット検出と bbox の後処理（Code Release 2026）

## 問い

B-Human はボールとロボットをどのようなモデルで検出しているか。論文（B-Human '26）には「K1 のカメラは画角が広いので、YOLOX の bbox をそのまま位置推定に使わず、ボール位置を反復的に補正している」とある。実装では bbox をどう扱っているか。

## 結論

- 検出器は **YOLOX-Nano**（2 クラス: `ball`, `robot`）を 1 本だけ使い、ボールとロボットを同時に検出する。
- ボールで実際に効いている補正は次の 3 つだけ。
  - 画像の端で切れたボールの中心を、見かけの半径から逆算する反復（3 回）
  - 見かけの大きさによる誤検出の除去
  - フィールド外のボールの除外
- 画角の広さによる楕円の歪みを補正するコードはあるが、**未完成のまま無効**（`#define ESTIMATED_BALL 0`）。切れていないボールは bbox の中心をそのまま使う。
- ロボットは、bbox の中心が「身長の半分の高さ」に当たると仮定して足元の x を求め直す。距離は bbox の下端から出す。さらに左右の対称化、奥行き 125mm の押し出し、ユニフォームの色判定を行う。
- 投影の計算はすべてピンホールカメラのモデルで、カメラ行列（頭の姿勢）を使う。

対象のコードは `Src/Modules/Perception/MultiPerceptors/RobotBallPerceptor.{h,cpp}` です（コミット `2e3374ba Code Release 2026` 以降、変更はありません）。

---

## 1. 検出モデル

`Config/NeuralNets/RobotBallPerceptor/ball_robot_{544,640}.onnx`

ONNX のグラフを解析した結果は次のとおりです。PyTorch 2.12 から書き出したもので、パラメータ数は約 89 万です。公式の YOLOX-Nano は 80 クラス版で約 91 万なので、出力層を 2 クラスにした分の差と一致します。

| 部位 | 中身 |
|---|---|
| Stem | Focus（画素を 4 分割して 12ch）→ 3x3 Conv で 16ch |
| Backbone | CSPDarknet。チャネル数は 32→64→128→256。3x3 の畳み込みは depthwise + 1x1。ボトルネックの数は各段 1/3/3/1（depth 0.33、width 0.25） |
| SPP | MaxPool 5/9/13 |
| Neck | PAFPN（nearest Resize ×2） |
| Head | stride 8/16/32 の分離ヘッド（幅 64）。cls 2、reg 4、obj 1 |
| 活性化 | SiLU。BatchNorm は Conv に畳み込み済み |
| 出力 | `[1, N, 7]` = `[x, y, w, h, obj, ball, robot]`。N は 544 入力で 6069、640 入力で 8400 |

- obj と cls には sigmoid がかかった状態で出力される。grid/stride による座標の復元はグラフに入っておらず、C++ の `extractPredictions()` で行う。
- 前処理は BGR、0〜255 で正規化なし。画像は縮小せずに正方形の左上に置き、余りを 114 で埋める（YOLOX 公式の `preproc` で倍率 1 の場合と同じ）。
- `ball_robot_544` と `ball_robot_640` は重みが同じで、入力サイズだけが違う。`*_old` も構造は同じだが、重みが違う（学習し直す前のもの）。
- 実機（Jetson Orin NX）では ONNX Runtime の TensorRT EP を FP16 で使う。PC では CPU で実行する。

### 検出の後処理（ボールとロボット共通）：`extractPredictions()`

- スコアは `obj × cls`。`boxConfidenceThreshold = 0.45` を超えたクラスのうち、最大のものを採用する。
- クラスごとに NMS をかける（`iouThreshold = 0.5`）。
- 結果は `usefulPredicts` に入り、スコアの高い順に並ぶ。

---

## 2. ボールの bbox の扱い：`writeBallPercept()`

### 2.1 使うボールを 1 つ選ぶ

`usefulPredicts` の中から、次の条件を満たす最初の（＝スコアが最大の）`ball` を使う。

- 中心と下端が有限の値である。
- FieldBoundary が有効なら、bbox の下端が境界線より下にある（フィールド外のボールを除く）。

中心が画像の外にあるものも捨てる。

### 2.2 楕円による中心推定（無効）

`#if ESTIMATED_BALL == 1` で囲まれている。

- **考え方:** 画角が広いと、球は画像の端に行くほど光学中心から外向きに伸びた楕円に写る。そのため bbox の中心と球の本当の中心の写る位置がずれる。
- **手順:**
  1. bbox から楕円を作る。
  2. 光学中心を通る線の上で、楕円の両端を求める。
  3. 両端へ向かう 2 本の光線がなす円錐の角度から、球の中心の方向と距離（`半径 / tan(半角)`）を出す。
- **現状:** 両端を画素から精密に求めるはずの `improveBallExtrema()` は、デバッグ画像に点を打つだけ。呼び出し側も `// TODO: do something` のまま。パラメータ `distanceForBallCenterEstimation`（200）は、条件の `|| true` で意味がなくなっている。

### 2.3 反復補正（有効）

```cpp
radiusPx = 0.5f * max(width, height);
for(i = 0; i < 3; ++i) {
  imageToRobotHorizontalPlane(center, ballRadius, ...)   // 高さ = ボール半径の水平面に投影
  calculateBallInImage(relativePoint, ..., ball)          // その位置にボールがあるときの画像上の円
  if(bbox が右端 ±3px に接している)  center.x = topLeft.x + ball.radius;
  if(bbox が下端に接している)        center.y = topLeft.y + ball.radius;
  if(bbox が左端に接している)        center.x = bottomRight.x - ball.radius;
  if(bbox が上端に接している)        center.y = bottomRight.y - ball.radius;
}
```

- **端で切れたボール:** bbox が見えている部分だけを囲むので、中心がずれる。次を 3 回繰り返して、位置と見かけの半径が互いに合う点に近づける。
  1. 今の中心の位置にボールがあるとしたときの、見かけの半径を計算する。
  2. 切れていない側の辺から、その半径だけ内側を新しい中心にする。
- **端に接していないボール:** `center` は書き換わらず、3 回とも同じ計算になる。この場合のループの役割は、次の大きさチェックで使う `ball.radius` を求めることだけ。
- **使っている関数:** `Projection::calculateBallInImage`（`Src/Tools/Math/Projection.cpp`）は、カメラの高さと距離から、球の上端と下端に接する 2 本の光線を求める。その画像上の点の中点と半分の幅を、円の中心と半径として返す。

### 2.4 大きさチェック

期待される半径を `r`（2.3 の `ball.radius`）として、bbox から測った半径 `radiusPx` が次の範囲に入らなければ捨てる（デバッグ描画では赤枠）。

```
r ± (ballPixelRadiusFactor·r + ballPixelRadiusBaseOffset) = r ± (0.5·r + 2px)
```

### 2.5 フィールド上の位置にする

`theMeasurementCovariance.transformPointWithCov(center, ballRadius, …)` を使う。中心の画素を高さ＝ボール半径の平面に投影して、ロボット相対の位置と共分散を出す。共分散の決め方は 4 章を参照。結果は `BallPercept` に入り、BallModel（カルマンフィルタ）で使われる。

---

## 3. ロボットの bbox の扱い

### 3.1 誤検出の除去：`filterPredictions()`

| チェック | 中身 | 狙い |
|---|---|---|
| 形が壊れている | `right <= left` または `bottom <= top` | — |
| 地面に投影できない | bbox の下端の中央を地面に投影できない | — |
| 小さすぎる | 同じ足元の位置にあるボールの見かけの半径を `r` として、`w·h < 4r² × minObstacleToBallRatio(3)` | 遠くの小さなノイズや、ボールを robot と誤検出したものを除く |
| 自分の体 | bbox の下端に沿って 10 か所（`numOfBodyContourSamples`）で BodyContour の上端までの高さを測る。合計が `10 × bbox の高さ × 0.5`（`minRatioAboveBodyContour`）に満たなければ捨てる | 自分の脚や腕の誤検出を除く |

コメントには「Clamp bounding box to image borders」とあるが、実際は `int` にキャストしているだけで、画像の範囲に収める処理はしていない。

### 3.2 フィールド上の座標にする：`writeRobotPercept()`

1. **画像の下端に接しているものは捨てる**（`bottomY >= height - 1`）。足元が見えず、距離が決まらないため。
2. **転倒判定:** `fallen = (w > h)`。コードにも "This can often be wrong" とある。
3. **足元の x を補正する。** 画角が広くカメラも傾いているので、立っているロボットは画像上で斜めに写り、bbox の下端の中央はロボットの真下にならない。
   - bbox の中心が、3 次元で「ロボットの高さの半分」に当たると仮定する。K1 は 950/2 = 475mm、T1 は 1180/2 = 590mm。
   - 頭が切れている場合（`topY == 0`）は、肩の高さの半分を使う。肩の高さは K1 が 790mm、T1 が 960mm。
   - bbox の中心を通る光線を、その高さの水平面と交わらせる。交点の xy がロボットの真下の地面の点になる。
   - その地面の点を画像に投影し直したときの **x だけ**を採用する。y は元の bbox の下端を使う。高さの仮定がずれると距離が大きくずれるので、距離には足元の y を使うと考えられる（コード上は "less trouble with outliers" とだけ書かれている）。
   - (補正後の x, 下端 y) を `transformPointWithCov(…, z = 0)` で `center` と `covariance` にする。
4. **左右の幅を対称にする**（倒れていない場合のみ）。補正後の中心から左端・右端までの距離のうち短い方に合わせて、もう片方の端を寄せる。
5. **左右の端を地面に投影する**（`imageToRobot`）。結果が `left` と `right` になる。
6. **細すぎるものを広げる。** `center` から `left`・`right` までが 100mm 未満なら、100mm まで広げる。`left == right` のものは捨てる。
7. **奥へずらす。** `center`・`left`・`right` を、カメラから遠ざかる方向へ `robotDepth`（K1・T1 とも 125mm）だけ延ばす。ここまでで求めたのは手前の面なので、体の中心へ寄せるため。
8. **ユニフォームの色を判定する**（倒れていない場合のみ）。3.3 を参照。倒れている場合は `unknown`。
9. 画像上の bbox を `topLeftInImage` と `bottomRightInImage` に保存する。

### 3.3 ユニフォームの色の判定：`JerseyClassifierProvider`

`Src/Modules/Perception/PlayersPerceptors/JerseyClassifierProvider.cpp`。モデルは使わず、ルールベースで判定する。

1. 足元の位置から高さ 620mm をユニフォームの中心とする。その周り ±50mm の立方体に 42 点をランダムに置き、カメラ行列で画像に投影する。
2. GameController から来る 4 色（自チームと相手の、フィールドプレイヤー色とキーパー色）について、各サンプル画素の色相がどれに最も近いかを判定する。色相の差は 24 以内（0〜255 のスケール）を近いとみなす。白は「彩度 < 87 かつ明るさ ≥ 100」で判定する。
3. ある色の点数がサンプル数の 20% を超え、かつ色に分類された点全体の 60% 以上なら、その色に決める。
4. 相手の色が白か緑のときは、白い機体や芝での誤判定を抑えるため、相手の点数から差し引きをする。

---

## 4. 共分散の決め方（ボールとロボット共通）

`Src/Modules/Perception/MeasurementCovarianceProviders/MeasurementCovarianceProvider.cpp`

胴体の姿勢の誤差から共分散を作る。B-Human が 10 年以上使っている方式で、コメントにも「置き換えるべき」と書かれている。

- **距離方向:** ピッチの誤差（`x = 0.02 rad`）で俯角が変わったときの、投影先の距離のずれ。
- **横方向:** `tan(dev.y) × 距離`。`dev.y` は歩行中 0.06 rad、立っているとき 0.04 rad。
- この 2 つを視線方向に回転させる。遠いほど、特に距離方向に大きく広がる。

設定ファイルは `Config/Scenarios/Default/measurementCovarianceProvider.cfg`。

---

## 5. 後段のモジュールでの使われ方（RobotPercept）

| モジュール | 使う値 | 用途 |
|---|---|---|
| `ObstacleModelProvider` | center、left、right、covariance、type、fallen | ロボットから見た障害物モデル。9m より遠いものは使わない |
| `GlobalOpponentsTracker` | 同上 | フィールド座標での相手の追跡（9m まで） |
| `GlobalTeammatesTracker` | center、covariance（own 系の type だけ） | 味方の観測として、チーム通信で得た位置との対応付けに使う |
| `LinePerceptor` | 画像上の bbox | bbox の中にある白線の候補を無視する |
| `PenaltyTaker` | robots | PK のときにキーパーの位置を見る |

---

## 6. 実装上の注意点

- **ボールの歪み補正は無効。** 画像の端に近い、切れていないボールは楕円に写るが、中心がずれたまま使われる。
- **`topY == 0.f` は float の完全一致での比較。** bbox は画像の範囲に収めていないので、上が切れたロボットの `topY` は負になることが多い。その場合この分岐に入らず、身長の半分の仮定で計算される。
- **足元が画像の下端で切れたロボットは、すべて捨てられる。** 近くにいるロボットほど障害物として認識されにくい。
- **転倒判定は縦横比だけ。** 腕を広げた立ち姿などで、倒れていると誤判定されることがある。誤判定されるとユニフォームの判定もされない。
- **ボールもロボットも、距離は画像の y を地面（またはボール半径の高さの平面）に投影して出している。** 頭のピッチの誤差がそのまま距離の誤差になる。

## 参考

- [B-Human '26 - Scalable Team Play up to 11 vs. 11 (arXiv)](https://arxiv.org/pdf/2610.14733)
- [YOLOX: Exceeding YOLO Series in 2021](https://arxiv.org/pdf/2107.08430)
- 評価用ツール: `Util/eval_robot_ball_perceptor.py`（rosbag や ROS 2 の topic の画像で推論し、`/booster_vision/detection` と並べて表示する）

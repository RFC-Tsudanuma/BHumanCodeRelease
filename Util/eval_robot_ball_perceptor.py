#!/usr/bin/env python3
"""rosbag の画像を RobotBallPerceptor のモデル (YOLOX) で推論し、bbox を重ねて表示する。

前処理・後処理は Src/Modules/Perception/MultiPerceptors/RobotBallPerceptor.cpp と同じ:
  BGR, 0-255 の float, CHW, 正方形 (幅 x 幅) の左上に画像を置き残りを 114 で埋める
  -> YOLOX デコード -> score = obj * cls > conf -> クラスごとに NMS

比較のため、同じ header.stamp の /booster_vision/detection (自分たちの検出) を緑の細線で重ねる。
B-Human の結果は太線 (赤=ball, 青=robot)。

/low_state (関節角 + IMU) と camera_info があれば、B-Human と同じ計算でボールを地面に射影し、
自分たちの position_projection と並べて右側のフィールドに描く。ロボット座標からフィールド座標への変換には
自分たちの自己位置 (/localization_result) を使い、フィールド寸法は futbol_main の field_config から読む。
  カメラ行列: RobotCameraMatrix (首) * TorsoMatrix (IMU の yaw を除いた傾き + 脚の順運動学で高さ)
  射影:       RobotBallPerceptor::writeBallPercept (ボール半径の高さの水平面へ, 画像端の補正, 大きさチェック)
--csv を付けると両者の射影を書き出し、終了時に差の統計を出す。

条件を揃えるため、自分たちの vision がかけているカメラの取り付け補正 (実行時のキャリブレーション) を、
自分たちの検出 (bbox 下端 -> position_projection) から常に推定し (回転の最小二乗)、B-Human のカメラ行列に
cameraRotationCorrection として掛ける。さらに自分たちの bbox を B-Human の方法で射影した点 (紫) も描くので、
  緑 vs 紫 = 射影の方法だけの差 (同じ bbox, 同じカメラ姿勢と補正)
  赤 vs 紫 = 検出 (bbox) だけの差
を分けて見られる。

使い方:
  source /opt/ros/jazzy/setup.bash
  source ~/futbol_main/src/ros2_ws/install/setup.bash   # vision_interface のため
  # bag を直接読む
  python3 Util/eval_robot_ball_perceptor.py ~/futbol_main/src/ros2_ws/retrieved/robot3_game_bag_20261129_121335_macau_last_game/robot3_game_bag_20261129_121335_0.mcap
  # 流れている topic を購読する (実機, ros2 bag play)
  python3 Util/eval_robot_ball_perceptor.py
/low_state には stamp が無いので受信時刻で画像と合わせる。受信時刻と stamp のずれは /head_pose_stamped
(stamp の約 1ms 後に届く) から推定するので、ros2 bag play で流しても実機でも同じように合う。
キー: space=一時停止/再生, n または →=次のフレーム (一時停止中, bag のみ), q/Esc=終了
"""
import argparse
import collections
import csv
import os
import time

import cv2
import numpy as np
import onnxruntime as ort
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import Image

BH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["ball", "robot"]  # RobotBallPerceptor.h の ObjectType と同じ順
COLORS = [(0, 0, 255), (255, 128, 0)]
OUR_LABELS = {"Ball", "K1"}  # 自分たちの検出のうち B-Human のモデルにもあるクラスだけ比較する

# --- B-Human のカメラ行列とボール射影 (単位 mm, rad。ロボット座標: 原点は両足の間の地面, x 前, y 左, z 上) ---
# Config/Robots/Default/K1/robotDimensions.cfg
HIP_TO_NECK = np.array([5.6, 0, 324.9])
NECK_TO_CAMERA = np.array([60.1, 35.1, 92.8])
Y_HIP_OFFSET = 96.0
HIP_PITCH_TO_ROLL = np.array([12.0, 0, -26.0])
X_OFFSET_HIP_TO_KNEE = -14.0
UPPER_LEG = 165.5
LOWER_LEG = 245.19
Z_OFFSET_ANKLE_PITCH_TO_ROLL = 0.0
FOOT_HEIGHT = 38.0
BALL_RADIUS = 95.0  # Config/Locations/Default/K1/ballSpecification.cfg
# cameraCalibration.cfg の補正は Default では全て 0 なので省略
# Config/Robots/Default/K1/boosterProvider.cfg の jointMapping (low_state.motor_state_serial の並び)
JOINTS = ["headYaw", "headPitch", "lShoulderPitch", "lShoulderRoll", "lElbowPitch", "lElbowYaw",
          "rShoulderPitch", "rShoulderRoll", "rElbowPitch", "rElbowYaw",
          "lHipPitch", "lHipRoll", "lHipYaw", "lKneePitch", "lAnklePitch", "lAnkleRoll",
          "rHipPitch", "rHipRoll", "rHipYaw", "rKneePitch", "rAnklePitch", "rAnkleRoll"]


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def sole(q, side):
    """ForwardKinematic::calculateLegChain + RobotModel の足裏 (胴体座標)。waistYaw は K1 に無いので 0。"""
    sign = 1 if side == "l" else -1
    R, t = ry(q[side + "HipPitch"]), np.array([0, Y_HIP_OFFSET * sign, 0.0])
    for offset, rot in ((HIP_PITCH_TO_ROLL, rx(q[side + "HipRoll"])),
                        (np.zeros(3), rz(q[side + "HipYaw"])),
                        (np.array([X_OFFSET_HIP_TO_KNEE, 0, -UPPER_LEG]), ry(q[side + "KneePitch"])),
                        (np.array([0, 0, -LOWER_LEG]), ry(q[side + "AnklePitch"])),
                        (np.array([0, 0, Z_OFFSET_ANKLE_PITCH_TO_ROLL]), rx(q[side + "AnkleRoll"]))):
        t = t + R @ offset
        R = R @ rot
    return t + R @ np.array([0, 0, -FOOT_HEIGHT])


def camera_matrix(low_state):
    """CameraMatrix = TorsoMatrix * RobotCameraMatrix。(R, t) を返す。"""
    q = dict(zip(JOINTS, (m.q for m in low_state.motor_state_serial)))
    roll, pitch, yaw = low_state.imu_state.rpy
    # InertialDataProvider + TorsoMatrixProvider: IMU の姿勢から z 軸回りの回転を除いたもの
    R_imu = rz(yaw) @ ry(pitch) @ rx(roll)
    z_r = R_imu.T @ np.array([0, 0, 1.0])
    c = np.cross(z_r, [0, 0, 1.0])
    angle = np.arctan2(np.linalg.norm(c), z_r[2])
    R_torso = cv2.Rodrigues(c / np.linalg.norm(c) * angle)[0] if np.linalg.norm(c) > 1e-9 else np.eye(3)
    from_l, from_r = -R_torso @ sole(q, "l"), -R_torso @ sole(q, "r")
    t_torso = np.array([*(0.5 * (from_l[:2] + from_r[:2])), max(from_l[2], from_r[2])])
    # RobotCameraMatrix::computeRobotCameraMatrix
    R = R_torso @ rz(q["headYaw"]) @ ry(q["headPitch"])
    t = t_torso + R_torso @ HIP_TO_NECK + R @ NECK_TO_CAMERA
    return R, t


def image_to_plane(u, v, z, cam, K):
    """Transformation::imageToRobotHorizontalPlane"""
    R, t = cam
    d = R @ np.array([1.0, (K[2] - u) / K[0], (K[5] - v) / K[4]])
    if abs(d[2]) <= 1e-5:
        return None
    return t[:2] - (t[2] - z) / d[2] * d[:2]


def ball_radius_in_image(p, cam, K):
    """Projection::calculateBallInImage の半径 [px]"""
    R, t = cam
    off = p - t[:2]
    dist, h = np.linalg.norm(off), t[2] - BALL_RADIUS
    cam_dist = np.hypot(dist, h)
    if cam_dist < BALL_RADIUS:
        return None
    az, el = np.arctan2(off[1], off[0]), -np.arctan2(h, dist)
    pts = []
    for beta in (np.pi / 2 - el - np.arccos(BALL_RADIUS / cam_dist), np.pi / 2 - el + np.arccos(BALL_RADIUS / cam_dist)):
        y = -np.arctan2(h + np.cos(beta) * BALL_RADIUS, dist - np.sin(beta) * BALL_RADIUS)
        vc = R.T @ np.array([np.cos(az) * np.cos(y), np.sin(az) * np.cos(y), np.sin(y)])
        if vc[0] <= 0:
            return None
        pts.append(np.array([K[2] - vc[1] * K[0] / vc[0], K[5] - vc[2] * K[0] / vc[0]]))
    return np.linalg.norm(pts[0] - pts[1]) / 2


def bhuman_ball(box, cam, K, width, height, check_size=True):
    """RobotBallPerceptor::writeBallPercept (ESTIMATED_BALL == 0)。box = (x, y, w, h)。失敗なら None。
    check_size=False で見かけの大きさのチェック (射影ではなく検出の妥当性チェック) を省く。"""
    x, y, w, h = box
    center = np.array([x + w / 2, y + h / 2])
    for _ in range(3):  # 画像の縁に接しているときは見えている側から中心を決め直す
        p = image_to_plane(*center, BALL_RADIUS, cam, K)
        r = None if p is None else ball_radius_in_image(p, cam, K)
        if r is None:
            return None
        if x + w >= width - 3:
            center[0] = x + r
        if y + h >= height - 3:
            center[1] = y + r
        if x <= 3:
            center[0] = x + w - r
        if y <= 3:
            center[1] = y + h - r
    radius_px = 0.5 * max(w, h)
    if check_size and abs(radius_px - r) > r * 0.5 + 2:  # ballPixelRadiusFactor, ballPixelRadiusBaseOffset
        return None
    return image_to_plane(*center, BALL_RADIUS, cam, K)


def load_field(size=None):
    """futbol_main の field_config (field.yaml) の寸法 [m]。size, 環境変数 FIELD_SIZE, field_size の順に優先。"""
    import yaml
    from ament_index_python.packages import get_package_share_directory
    with open(os.path.join(get_package_share_directory("field_config"), "config", "field.yaml")) as f:
        cfg = yaml.safe_load(f)
    return cfg["presets"][size or os.environ.get("FIELD_SIZE") or cfg["field_size"]]


def calib_sample(obj, cam, K):
    """自分たちの検出 1 つから、取り付け補正推定用の (B-Human のカメラ座標での画素の向き, 実際に使われた向き)。
    自分たちは bbox 下端中央を z=0 に射影している (vision/src/pose_estimator/pose_estimator.cpp)。"""
    R, t = cam
    u, v = (obj.xmin + obj.xmax) / 2, obj.ymax
    d = np.array([1.0, (K[2] - u) / K[0], (K[5] - v) / K[4]])
    b = R.T @ (np.array([obj.position_projection[0] * 1000, obj.position_projection[1] * 1000, 0.0]) - t)
    return d / np.linalg.norm(d), b / np.linalg.norm(b)


def fit_rotation(samples):
    """d -> b に写す回転 Q (カメラ座標) を最小二乗 (Kabsch) で求める。外れ値 (3 度超) を除いてもう 1 回。"""
    D, B = np.array([s[0] for s in samples]), np.array([s[1] for s in samples])
    keep = np.ones(len(D), bool)
    for _ in range(2):
        U, _, Vt = np.linalg.svd(D[keep].T @ B[keep])
        Q = Vt.T @ np.diag([1, 1, np.linalg.det(Vt.T @ U.T)]) @ U.T
        keep = np.einsum("ij,ij->i", D @ Q.T, B) > np.cos(np.radians(3))
        if keep.sum() < 10:
            break
    return Q


def rotation_angles(Q):
    """(yaw, pitch, roll) [deg]。pitch は正で下向き (B-Human の rotateY と同じ向き)"""
    return np.degrees([np.arctan2(Q[1, 0], Q[0, 0]), np.arcsin(-Q[2, 0]), np.arctan2(Q[2, 1], Q[2, 2])])


FIELD_MARGIN = 1.0  # [m] ラインの外側に描く幅


def draw_field(height, field, pose, balls, info):
    """フィールド (x 右, y 上) に自己位置とボールを描く。pose は (x, y, theta) [m, rad] か None、
    balls は (名前, ロボット座標 [mm] か None, 色, None のときの説明)、info は追加で表示する行。"""
    hl, hw = field["field_length"] / 2, field["field_width"] / 2
    scale = height / (2 * (hw + FIELD_MARGIN))  # px/m
    w = int(2 * (hl + FIELD_MARGIN) * scale)
    panel = np.full((height, w, 3), (40, 110, 40), np.uint8)
    to_px = lambda p: (int(w / 2 + p[0] * scale), int(height / 2 - p[1] * scale))
    rect = lambda x0, y0, x1, y1: cv2.rectangle(panel, to_px((x0, y0)), to_px((x1, y1)), (255, 255, 255), 1)
    rect(-hl, -hw, hl, hw)
    cv2.line(panel, to_px((0, -hw)), to_px((0, hw)), (255, 255, 255), 1)
    cv2.circle(panel, to_px((0, 0)), int(field["center_circle_diameter"] / 2 * scale), (255, 255, 255), 1)
    for s in (-1, 1):  # ponytail: コーナーアークは描かない (middle/small は 0)
        for length, width in ((field["penalty_area_length"], field["penalty_area_width"]),
                              (field["goal_area_length"], field["goal_area_width"])):
            rect(s * hl, -width / 2, s * (hl - length), width / 2)
        cv2.circle(panel, to_px((s * (hl - field["penalty_spot_distance"]), 0)), 2, (255, 255, 255), -1)
        rect(s * hl, -field["goalpost_width"] / 2, s * (hl + field["goal_depth"]), field["goalpost_width"] / 2)

    lines = []
    if pose is None:
        lines.append("no self-localization")
    else:
        px, py, th = pose
        to_field = lambda p: np.array([px + (np.cos(th) * p[0] - np.sin(th) * p[1]) / 1000,
                                       py + (np.sin(th) * p[0] + np.cos(th) * p[1]) / 1000])
        cv2.circle(panel, to_px((px, py)), 6, (255, 255, 255), -1)
        cv2.line(panel, to_px((px, py)), to_px((px + 0.5 * np.cos(th), py + 0.5 * np.sin(th))), (255, 255, 255), 2)
        lines.append(f"robot: ({px:.2f}, {py:.2f}) {np.degrees(th):.0f}deg")
        for name, p, color, why in balls:
            if p is not None:
                f = to_field(p)
                cv2.line(panel, to_px((px, py)), to_px(f), color, 1)
                cv2.circle(panel, to_px(f), 6, color, 2)
                lines.append(f"{name}: ({f[0]:.2f}, {f[1]:.2f}) d={np.linalg.norm(p) / 1000:.2f}m")
            else:
                lines.append(f"{name}: -" + (f" ({why})" if why else ""))
    lines += info
    for i, text in enumerate(lines):
        for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(panel, text, (5, 15 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, thick, cv2.LINE_AA)
    # 凡例 (左下)
    for i, (name, _, color, _) in enumerate(reversed(balls)):
        y = height - 12 - 18 * i
        cv2.circle(panel, (14, y - 4), 6, color, 2)
        for c, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(panel, name, (26, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, thick, cv2.LINE_AA)
    return panel


def to_bgr(msg):
    buf = np.frombuffer(msg.data, np.uint8)
    if msg.encoding == "nv12":
        return cv2.cvtColor(buf.reshape(msg.height * 3 // 2, msg.step), cv2.COLOR_YUV2BGR_NV12)[:, :msg.width]
    img = buf.reshape(msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    if msg.encoding == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if msg.encoding == "bgr8":
        return img
    raise ValueError(f"未対応の encoding: {msg.encoding}")


def make_grid(size):
    grids, strides = [], []
    for s in (8, 16, 32):
        n = size // s
        ys, xs = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack([xs.ravel(), ys.ravel()], 1))
        strides.append(np.full((n * n, 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)


def infer(sess, bgr, size, grid, stride, conf, iou):
    h, w = bgr.shape[:2]
    inp = np.full((size, size, 3), 114, np.float32)
    inp[:min(h, size), :min(w, size)] = bgr[:size, :size]
    out = sess.run(None, {sess.get_inputs()[0].name: inp.transpose(2, 0, 1)[None]})[0][0]

    xy = (out[:, :2] + grid) * stride
    wh = np.exp(out[:, 2:4]) * stride
    scores = out[:, 4:5] * out[:, 5:]
    cls = scores.argmax(1)
    score = scores.max(1)
    keep = score > conf
    xy, wh, cls, score = xy[keep], wh[keep], cls[keep], score[keep]

    dets = []
    for c in np.unique(cls):
        m = cls == c
        boxes = np.concatenate([xy[m] - wh[m] / 2, wh[m]], 1)  # x, y, w, h
        for i in np.array(cv2.dnn.NMSBoxes(boxes.tolist(), score[m].tolist(), conf, iou)).flatten():
            dets.append((int(c), float(score[m][i]), boxes[i]))
    return dets


def bag_events(path, topics):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=os.path.expanduser(path), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types() if t.name in topics}
    while reader.has_next():
        topic, data, t = reader.read_next()
        yield topic, deserialize_message(data, types[topic]), t * 1e-9


def live_events(topics, clock):
    """受信は別スレッドで回し (low_state が約 500Hz なので GUI と同じスレッドだと溜まって遅れる)、
    処理が追いつかないときは古い画像を捨てて最新の画像だけ処理する。clock["now"] に現在時刻 [s] の関数を入れる。"""
    import threading
    import rclpy
    import rclpy.executors
    from rclpy.qos import qos_profile_sensor_data
    rclpy.init()
    node = rclpy.create_node("eval_robot_ball_perceptor")
    now = lambda: node.get_clock().now().nanoseconds * 1e-9
    clock["now"] = now
    queue = collections.deque()
    for topic, type_name in topics.items():
        node.create_subscription(get_message(type_name), topic, lambda m, t=topic: queue.append((t, m, now())),
                                 qos_profile_sensor_data)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    stop = threading.Event()

    def spin():
        while not stop.is_set():
            executor.spin_once(timeout_sec=0.1)

    thread = threading.Thread(target=spin)
    thread.start()
    image_topic = next(iter(topics))
    try:
        while rclpy.ok():
            batch = [queue.popleft() for _ in range(len(queue))]
            last_image = max((i for i, e in enumerate(batch) if e[0] == image_topic), default=-1)
            for i, event in enumerate(batch):
                if event[0] != image_topic or i == last_image:
                    yield event
            if cv2.waitKey(1 if batch else 10) & 0xFF in (ord("q"), 27):  # 受信待ちの間も GUI を動かす
                return
    finally:
        stop.set()  # 受信スレッドを止めてから片付ける (spin 中に壊すと例外が出る)
        thread.join()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag", nargs="?", help="bag ディレクトリ、または .mcap ファイル (metadata.yaml が無い bag はファイルを指定)。省略すると topic を購読する")
    ap.add_argument("--topic", default="/boostercamera/head/rgb_throttle")
    ap.add_argument("--det-topic", default="/booster_vision/detection",
                    help="比較対象の vision_interface/Detections。'' で比較しない")
    ap.add_argument("--max-dt", type=float, default=0.05,
                    help="比較対象として使う検出の、画像との stamp の差の上限 [s]")
    ap.add_argument("--model", help="省略時は Config/NeuralNets/RobotBallPerceptor/ball_robot_<画像幅>.onnx")
    ap.add_argument("--conf", type=float, default=0.45, help="boxConfidenceThreshold (ロボットの既定値と同じ)")
    ap.add_argument("--iou", type=float, default=0.5, help="iouThreshold (ロボットの既定値と同じ)")
    ap.add_argument("--skip", type=int, default=0, help="先頭から飛ばすフレーム数")
    ap.add_argument("--fps", type=float, default=10.0, help="bag 再生時の表示レート (0 なら可能な限り速く)")
    ap.add_argument("--low-state-topic", default="/low_state", help="'' で射影しない")
    ap.add_argument("--camera-info-topic", default="/boostercamera/head/rgb/camera_info")
    ap.add_argument("--pose-topic", default="/head_pose_stamped",
                    help="受信時刻と stamp のずれを推定するための stamp 付き topic (low_state と同じくらいの遅れで届くもの)")
    ap.add_argument("--csv", help="ボール射影の比較を書き出すファイル")
    ap.add_argument("--loc-topic", default="/localization_result", help="自己位置 (localization_msgs/LocalizationResult)")
    ap.add_argument("--field-size", help="field_config の preset (small/middle/large)。省略時は FIELD_SIZE か field.yaml")
    ap.add_argument("--no-calib", action="store_true", help="自分たちの取り付け補正を B-Human 側に掛けない")
    args = ap.parse_args()

    topics = {args.topic: "sensor_msgs/msg/Image"}
    if args.det_topic:
        topics[args.det_topic] = "vision_interface/msg/Detections"
    if args.low_state_topic:
        topics[args.low_state_topic] = "booster_interface/msg/LowState"
        topics[args.camera_info_topic] = "sensor_msgs/msg/CameraInfo"
        topics[args.pose_topic] = "geometry_msgs/msg/PoseStamped"
        topics[args.loc_topic] = "localization_msgs/msg/LocalizationResult"
        field = load_field(args.field_size)
    live = args.bag is None
    clock = {}
    events = live_events(topics, clock) if live else bag_events(args.bag, list(topics))
    low_states = collections.deque(maxlen=2000)  # (受信時刻, LowState)。約 500Hz なので 4 秒分
    poses = collections.deque(maxlen=100)  # (stamp, (x, y, theta))。20Hz なので 5 秒分
    recv_offsets = collections.deque(maxlen=500)  # pose topic の (受信時刻 - stamp)。最小値を時計のずれとする
    calib = collections.deque(maxlen=600)  # 取り付け補正の推定用サンプル (calib_sample)
    camera_info = None
    rows = []  # 3 つとも射影できたフレームの (bhuman, ours, bhuman の方法で射影した自分たちの bbox) [mm]
    csv_writer = None
    if args.csv:
        csv_file = open(args.csv, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["stamp", "bh_x", "bh_y", "ours_x", "ours_y", "bh_on_ours_x", "bh_on_ours_y",
                             "corr_yaw", "corr_pitch", "corr_roll", "cam_h", "low_state_dt"])

    def low_state_at(t):
        """stamp t の時刻の LowState (受信時刻で合わせる)。(LowState, ずれ [s]) か None"""
        if not low_states:
            return None
        offset = min(recv_offsets, default=0.0)
        t_ls, ls = min(low_states, key=lambda e: abs(e[0] - offset - t))
        return ls, t_ls - offset - t

    def correction():
        return fit_rotation(calib) if len(calib) >= 30 and not args.no_calib else np.eye(3)

    sess = None
    paused = False
    frame = 0
    pending = None  # 対応する検出結果を待っている画像

    def show(img_msg, theirs):
        nonlocal sess, size, grid, stride, paused
        bgr = to_bgr(img_msg)
        if sess is None:
            model = args.model or f"{BH_DIR}/Config/NeuralNets/RobotBallPerceptor/ball_robot_{bgr.shape[1]}.onnx"
            sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
            size = sess.get_inputs()[0].shape[2]
            grid, stride = make_grid(size)
            print(f"model: {model} (input {size}x{size}), image: {bgr.shape[1]}x{bgr.shape[0]}")

        t0 = time.perf_counter()
        dets = infer(sess, bgr, size, grid, stride, args.conf, args.iou)
        ms = (time.perf_counter() - t0) * 1000

        # B-Human の射影 (一番スコアの高い ball) と自分たちの position_projection
        cam = bh = our_ball = bh_box = bh_on_ours = None
        ls_dt = None
        balls = [d for d in dets if d[0] == 0]
        bh_box = balls[0][2] if balls else None
        bh_reason = "no ball"  # B-Human の射影ができなかった理由 (俯瞰図に出す)
        offset = min(recv_offsets, default=0.0)
        Q = correction()
        found = low_state_at(stamp(img_msg))
        if camera_info is None:
            bh_reason = f"no {args.camera_info_topic}"
        elif found is None:
            bh_reason = f"no {args.low_state_topic}"
        else:
            ls, ls_dt = found
            if abs(ls_dt) >= 0.05:
                bh_reason = f"no low_state near image (dt={ls_dt * 1000:.0f}ms)"
            else:
                R, t = camera_matrix(ls)
                cam = (R @ Q, t)  # cameraRotationCorrection として自分たちの取り付け補正を掛ける
                if bh_box is not None:
                    bh = bhuman_ball(bh_box, cam, camera_info.k, bgr.shape[1], bgr.shape[0])
                    bh_reason = "rejected (projection / size check)"
        our_balls = [o for o in theirs.detected_objects if o.label == "Ball" and len(o.position_projection) >= 2] if theirs else []
        same_ball = False
        if our_balls:
            if bh_box is not None:  # B-Human と同じボールを選ぶ
                cx, cy = bh_box[0] + bh_box[2] / 2, bh_box[1] + bh_box[3] / 2
                b = min(our_balls, key=lambda o: np.hypot((o.xmin + o.xmax) / 2 - cx, (o.ymin + o.ymax) / 2 - cy))
                same_ball = np.hypot((b.xmin + b.xmax) / 2 - cx, (b.ymin + b.ymax) / 2 - cy) < max(10, bh_box[2])
            else:
                b = max(our_balls, key=lambda o: o.confidence)
            our_ball = np.array(b.position_projection[:2]) * 1000
            if cam is not None:  # 自分たちの bbox を B-Human の方法で (大きさのチェックは検出側の話なので省く)
                bh_on_ours = bhuman_ball((b.xmin, b.ymin, b.xmax - b.xmin, b.ymax - b.ymin), cam, camera_info.k,
                                         bgr.shape[1], bgr.shape[0], check_size=False)
        if bh is not None and our_ball is not None and bh_on_ours is not None and same_ball:  # 画像上で同じボールのときだけ
            rows.append((bh, our_ball, bh_on_ours))
            if csv_writer:
                csv_writer.writerow([f"{stamp(img_msg):.3f}", *np.round(bh), *np.round(our_ball), *np.round(bh_on_ours),
                                     *np.round(rotation_angles(Q), 2), round(cam[1][2]), round(ls_dt * 1000)])

        vis = bgr.copy()
        # 比較対象: 緑の細線、ラベルは box の下
        ours = [o for o in theirs.detected_objects if o.label in OUR_LABELS] if theirs else []
        for o in ours:
            cv2.rectangle(vis, (o.xmin, o.ymin), (o.xmax, o.ymax), (0, 255, 0), 1)
            cv2.putText(vis, f"{o.label} {o.confidence / 100:.2f}", (o.xmin, min(o.ymax + 12, vis.shape[0] - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
        # B-Human: 太線、ラベルは box の上
        for c, s, (x, y, w, h) in dets:
            p1, p2 = (int(x), int(y)), (int(x + w), int(y + h))
            cv2.rectangle(vis, p1, p2, COLORS[c], 2)
            cv2.putText(vis, f"{CLASSES[c]} {s:.2f}", (p1[0], max(p1[1] - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[c], 1, cv2.LINE_AA)
        cmp = "" if not args.det_topic else (
            f"  ours={len(ours)} dt={(stamp(theirs) - stamp(img_msg)) * 1000:+.0f}ms"
            if theirs else "  ours=(no match)")
        lag = f"  lag={(clock['now']() - offset - stamp(img_msg)) * 1000:.0f}ms" if live else ""  # 撮像から表示まで
        for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):  # 黒縁で読みやすく
            cv2.putText(vis, f"#{frame} {ms:.0f}ms{lag}  bhuman={len(dets)}{cmp}",
                        (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thick, cv2.LINE_AA)
        if cam is not None:  # B-Human のカメラ行列での水平線 (カメラと同じ高さの点が写る位置)。カメラ行列の確認用
            R, f, cx, cy = cam[0], camera_info.k[0], camera_info.k[2], camera_info.k[5]
            horizon_v = lambda u: cy + f * (R[2, 0] + R[2, 1] * (cx - u) / f) / R[2, 2]
            cv2.line(vis, (0, int(horizon_v(0))), (vis.shape[1], int(horizon_v(vis.shape[1]))), (0, 255, 255), 1)
        if args.low_state_topic:
            # ponytail: 画像に一番近い自己位置をそのまま使う (20Hz なので最大 25ms ずれる)。補間はずれが効くようなら
            pose = min(poses, key=lambda e: abs(e[0] - stamp(img_msg)))[1] if poses else None
            info = []
            if our_ball is not None and bh_on_ours is not None:
                info.append(f"projection only (green - purple): {np.linalg.norm(our_ball - bh_on_ours) / 1000:.2f}m")
            if bh is not None and bh_on_ours is not None and same_ball:
                info.append(f"detection only (red - purple): {np.linalg.norm(bh - bh_on_ours) / 1000:.2f}m")
            if bh is not None and our_ball is not None and not same_ball:
                info.append("red and green are different balls in the image")
            info.append("calib: off" if args.no_calib else
                        "calib: estimating (%d samples)" % len(calib) if len(calib) < 30 else
                        "calib yaw %+.1f pitch %+.1f roll %+.1f deg (n=%d)" % (*rotation_angles(Q), len(calib)))
            if cam is not None:
                info.append(f"cam h={cam[1][2]:.0f}mm tilt={np.degrees(np.arcsin(-cam[0][2, 0])):.1f}deg")
            vis = np.hstack([vis, draw_field(vis.shape[0], field, pose,
                                             [("bhuman (B-Human bbox, B-Human proj)", bh, (0, 0, 255), bh_reason),
                                              ("ours (our bbox, our proj)", our_ball, (0, 255, 0), ""),
                                              ("our bbox, B-Human proj", bh_on_ours, (255, 0, 255), "")], info)])
        cv2.imshow("RobotBallPerceptor", vis)

        if live:
            return True
        while True:
            key = cv2.waitKey(0 if paused else max(1, int(1000 / args.fps) if args.fps > 0 else 1)) & 0xFF
            if key in (ord("q"), 27):
                return False
            if key == ord(" "):
                paused = not paused
                continue
            if not paused or key in (ord("n"), 83):  # 83 = →
                return True

    def closest(img_msg, *cands):
        cands = [c for c in cands if c is not None and abs(stamp(c) - stamp(img_msg)) <= args.max_dt]
        return min(cands, key=lambda c: abs(stamp(c) - stamp(img_msg)), default=None)

    # 検出は画像の少し後に届き、stamp は画像と同じかずれている (検出と画像のレートが違う)。
    # 画像の stamp 以降の検出が届いた時点で、その直前の検出と比べて近い方を使う。
    size = grid = stride = None
    prev_det = None
    last_stamp = {}
    for topic, msg, recv in events:
        if topic in (args.topic, args.pose_topic):  # bag を頭から再生し直したら溜めたものを捨てる
            if stamp(msg) < last_stamp.get(topic, 0) - 1.0:
                print("時刻が巻き戻ったのでバッファを空にします")
                for buf in (low_states, poses, recv_offsets, calib):
                    buf.clear()
                pending = prev_det = None
            last_stamp[topic] = stamp(msg)
        if topic == args.low_state_topic:
            low_states.append((recv, msg))
            continue
        if topic == args.camera_info_topic:
            camera_info = msg
            continue
        if topic == args.pose_topic:
            recv_offsets.append(recv - stamp(msg))
            continue
        if topic == args.loc_topic:
            poses.append((stamp(msg), (msg.pose.x, msg.pose.y, msg.pose.theta)))
            continue
        if topic == args.topic:
            if pending is not None and not show(pending, closest(pending, prev_det)):
                break
            pending = None
            frame += 1
            if frame <= args.skip:
                continue
            if not args.det_topic:
                if not show(msg, None):
                    break
            else:
                pending = msg
        else:
            # 取り付け補正の推定用。検出は画像より高頻度なので画像を待たずに全部使う
            found = low_state_at(stamp(msg)) if camera_info is not None else None
            if found is not None and abs(found[1]) < 0.01:
                cam0 = camera_matrix(found[0])
                for o in msg.detected_objects:
                    if o.label == "Ball" and len(o.position_projection) >= 2 and np.hypot(*o.position_projection[:2]) < 8:
                        calib.append(calib_sample(o, cam0, camera_info.k))
            if pending is not None and stamp(msg) >= stamp(pending):
                if not show(pending, closest(pending, prev_det, msg)):
                    break
                pending = None
            prev_det = msg
    else:
        if not live:
            print("bag の終わり (何かキーで終了)")
            cv2.waitKey(0)
    if rows:
        bh, ours, bho = (np.array([r[i] for r in rows]) for i in range(3))
        dist = np.linalg.norm(bho, axis=1)
        print(f"3 つとも射影できたフレーム: {len(rows)}" + ("" if args.no_calib else
              "  (補正 yaw %+.2f pitch %+.2f roll %+.2f deg)" % tuple(rotation_angles(correction()))))
        for name, a, b in (("射影の方法だけ (ours - bhuman proj of our bbox)", ours, bho),
                           ("検出だけ     (bhuman - bhuman proj of our bbox)", bh, bho),
                           ("全体         (ours - bhuman)", ours, bh)):
            diff = np.linalg.norm(a - b, axis=1) / 1000
            print(f"{name}: 差の中央値 {np.median(diff):.3f}m, 90% {np.percentile(diff, 90):.3f}m")
            for lo, hi in ((0, 2), (2, 4), (4, 100)):
                m = (dist >= lo * 1000) & (dist < hi * 1000)
                if m.any():
                    print(f"    距離 {lo}-{hi}m: n={m.sum()}, 差の中央値 {np.median(diff[m]):.3f}m, "
                          f"距離の比 {np.median(np.linalg.norm(a[m], axis=1) / np.linalg.norm(b[m], axis=1)):.3f}")
    if csv_writer:
        csv_file.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""rosbag の画像を RobotBallPerceptor のモデル (YOLOX) で推論し、bbox を重ねて表示する。

前処理・後処理は Src/Modules/Perception/MultiPerceptors/RobotBallPerceptor.cpp と同じ:
  BGR, 0-255 の float, CHW, 正方形 (幅 x 幅) の左上に画像を置き残りを 114 で埋める
  -> YOLOX デコード -> score = obj * cls > conf -> クラスごとに NMS

比較のため、同じ header.stamp の /booster_vision/detection (自分たちの検出) を緑の細線で重ねる。
B-Human の結果は太線 (赤=ball, 青=robot)。

使い方:
  source /opt/ros/jazzy/setup.bash
  source ~/futbol_main/src/ros2_ws/install/setup.bash   # vision_interface のため
  # bag を直接読む
  python3 Util/eval_robot_ball_perceptor.py ~/futbol_main/src/ros2_ws/retrieved/robot3_game_bag_20261129_121335_macau_last_game/robot3_game_bag_20261129_121335_0.mcap
  # 流れている topic を購読する (ros2 bag play や実機)
  python3 Util/eval_robot_ball_perceptor.py
キー: space=一時停止/再生, n または →=次のフレーム (一時停止中, bag のみ), q/Esc=終了
"""
import argparse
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
        topic, data, _ = reader.read_next()
        yield topic, deserialize_message(data, types[topic])


def live_events(topics):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    rclpy.init()
    node = rclpy.create_node("eval_robot_ball_perceptor")
    queue = []
    for topic in topics:
        cls = Image if topic == topics[0] else get_message("vision_interface/msg/Detections")
        node.create_subscription(cls, topic, lambda m, t=topic: queue.append((t, m)), qos_profile_sensor_data)
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.05)
        while queue:
            yield queue.pop(0)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):  # 受信待ちの間も GUI を動かす
            return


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
    args = ap.parse_args()

    topics = [args.topic] + ([args.det_topic] if args.det_topic else [])
    live = args.bag is None
    events = live_events(topics) if live else bag_events(args.bag, topics)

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
        for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):  # 黒縁で読みやすく
            cv2.putText(vis, f"#{frame} {ms:.0f}ms  bhuman={len(dets)}{cmp}",
                        (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thick, cv2.LINE_AA)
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
    for topic, msg in events:
        if topic == args.topic:
            if pending is not None and not show(pending, closest(pending, prev_det)):
                return
            pending = None
            frame += 1
            if frame <= args.skip:
                continue
            if not args.det_topic:
                if not show(msg, None):
                    return
            else:
                pending = msg
        else:
            if pending is not None and stamp(msg) >= stamp(pending):
                if not show(pending, closest(pending, prev_det, msg)):
                    return
                pending = None
            prev_det = msg
    print("終了")
    if not live:
        cv2.waitKey(0)


if __name__ == "__main__":
    main()

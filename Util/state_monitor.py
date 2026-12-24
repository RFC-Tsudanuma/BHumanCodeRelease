#!/usr/bin/env python3
"""B-Human の世界モデル (自己位置・ボール・障害物の推定) を sim の真値と重ねて見るビューア。

futbol_main の strategy_state_visualizer の Full View の B-Human 版。BHumanMuJoCo の
StateMonitorSender が UDP 127.0.0.1:13950 に送る JSON を描く。真値は推定と同じフレーム (撮像時刻) の
ものなので、カメラ遅延の分は誤差に含まれない。ROS は不要 (PyQt5 と numpy だけ)。

使い方 (B-Human を MuJoCoOracle シナリオで起動中に):
    python3 Util/state_monitor.py
    python3 Util/state_monitor.py --self-check   # 誤差計算の確認だけして終わる

座標は B-Human のもの (自陣ゴールが -x, 単位 m)。敵チームとして動かしているときは sim の world を 180 度
回したものになる。「ローカル」はロボット基準 (x = 前, y = 左)。

誤差の表 (直近 WINDOW_S 秒の RMS と最大):
- 自己位置 / 向き: 推定 - 真の自己位置
- ボール (ローカル): 自己位置推定の誤差を含まない、ボールのフィルターだけの誤差
- ボール観測 (ローカル): フィルターに入る前の観測の誤差。上の行と比べるとフィルターの効果が分かる
- ボール (グローバル): 自己位置推定の誤差も含む
- ボール速度: ローカル座標の速度ベクトルの差
- 観測されない間もボールの推定は予測で進むので、推定の行は最後に見てから BALL_FRESH_MS 以内だけ数える
- 敵 (最寄り): 融合した敵の推定それぞれから、最も近い真の敵までの距離 (1 対 1 の対応は取らない)
"""
import argparse
import collections
import json
import math
import signal
import sys

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtNetwork import QHostAddress, QUdpSocket
from PyQt5.QtWidgets import (QApplication, QCheckBox, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView,
                             QLabel, QMainWindow, QSplitter, QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout,
                             QWidget)

PORT = 13950  # StateMonitorSender.h
WINDOW_S = 10.0  # 誤差の統計と軌跡の長さ
BALL_FRESH_MS = 1000
STALE_MS = 1000  # これだけ受信が無ければ途切れたとみなす

# 色は strategy_state_visualizer の FieldWidget と同じ
ROBOT = QColor(0, 0, 255)
TRUTH = QColor(255, 140, 0)
BALL = QColor(255, 255, 255)
BALL_PERCEPT = QColor(255, 105, 180)
TEAM_BALL = QColor(0, 255, 255)
OPPONENT = QColor(255, 0, 0)
ALLY = QColor(0, 255, 0)
SHARED_OPPONENT = QColor(255, 170, 170)
SHARED_ALLY = QColor(170, 255, 170)
TARGET = QColor(255, 0, 255)
PATH = QColor(255, 200, 0)
KICK = QColor(220, 20, 60)
TRAJECTORY = QColor(200, 0, 255)
LINES = QColor(0, 255, 200)

ERRORS = [  # キー, 表示名, 単位, 表示の倍率
    ("pose", "自己位置", "m", 0.001),
    ("yaw", "向き", "deg", 180.0 / math.pi),
    ("ball_local", "ボール (ローカル)", "m", 0.001),
    ("percept", "ボール観測 (ローカル)", "m", 0.001),
    ("ball_global", "ボール (グローバル)", "m", 0.001),
    ("ball_velocity", "ボール速度", "m/s", 0.001),
    ("opponents", "敵 (最寄り)", "m", 0.001),
]

STATUS = ["Ball Position (Relative)", "Ball Last Seen", "Shared Ball Global", "Current Robot Field", "Ball Field",
          "Game State", "Secs Remaining", "Penalty", "Team Color", "Role", "Robot Mode", "Cognition Cycle",
          "Target Position", "Shared Info Recv", "Localization Quality"]


def rotate(v, angle):
    c, s = math.cos(angle), math.sin(angle)
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)


def to_global(pose, p):
    x, y = rotate(p, pose[2])
    return (pose[0] + x, pose[1] + y)


def to_local(pose, p):
    return rotate((p[0] - pose[0], p[1] - pose[1]), -pose[2])


def compute_errors(m):
    """1 フレームの誤差の大きさ [mm, rad, mm/s]。推定か真値が無い項目は入れない。"""
    truth = m.get("truth")
    if not truth:
        return {}
    pose, true_pose = m["pose"], truth["pose"]
    yaw = pose[2] - true_pose[2]
    errors = {"pose": math.dist(pose[:2], true_pose[:2]), "yaw": abs(math.atan2(math.sin(yaw), math.cos(yaw)))}
    true_ball = to_local(true_pose, truth["ball"])
    ball = m.get("ball")
    if ball and ball["age"] <= BALL_FRESH_MS:
        errors["ball_local"] = math.dist(ball["local"], true_ball)
        errors["ball_global"] = math.dist(to_global(pose, ball["local"]), truth["ball"])
        errors["ball_velocity"] = math.dist(ball["velocity"], rotate(truth["ball_velocity"], -true_pose[2]))
    if "ball_percept" in m:
        errors["percept"] = math.dist(m["ball_percept"], true_ball)
    if m["global_opponents"] and truth["opponents"]:
        errors["opponents"] = float(np.mean([min(math.dist(o, t[:2]) for t in truth["opponents"])
                                             for o in m["global_opponents"]]))
    return errors


class Robot:
    """1 台分の最新の状態と、直近 WINDOW_S 秒の履歴。"""

    def __init__(self):
        self.state = None
        self.silent_ms = 0
        self.history = collections.deque()  # (time [ms], pose, 真の pose か None, errors)

    def add(self, m):
        if self.history and m["time"] < self.history[-1][0]:
            self.history.clear()  # B-Human が再起動した
        self.state = m
        self.silent_ms = 0
        self.history.append((m["time"], m["pose"], m.get("truth", {}).get("pose"), compute_errors(m)))
        while self.history[0][0] < m["time"] - WINDOW_S * 1000.0:
            self.history.popleft()

    def hz(self):
        span = self.history[-1][0] - self.history[0][0]
        return (len(self.history) - 1) * 1000.0 / span if span else 0.0


class FieldWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(500, 330)
        self.robot = None
        self.show = {}  # 表示名 -> bool

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(0, 150, 0))
        if not self.robot:
            p.setPen(Qt.white)
            p.drawText(self.rect(), Qt.AlignCenter,
                       f"UDP {PORT} で受信待ち\n(B-Human を MuJoCoOracle シナリオで起動してください)")
            return
        m = self.robot.state
        f = m["field"]
        self.scale = min(self.width() / (2 * f["border_x"]), self.height() / (2 * f["border_y"]))
        self.draw_field(p, f)
        self.draw_state(p, m)

    def pt(self, v):
        return QPointF(self.width() / 2 + v[0] * self.scale, self.height() / 2 - v[1] * self.scale)

    def rect_mm(self, x0, y0, x1, y1):
        return QRectF(self.pt((x0, y0)), self.pt((x1, y1))).normalized()

    def draw_field(self, p, f):
        p.setPen(QPen(Qt.white, 2))
        p.setBrush(Qt.NoBrush)
        x, y = f["length"] / 2, f["width"] / 2
        p.drawRect(self.rect_mm(-x, -y, x, y))
        p.drawLine(self.pt((0, -y)), self.pt((0, y)))
        r = f["circle_radius"] * self.scale
        p.drawEllipse(self.pt((0, 0)), r, r)
        for side in (-1, 1):
            p.drawRect(self.rect_mm(side * x, -f["penalty_y"], side * f["penalty_x"], f["penalty_y"]))
            p.drawRect(self.rect_mm(side * x, -f["goal_area_y"], side * f["goal_area_x"], f["goal_area_y"]))
            p.drawRect(self.rect_mm(side * x, -f["goal_width"] / 2, side * (x + f["goal_depth"]), f["goal_width"] / 2))
            p.drawEllipse(self.pt((side * f["penalty_mark_x"], 0)), 3, 3)

    def label(self, p, pos, text):
        p.setPen(Qt.black)
        p.drawText(pos + QPointF(10, -10), text)

    def draw_robot(self, p, pose, color, text, outline=False):
        c = self.pt(pose)
        tri = QPolygonF([c + QPointF(15 * math.cos(-pose[2] + a), 15 * math.sin(-pose[2] + a))
                         for a in (0.0, 2.356, 3.927)])
        p.setBrush(Qt.NoBrush if outline else QBrush(color))
        p.setPen(QPen(color, 2) if outline else QPen(Qt.black, 1))
        p.drawPolygon(tri)
        self.label(p, c, text)

    def draw_dot(self, p, pos, color, text, outline=False, square=False):
        """向きの無いもの。真値 (outline) は枠だけにして、推定と重なっても両方見えるようにする。"""
        c = self.pt(pos)
        p.setBrush(Qt.NoBrush if outline else QBrush(color))
        p.setPen(QPen(color, 2) if outline else QPen(Qt.black, 1))
        if square:
            p.drawRect(QRectF(c.x() - 5, c.y() - 5, 10, 10))
        else:
            p.drawEllipse(c, 8, 8)
        self.label(p, c, text)

    def draw_arrow(self, p, start, end, color, width=3):
        a, b = self.pt(start), self.pt(end)
        p.setPen(QPen(color, width))
        p.drawLine(a, b)
        angle = math.atan2(b.y() - a.y(), b.x() - a.x())
        for side in (-0.5, 0.5):
            p.drawLine(b, b - QPointF(10 * math.cos(angle + side), 10 * math.sin(angle + side)))

    def draw_state(self, p, m):
        pose = m["pose"]
        truth = m.get("truth") if self.show["真値"] else None
        p.setFont(QFont("Arial", 8, QFont.Bold))

        if self.show["軌跡"]:
            for index, color in ((2, TRUTH), (1, TRAJECTORY)):
                points = [self.pt(h[index]) for h in self.robot.history if h[index]]
                p.setPen(QPen(color, 2))
                p.drawPolyline(QPolygonF(points))

        if self.show["自己位置の仮説"]:
            # validity は 0..1。高いほど濃く描く
            for h, validity in m["hypotheses"]:
                color = QColor(255, 255, 0, int(60 + 195 * min(max(validity, 0.0), 1.0)))
                self.draw_arrow(p, h, to_global(h, (400, 0)), color, 2)

        if self.show["白線の観測"]:
            p.setPen(QPen(LINES, 3))
            for a, b in m["lines"]:
                p.drawLine(self.pt(to_global(pose, a)), self.pt(to_global(pose, b)))

        # 歩行の目標と、避けて回る障害物の円 (PathPlanner)
        for center, radius in m.get("path", []):
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(PATH, 2, Qt.DashLine))
            p.drawEllipse(self.pt(to_global(pose, center)), radius * self.scale, radius * self.scale)
        if "walk_target" in m:
            local = m["walk_target"]
            target = (*to_global(pose, local), pose[2] + local[2])
            p.setPen(QPen(PATH, 2, Qt.DashLine))
            p.drawLine(self.pt(pose), self.pt(target))
            self.draw_robot(p, target, TARGET, "Target")

        # 真値 (枠だけ)
        if truth:
            for r in truth["teammates"]:
                self.draw_robot(p, r, TRUTH, "", True)
            for r in truth["opponents"]:
                self.draw_robot(p, r, TRUTH, "", True)

        # 共有込みの味方・敵。自機の観測が上に来るよう先に描く。向きは信頼できないので点で描く
        for r, number in m["global_teammates"]:
            self.draw_dot(p, r, SHARED_ALLY, f"TA{number}")
        for i, o in enumerate(m["global_opponents"]):
            self.draw_dot(p, o, SHARED_OPPONENT, f"T{i + 1}")
        for text, positions, color in (("O", obstacles(m, "Opponent"), OPPONENT), ("A", obstacles(m, "Teammate"), ALLY),
                                       ("N", obstacles(m, None), QColor(Qt.gray))):
            for i, o in enumerate(positions):
                self.draw_dot(p, to_global(pose, o), color, f"{text}{i + 1}", square=True)

        self.draw_robot(p, pose, ROBOT, "Robot")
        if truth:
            self.draw_robot(p, truth["pose"], TRUTH, "GT", True)

        if "team_ball" in m:
            self.draw_dot(p, m["team_ball"], TEAM_BALL, "Shared Ball")
        ball = m.get("ball")
        if ball:
            pos = to_global(pose, ball["local"])
            color = QColor(BALL)
            if ball["age"] > BALL_FRESH_MS:
                color.setAlpha(100)  # しばらく見えていない (予測だけ)
            self.draw_dot(p, pos, color, "Filtered Ball")
            # 0.5 秒で進む距離
            v = rotate(ball["velocity"], pose[2])
            if math.hypot(*v) > 100:
                self.draw_arrow(p, pos, (pos[0] + v[0] * 0.5, pos[1] + v[1] * 0.5), BALL, 2)
            if "kick" in m:
                angle = pose[2] + m["kick"]["direction"]
                length = min(max(m["kick"]["length"], 500), 3000)
                end = (pos[0] + length * math.cos(angle), pos[1] + length * math.sin(angle))
                self.draw_arrow(p, pos, end, KICK)
                self.label(p, self.pt(end), f"kick {m['kick']['length'] / 1000:.1f} m")
        if "ball_percept" in m:
            self.draw_dot(p, to_global(pose, m["ball_percept"]), BALL_PERCEPT, "")
            self.label(p, self.pt(to_global(pose, m["ball_percept"])) + QPointF(0, 26), "Camera Ball")
        if truth:
            self.draw_dot(p, truth["ball"], TRUTH, "", True)


def obstacles(m, kind):
    """kind で終わる種類 (fallen を含む) の障害物のローカル座標。None は味方とも敵とも分からないもの。"""
    return [c for c, t in m["obstacles"]
            if (t.lower().endswith(kind.lower()) if kind else not t.lower().endswith(("opponent", "teammate")))]


def xy(p):
    return f"x={p[0] / 1000:.2f}, y={p[1] / 1000:.2f}"


def half(x):
    return "Own" if x < 0 else "Opponent"


def status_values(robot):
    m = robot.state
    pose, ball = m["pose"], m.get("ball")
    ball_global = to_global(pose, ball["local"]) if ball else None
    secs = int(m["ms_remaining"] / 1000)
    hz = robot.hz()
    target = "--"
    if "walk_target" in m:
        target = xy(to_global(pose, m["walk_target"]))
    return [
        xy(ball["local"]) if ball else "--",
        f"{ball['age'] / 1000:.1f} s ago ({ball['seen_percentage']} %)" if ball else "never",
        xy(m["team_ball"]) if "team_ball" in m else "--",
        half(pose[0]),
        half(ball_global[0]) if ball else "--",
        f"{m['game_state']} ({m['game_phase']})",
        f"{secs} sec ({secs // 60}:{secs % 60:02d})" if secs > 0 else "--",
        m["player_state"],
        m["team_color"],
        f"{m['role']} / {m['position']}",
        m["motion"],
        f"{hz:.1f} Hz ({1000 / hz:.1f} ms)" if hz else "--",
        target,
        "  ".join(f"{n}:{age / 1000:.1f}s" for n, age in sorted(m["team_messages"])) or "--",
        f"{m['pose_quality']} (std {m['pose_std'] / 1000:.2f} m)",
    ]


def position_text(m):
    pose, truth, ball = m["pose"], m.get("truth"), m.get("ball")
    lines = [f"Self Position (Global): {xy(pose)}, theta={math.degrees(pose[2]):.1f} deg"]
    if truth:
        lines.append(f"  Ground Truth:         {xy(truth['pose'])}, theta={math.degrees(truth['pose'][2]):.1f} deg")
    if ball:
        lines.append(f"Ball Position (Local):  {xy(ball['local'])}")
        if truth:
            lines.append(f"  Ground Truth:         {xy(to_local(truth['pose'], truth['ball']))}")
        lines.append(f"Ball Velocity (Local):  {xy(ball['velocity'])} m/s")
        if truth:
            lines.append(f"  Ground Truth:         {xy(rotate(truth['ball_velocity'], -truth['pose'][2]))} m/s")
    if "team_ball" in m:
        lines.append(f"Shared Ball (Global):   {xy(m['team_ball'])}")
    for title, items in (("Opponents Local", obstacles(m, "Opponent")), ("Allies Local", obstacles(m, "Teammate")),
                         ("Unknown Obstacles Local", obstacles(m, None)),
                         ("Shared Opponents Global", m["global_opponents"]),
                         ("Shared Allies Global", [r for r, _ in m["global_teammates"]])):
        lines.append(f"\n{title} ({len(items)}):")
        lines += [f"  {i + 1}: {xy(o)}" for i, o in enumerate(items)]
    return "\n".join(lines)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("B-Human State Monitor")
        self.resize(1600, 950)
        self.robots = {}  # (team, player) -> Robot

        self.field = FieldWidget()
        self.selector = QComboBox()
        self.selector.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.connection = QLabel()
        toggles = QHBoxLayout()
        toggles.addWidget(QLabel("ロボット:"))
        toggles.addWidget(self.selector)
        for name, default in (("真値", True), ("軌跡", False), ("自己位置の仮説", False), ("白線の観測", False)):
            box = QCheckBox(name)
            box.toggled.connect(lambda on, name=name: self.field.show.__setitem__(name, on))
            self.field.show[name] = default
            box.setChecked(default)
            toggles.addWidget(box)
        toggles.addStretch()
        toggles.addWidget(self.connection)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addLayout(toggles)
        left_layout.addWidget(self.field, 1)

        status_group = QGroupBox("Status Information")
        grid = QGridLayout(status_group)
        grid.setVerticalSpacing(1)
        self.status = []
        for i, name in enumerate(STATUS):
            grid.addWidget(QLabel(name + ":"), i, 0)
            self.status.append(QLabel("--"))
            grid.addWidget(self.status[-1], i, 1)
        grid.setColumnStretch(1, 1)

        error_group = QGroupBox(f"真値との誤差 (直近 {WINDOW_S:.0f} 秒)")
        self.table = QTableWidget(len(ERRORS), 4)
        self.table.setHorizontalHeaderLabels(["現在", "RMS", "最大", "サンプル"])
        self.table.setVerticalHeaderLabels([f"{name} [{unit}]" for _, name, unit, _ in ERRORS])
        self.table.horizontalHeader().setMinimumSectionSize(40)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setFixedHeight(self.table.verticalHeader().length() + 32)
        for row in range(len(ERRORS)):
            for column in range(4):
                item = QTableWidgetItem("--")
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, column, item)
        QVBoxLayout(error_group).addWidget(self.table)

        position_group = QGroupBox("Position Information [m]")
        self.position = QTextEdit()
        self.position.setReadOnly(True)
        self.position.setFont(QFont("Monospace", 9))
        QVBoxLayout(position_group).addWidget(self.position)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(status_group)
        right_layout.addWidget(error_group)
        right_layout.addWidget(position_group, 1)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([1040, 560])
        self.setCentralWidget(splitter)

        self.socket = QUdpSocket(self)
        if not self.socket.bind(QHostAddress.LocalHost, PORT):
            sys.exit(f"UDP {PORT} を開けません ({self.socket.errorString()})。もう 1 つ起動していませんか?")
        self.socket.readyRead.connect(self.receive)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(33)

    def receive(self):
        while self.socket.hasPendingDatagrams():
            data = bytes(self.socket.receiveDatagram().data())
            try:
                m = json.loads(data)
                key = (m["team"], m["player"])
                robot = self.robots.get(key) or Robot()
                robot.add(m)
            except (ValueError, KeyError, TypeError) as e:
                print(f"読めないパケット: {e!r}", file=sys.stderr)
                continue
            if key not in self.robots:
                self.robots[key] = robot
                index = sorted(self.robots).index(key)
                self.selector.insertItem(index, f"team {key[0]} / player {key[1]}", key)

    def refresh(self):
        for r in self.robots.values():
            r.silent_ms += self.timer.interval()
        robot = self.robots.get(self.selector.currentData())
        self.field.robot = robot
        self.field.update()
        if not robot:
            return
        stale = robot.silent_ms > STALE_MS
        self.connection.setText(f"受信が {robot.silent_ms / 1000:.0f} 秒途切れています" if stale else "受信中")
        self.connection.setStyleSheet("color: red; font-weight: bold" if stale else "")
        for label, value in zip(self.status, status_values(robot)):
            label.setText(value)
        for row, (key, _, _, factor) in enumerate(ERRORS):
            values = np.array([h[3][key] for h in robot.history if key in h[3]]) * factor
            now = robot.history[-1][3].get(key)
            texts = ["--" if now is None else f"{now * factor:.2f}", "--", "--", str(len(values))]
            if len(values):
                texts[1:3] = [f"{math.sqrt(np.mean(values ** 2)):.2f}", f"{values.max():.2f}"]
            for column, text in enumerate(texts):
                self.table.item(row, column).setText(text)
        # 選択やスクロールの位置を保つため、変わったときだけ書き換える
        text = position_text(robot.state)
        if text != self.position.toPlainText():
            scroll = self.position.verticalScrollBar().value()
            self.position.setPlainText(text)
            self.position.verticalScrollBar().setValue(scroll)


def self_check():
    # 真の自己位置 (1 m, 2 m, 90 度)、ボールはその正面 1 m。自己位置推定だけが x に 100 mm ずれている
    m = {"pose": [1100, 2000, math.pi / 2],
         "ball": {"local": [1000, 0], "velocity": [500, 0], "age": 0, "seen_percentage": 100},
         "ball_percept": [1000, 30], "global_opponents": [[0, 0], [5000, 0]],
         "truth": {"pose": [1000, 2000, math.pi / 2], "ball": [1000, 3000], "ball_velocity": [0, 500],
                   "teammates": [], "opponents": [[0, 200, 0]]}}
    e = compute_errors(m)
    expected = {"pose": 100, "yaw": 0, "ball_local": 0, "ball_global": 100, "ball_velocity": 0, "percept": 30,
                "opponents": (200 + math.hypot(5000, 200)) / 2}
    assert e.keys() == expected.keys() and all(abs(e[k] - v) < 1e-6 for k, v in expected.items()), e
    m["ball"]["age"] = BALL_FRESH_MS + 1
    assert "ball_local" not in compute_errors(m)
    m["pose"][2] = -math.pi + 0.1
    m["truth"]["pose"][2] = math.pi - 0.1
    assert abs(compute_errors(m)["yaw"] - 0.2) < 1e-6
    del m["truth"]
    assert compute_errors(m) == {}
    print("ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-check", action="store_true", help="誤差計算の確認だけして終わる")
    if parser.parse_args().self_check:
        self_check()
        return
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

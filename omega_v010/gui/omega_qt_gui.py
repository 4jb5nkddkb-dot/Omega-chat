#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Omega 小世界 GUI — PySide6 外壳（水墨风）。

和旧 tkinter 外壳（omega_world_gui.py）同一套逻辑层（game_core.Game），
只重写表现层：7 个页签、地图、终端日志、走动/动作/问问题、卡册、视频、
课程、世界日志、内核自动跑 12 步、存档读写，功能一一对上。存档格式
（world_save.json、player_progress.json、gacha_progress.json、
dialog_log.jsonl）原样保留，老存档照常读。

水墨主题：宣纸米白底、墨色字、朱砂点缀、留白；等宽字体只留在终端输出区；
顶栏压成一行；封面（omega_v010/packaging/omega_cover_600x800.png，
没有时用 gui/assets/cover_ink_600x800.png）做顶栏配图和窗口图标。
LGPL 的 PySide6，不是 PyQt6。

启动：python omega_qt_gui.py [--ckpt 模型.npz]（不给就弹文件框选模型）。
"""
import argparse
import math
import os
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from PySide6.QtCore import Qt, QTimer, QRectF, QPointF
from PySide6.QtGui import (QAction, QBrush, QColor, QFont, QIcon, QPainter,
                           QPen, QPixmap, QTextCharFormat, QTextCursor)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox,
                               QFileDialog, QFrame, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QMainWindow, QMessageBox, QPlainTextEdit,
                               QPushButton, QScrollArea, QSizePolicy,
                               QStatusBar, QTabWidget, QVBoxLayout, QWidget)

import agent_runtime as ar
import world_state as ws  # 先于 world_anchor/world_loop 导入（见 game_core.py
# 的注释）：那两个模块导入时会把旧镜像插到 sys.path 最前面。
import kernel_autoplay as ka
import world_anchor as wa
import world_loop as wl
import world_persist as wp
import world_self_probe as wsp
from game_core import Game, LOCATIONS
from player_progress import PlayerProgress
import gacha as gz  # 抽卡：60 张卡池 + 开包经济（v0.1.4，见 gacha.py）
import video_maker as vm  # 视频：输入提示词生成 MP4（v0.1.6，见 video_maker.py）

PERSONAS = ["omega", "紫薇", "悟空", "一一", "Dayan"]
AUTO_STEPS = 12
VERSION = "v0.1.7"

# ---- 水墨色板（宣纸底、墨字、朱砂点缀）----
PAPER = "#f4efe4"        # 宣纸底
PAPER_PANEL = "#ece5d2"  # 面板底（地图 / 终端）
CARD = "#faf6ec"         # 卡片底
INPUT_BG = "#fbf8ef"     # 输入框底
INK = "#2b2620"          # 墨（主文字）
INK_SOFT = "#6f6656"     # 淡墨（次要文字）
VERMILION = "#b03a2e"    # 朱砂（点缀 / 答错 / SSR）
VERMILION_DARK = "#8f2f26"
INDIGO = "#3a5a7c"       # 黛青（你 / SR）
PINE = "#2f6b4f"         # 松绿（答对）
BORDER = "#c9bda1"       # 淡墨描边
DIM = "#a89e8a"          # 没抽到的卡：淡墨空位
# 卡册稀有度配色：印章色（和顶栏 pill 的做法一样：淡底 + 彩色字）
RARITY_COLOR = {"SSR": VERMILION, "SR": INDIGO, "R": "#5a5348", "C": "#9a9184"}
FONT_UI = "Microsoft YaHei"
FONT_MONO = "Consolas"
# 地图地点英文副标（和旧版一致，只做展示）
LOC_EN = {"花果山": "FLOWER FRUIT MT", "水帘洞": "WATER CURTAIN",
          "高老庄": "GAO VILLAGE", "流沙河": "SAND RIVER",
          "取经路": "PILGRIM ROAD", "南海": "SOUTH SEA", "天宫": "HEAVEN"}

INK_QSS = f"""
QMainWindow, QWidget {{ background: {PAPER}; color: {INK}; }}
QLabel {{ color: {INK}; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 3px;
    margin-top: 10px; padding-top: 6px; background: {PAPER}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px;
    color: {INK_SOFT}; font-family: "{FONT_MONO}"; font-size: 10pt; }}
QPushButton {{ background: {CARD}; color: {INK}; border: 1px solid {BORDER};
    border-radius: 3px; padding: 5px 12px; }}
QPushButton:hover {{ background: #f3e9d6; border-color: {VERMILION}; }}
QPushButton:disabled {{ color: {DIM}; border-color: {BORDER}; }}
QPushButton[current="true"] {{ background: {VERMILION}; color: {CARD};
    border-color: {VERMILION_DARK}; font-weight: bold; }}
QPushButton#autoBtn {{ background: {VERMILION}; color: {CARD}; font-size: 11pt;
    font-weight: bold; padding: 7px 16px; border: 1px solid {VERMILION_DARK}; }}
QPushButton#autoBtn:hover {{ background: {VERMILION_DARK}; }}
QPushButton#autoBtn:disabled {{ background: #d8cfba; color: {INK_SOFT};
    border-color: {BORDER}; }}
QLineEdit, QComboBox {{ background: {INPUT_BG}; color: {INK};
    border: 1px solid {BORDER}; border-radius: 3px; padding: 4px 6px;
    selection-background-color: #e8dcc4; }}
QComboBox::drop-down {{ border: none; }}
QCheckBox {{ color: {INK_SOFT}; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; background: {PAPER}; }}
QTabBar::tab {{ background: {PAPER_PANEL}; color: {INK_SOFT};
    border: 1px solid {BORDER}; border-bottom: none; padding: 6px 12px; }}
QTabBar::tab:selected {{ background: {PAPER}; color: {VERMILION};
    font-weight: bold; border-top: 2px solid {VERMILION}; }}
QPlainTextEdit, QListWidget {{ background: {PAPER_PANEL}; color: {INK};
    border: 1px solid {BORDER}; selection-background-color: #e8dcc4; }}
QScrollArea {{ border: none; background: {PAPER}; }}
QStatusBar {{ background: {PAPER_PANEL}; color: {INK_SOFT}; }}
QLabel#pill {{ background: {CARD}; border: 1px solid {BORDER};
    border-radius: 3px; padding: 3px 8px; }}
QLabel#titleBig {{ font-size: 15pt; font-weight: bold; color: {INK}; }}
QLabel#titleSub {{ font-size: 8pt; color: {INK_SOFT}; }}
QLabel#mapTitle {{ font-size: 13pt; font-weight: bold; color: {INK}; }}
"""


def find_cover_image():
    """视觉锚：正式封面优先（packaging/omega_cover_600x800.png），
    没有时用 gui/assets 里的底子图；都没有返回 None，界面照常跑。
    打包后（frozen）再看 exe 同目录（datas 落在 onedir 根）。"""
    cands = [HERE.parent / "packaging" / "omega_cover_600x800.png",
             HERE / "assets" / "cover_ink_600x800.png"]
    if getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent
        cands += [root / "omega_cover_600x800.png",
                  root / "assets" / "cover_ink_600x800.png"]
    for p in cands:
        if p.is_file():
            return str(p)
    return None


def find_cover_wide():
    """地图淡底：gui/assets 里的横版水墨，没有时用 itch 横版封面，
    再没有就纯色画。打包后（frozen）再看 exe 同目录。"""
    cands = [HERE / "assets" / "cover_ink_wide.png",
             HERE.parent / "packaging" / "omega_cover_itch_630x500.png"]
    if getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent
        cands += [root / "assets" / "cover_ink_wide.png",
                  root / "omega_cover_itch_630x500.png"]
    for p in cands:
        if p.is_file():
            return str(p)
    return None


class InkMapWidget(QWidget):
    """水墨地图：宣纸底 + 横版水墨淡底 + 淡墨双轨道 + 朱砂中心核 +
    在场人物节点 + 可拾取物品角标 + 左上地点标题。只画画，不读模型，
    没加载游戏时画占位（和旧版星图一样）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(150)
        # 纵向用 Preferred 不能用 Fixed：Fixed + 超高布局时，布局会把地图
        # 按压扁的高度排位，而 minimumHeight 又把实际几何顶回 150，
        # 和下面的状态行重叠（2026-12-08 离屏复现）。
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._game = None
        self._wide = None
        wide = find_cover_wide()
        if wide:
            self._wide = QPixmap(wide)

    def sizeHint(self):
        # 必须给有效值：QWidget 默认 sizeHint 无效时，过约束布局会按很小
        # 的高度排它，而 minimumHeight 又把实际几何顶回 150，造成和
        # 下面状态行的重叠（2026-12-08 离屏复现）。
        from PySide6.QtCore import QSize
        return QSize(750, 150)

    def set_game(self, game):
        self._game = game
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(PAPER_PANEL))
        # 横版水墨淡底：盖一层半透明宣纸，只留淡影。
        if self._wide is not None and not self._wide.isNull():
            scaled = self._wide.scaled(w, h, Qt.KeepAspectRatioByExpanding,
                                       Qt.SmoothTransformation)
            x = (scaled.width() - w) // 2
            y = (scaled.height() - h) // 2
            p.drawPixmap(0, 0, scaled.copy(x, y, w, h))
            p.fillRect(0, 0, w, h, QColor(244, 239, 228, 178))
        cx, cy = w // 2, h // 2
        # 轨道半径随高度缩放：矮屏上不裁出界。
        rox, roy = min(175, w // 2 - 10), min(88, h // 2 - 6)
        rix, riy = min(112, w // 2 - 10), min(56, h // 2 - 14)
        # 四角定位框（淡墨细线）。
        p.setPen(QPen(QColor(INK), 2))
        for x0, y0, dx, dy in ((8, 8, 1, 1), (w - 8, 8, -1, 1),
                               (8, h - 8, 1, -1), (w - 8, h - 8, -1, -1)):
            p.drawLine(x0, y0 + 14 * dy, x0, y0)
            p.drawLine(x0, y0, x0 + 14 * dx, y0)
        # 双轨道（淡墨虚线椭圆）。
        pen = QPen(QColor("#8a7a5c"))
        pen.setStyle(Qt.DashLine)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QRectF(cx - rox, cy - roy, 2 * rox, 2 * roy))
        p.drawEllipse(QRectF(cx - rix, cy - riy, 2 * rix, 2 * riy))
        # 中心核：朱砂圆 + 宣纸亮心 + 人名。
        p.setPen(QPen(QColor("#fbf8ef"), 1))
        p.setBrush(QBrush(QColor(VERMILION)))
        p.drawEllipse(QPointF(cx, cy), 34, 34)
        p.setBrush(QBrush(QColor("#fbf8ef")))
        p.drawEllipse(QPointF(cx, cy), 20, 20)
        p.setPen(QPen(QColor("#1a0d02")))
        p.setFont(QFont(FONT_UI, 11, QFont.Bold))
        p.drawText(QRectF(cx - 34, cy - 16, 68, 22),
                   Qt.AlignCenter, "欧米伽")
        p.setFont(QFont(FONT_MONO, 7))
        p.setPen(QPen(QColor("#3a1a04")))
        p.drawText(QRectF(cx - 34, cy + 8, 68, 14),
                   Qt.AlignCenter, "OMEGA · YOU")
        # 状态（有游戏才读；没游戏画占位）。
        loc, step, chars, items = "—", 0, [], []
        if self._game is not None:
            st = self._game.state
            loc = st.visitor_location
            step = st.time_step
            chars = st.present_characters()
            items = st.present_items()
        # 在场人物 → 内轨道节点（黛青框圆，字取名字首字）；随步数缓慢转。
        n = len(chars)
        for i, name in enumerate(chars):
            ang = math.radians(200 + i * (360.0 / max(n, 1)) + step * 10)
            x = cx + rix * math.cos(ang)
            y = cy + riy * math.sin(ang)
            self._node(p, x, y, name[0], INDIGO)
        # 首件可见物品 → 外轨道朱砂节点 + 右下角标。
        if items:
            ang = math.radians(45 + step * 10)
            x = cx + rox * math.cos(ang)
            y = cy + roy * math.sin(ang)
            self._node(p, x, y, items[0][0], VERMILION)
            tag = f"{items[0]} · 可拾取"
            p.setFont(QFont(FONT_MONO, 10))
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(tag)
            tx = w - 16 - tw
            ty = h - 23
            p.setPen(QPen(QColor(VERMILION), 1))
            p.setBrush(QBrush(QColor("#fbf8ef")))
            p.drawRect(tx - 8, ty - 14, tw + 16, 20)
            p.setPen(QPen(QColor(VERMILION)))
            p.drawText(tx, ty, tag)
        # 左上地点标题：地点名 + 英文副标 + 步数/在场人数。
        p.setPen(QPen(QColor(INK)))
        p.setFont(QFont(FONT_UI, 14, QFont.Bold))
        p.drawText(16, 30, loc)
        p.setPen(QPen(QColor(INDIGO)))
        p.setFont(QFont(FONT_MONO, 9))
        p.drawText(16, 52, LOC_EN.get(loc, ""))
        p.setPen(QPen(QColor(INK_SOFT)))
        p.drawText(16, 68, f"STEP {step} · 在场 {len(chars)} 人")

    @staticmethod
    def _node(p, x, y, label, color):
        p.setPen(QPen(QColor(color), 1))
        p.setBrush(QBrush(QColor(PAPER)))
        p.drawEllipse(QPointF(x, y), 16, 16)
        p.setPen(QPen(QColor(color)))
        p.setFont(QFont(FONT_UI, 13))
        p.drawText(QRectF(x - 16, y - 12, 32, 24), Qt.AlignCenter, label)


class MainWindow(QMainWindow):
    def __init__(self, ckpt=None, data_dir=None):
        super().__init__()
        self.data_dir = data_dir
        self.setWindowTitle(f"Omega 小世界 {VERSION}")
        screen = QApplication.primaryScreen().availableGeometry()
        _h = min(880, max(620, screen.height() - 60))
        self.resize(780, _h)
        self.setMinimumSize(700, 700)
        cover = find_cover_image()
        if cover:
            self.setWindowIcon(QIcon(cover))
        self.game = None
        self.busy = False
        self.auto_running = False
        self.auto_left = 0
        self.driver = None  # 内核自动玩的桥接器驱动（未启动时为空）
        self.move_buttons = {}  # 地点 -> 走动按钮（当前位置高亮用）
        self._video_thread = None
        self._video_result = None
        self._video_progress = None
        self.video_busy = False
        self._build()
        self.setStatusBar(QStatusBar(self))
        self.statusBar().showMessage("正在准备…")
        self._set_enabled(False)
        QTimer.singleShot(200, lambda: self._startup(ckpt))

    # ---- 界面搭建 ----
    def _build(self):
        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)

        # ---- 顶栏一行：封面小图 + 标题 + 人格 / 意图 + 记录对话 ----
        top = QHBoxLayout()
        top.setSpacing(6)
        cover = find_cover_image()
        if cover:
            pm = QPixmap(cover)
            thumb = QLabel()
            thumb.setPixmap(pm.scaled(52, 70, Qt.KeepAspectRatio,
                                      Qt.SmoothTransformation))
            thumb.setStyleSheet(f"border: 1px solid {BORDER};")
            top.addWidget(thumb)
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        t1 = QLabel("小世界")
        t1.setObjectName("titleBig")
        title_box.addWidget(t1)
        t2 = QLabel("OMEGA · 取经 · 水墨文字冒险")
        t2.setObjectName("titleSub")
        title_box.addWidget(t2)
        top.addLayout(title_box)
        top.addStretch(1)
        top.addWidget(QLabel("人格："))
        self.persona_cb = QComboBox()
        self.persona_cb.addItems(PERSONAS)
        self.persona_cb.setCurrentText("omega")
        self.persona_cb.setFixedWidth(90)
        top.addWidget(self.persona_cb)
        top.addWidget(QLabel("我想："))
        self.intent_edit = QLineEdit()
        self.intent_edit.setFixedWidth(160)
        top.addWidget(self.intent_edit)
        self.apply_btn = QPushButton("应用")
        self.apply_btn.clicked.connect(self._apply_self)
        top.addWidget(self.apply_btn)
        self.archive_cb = QCheckBox("记录对话")
        self.archive_cb.setChecked(True)
        self.archive_cb.toggled.connect(self._toggle_archive)
        top.addWidget(self.archive_cb)
        layout.addLayout(top)

        # ---- 状态 pill 行 ----
        pills = QHBoxLayout()
        pills.setSpacing(6)
        self.step_label = self._pill("第 0 步 STEP 0", INDIGO)
        self.day_label = self._pill("白天 DAY", VERMILION)
        self.score_label = self._pill("答对 0 / 0", INDIGO)
        self.progress_label = self._pill("足迹 0/7 · 拾取 0/6", PINE)
        self.pack_label = self._pill("卡包 0", VERMILION)
        self.album_label = self._pill("卡册 · 已遇见 0 张", INDIGO)
        for w in (self.step_label, self.day_label, self.score_label,
                  self.progress_label, self.pack_label, self.album_label):
            pills.addWidget(w)
        pills.addStretch(1)
        layout.addLayout(pills)

        # ---- 世界状态：水墨地图 + 六行状态 ----
        wf = QGroupBox("世界状态")
        wf_layout = QVBoxLayout(wf)
        wf_layout.setContentsMargins(6, 2, 6, 6)
        self.map_widget = InkMapWidget()
        wf_layout.addWidget(self.map_widget)
        self.world_labels = {}
        for key in ("地点", "时间", "在场人物", "可见物品", "随身物品", "自我"):
            row = QHBoxLayout()
            k = QLabel(key + "：")
            k.setFixedWidth(64)
            k.setStyleSheet(f"color: {INK_SOFT};")
            v = QLabel("—")
            row.addWidget(k)
            row.addWidget(v, 1)
            wf_layout.addLayout(row)
            self.world_labels[key] = v
        layout.addWidget(wf)

        # ---- 终端：只读，等宽字体，发言按角色着色；是唯一的伸缩行，
        # 矮屏上只压它（和旧版 tkinter 的 grid 一样），不压别的行。
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont(FONT_MONO, 10))
        self.log.setMinimumHeight(60)
        layout.addWidget(self.log, 1)

        # ---- 七页签 ----
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self._build_move_tab()
        self._build_action_tab()
        self._build_ask_tab()
        self._build_album_tab()
        self._build_video_tab()
        self._build_lessons_tab()
        self._build_world_log_tab()

        # ---- 底栏：内核自动运行 + 停 + 状态 ----
        bottom = QHBoxLayout()
        self.auto_btn = QPushButton(">> 内核自动运行 · AUTO-RUN 12 STEPS")
        self.auto_btn.setObjectName("autoBtn")
        self.auto_btn.clicked.connect(self._auto_start)
        bottom.addWidget(self.auto_btn)
        self.stop_btn = QPushButton("停")
        self.stop_btn.clicked.connect(self._auto_stop)
        self.stop_btn.setEnabled(False)
        bottom.addWidget(self.stop_btn)
        self.auto_label = QLabel("")
        self.auto_label.setStyleSheet(f"color: {INK_SOFT};")
        bottom.addWidget(self.auto_label, 1)
        layout.addLayout(bottom)

    @staticmethod
    def _pill(text, color):
        lab = QLabel(text)
        lab.setObjectName("pill")
        lab.setStyleSheet(f"color: {color};")
        return lab

    def _set_enabled(self, on):
        self.persona_cb.setEnabled(on)
        self.auto_btn.setEnabled(on)

    def _set_status(self, text):
        self.statusBar().showMessage(text)

    # ---- 页签 ----
    def _build_move_tab(self):
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(4, 4, 4, 4)
        for loc in LOCATIONS:
            b = QPushButton(loc)
            b.setFixedWidth(72)
            b.clicked.connect(lambda _c=False, d=loc: self._do(
                f"去{loc}", lambda: self.game.move(d)))
            row.addWidget(b)
            self.move_buttons[loc] = b
        row.addStretch(1)
        self.tabs.addTab(page, "走动 MOVE")

    def _build_action_tab(self):
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(4, 4, 4, 4)
        b = QPushButton("查看")
        b.setFixedWidth(72)
        b.clicked.connect(lambda: self._do("查看", self.game.look))
        row.addWidget(b)
        self.take_box = QHBoxLayout()
        row.addLayout(self.take_box)
        self.talk_box = QHBoxLayout()
        row.addLayout(self.talk_box)
        row.addStretch(1)
        self.tabs.addTab(page, "动作 ACTION")

    def _build_ask_tab(self):
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(4, 4, 4, 4)
        self.ask_buttons = []
        for qi, q in enumerate(wsp.QUESTIONS):
            b = QPushButton(q)
            b.clicked.connect(lambda _c=False, i=qi: self._do(
                f"问：{wsp.QUESTIONS[i]}", lambda: self.game.ask(i)))
            row.addWidget(b)
            self.ask_buttons.append(b)
        self.free_edit = QLineEdit()
        self.free_edit.setFixedWidth(180)
        row.addWidget(self.free_edit)
        send = QPushButton("发送")
        send.clicked.connect(self._ask_free)
        row.addWidget(send)
        row.addStretch(1)
        self.tabs.addTab(page, "问问题 ASK")

    def _build_album_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        head = QHBoxLayout()
        self.album_count_label = QLabel("卡册 · 已遇见 0 张 · 尘 0")
        head.addWidget(self.album_count_label)
        head.addStretch(1)
        self.pack_btn = QPushButton("开包（0 包）")
        self.pack_btn.clicked.connect(self._open_pack)
        head.addWidget(self.pack_btn)
        layout.addLayout(head)
        # 卡片区 + 对战区同在一个滚动区里：页签最小高度只剩滚动区
        # 的最小值，矮屏上不顶别的行（2026-12-08：卡册页签太高会把
        # 世界状态组挤到最小以下，地图和状态行重叠）。
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(0, 0, 0, 0)
        inner = QWidget()
        self.album_grid = QGridLayout(inner)
        self.album_grid.setSpacing(2)
        self.album_chips = {}
        self.album_headers = {}
        for c in range(10):
            self.album_grid.setColumnStretch(c, 1)
        row = 0
        for kind in ("人物", "法宝", "地点"):
            cards = [c for c in gz.CARDS if c["kind"] == kind]
            hdr = QLabel(f"{kind} · 已遇见 0 张")
            hdr.setStyleSheet(f"color: {INK_SOFT}; font-weight: bold;")
            self.album_grid.addWidget(hdr, row, 0, 1, 10)
            self.album_headers[kind] = hdr
            row += 1
            for i, c in enumerate(cards):
                lab = QLabel("？？？")
                lab.setAlignment(Qt.AlignCenter)
                lab.setStyleSheet(f"color: {DIM}; background: {PAPER_PANEL};"
                                  f"border: 1px solid {BORDER}; padding: 2px;")
                self.album_grid.addWidget(lab, row + i // 10, i % 10)
                self.album_chips[c["name"]] = lab
            row += (len(cards) + 9) // 10
        scroll_layout.addWidget(inner)
        # 对战 + 分享（v0.1.7）：Boss 一直在，想打就打；分享一天 1 包。
        bframe = QGroupBox("对战 BATTLE · 分享 SHARE")
        bl = QVBoxLayout(bframe)
        self.boss_label = QLabel("Boss：—")
        self.team_label = QLabel("你的战队：—")
        self.record_label = QLabel("战绩：胜 0 负 0 · Boss 胜场 0")
        self.battle_label = QLabel("有 5 张卡才能出战。")
        for w in (self.boss_label, self.team_label, self.record_label):
            bl.addWidget(w)
        brow = QHBoxLayout()
        self.boss_btn = QPushButton("挑战 Boss")
        self.boss_btn.clicked.connect(self._challenge_boss)
        brow.addWidget(self.boss_btn)
        self.rival_btn = QPushButton("切磋对手")
        self.rival_btn.clicked.connect(self._practice_battle)
        brow.addWidget(self.rival_btn)
        self.share_btn = QPushButton("分享得包")
        self.share_btn.clicked.connect(self._share_card)
        brow.addWidget(self.share_btn)
        brow.addStretch(1)
        bl.addLayout(brow)
        bl.addWidget(self.battle_label)
        scroll_layout.addWidget(bframe)
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll, 1)
        self.tabs.addTab(page, "卡册 ALBUM")

    def _build_video_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        row.addWidget(QLabel("提示词："))
        self.video_edit = QLineEdit()
        self.video_edit.setFixedWidth(240)
        row.addWidget(self.video_edit)
        self.video_btn = QPushButton("生成视频")
        self.video_btn.clicked.connect(self._video_generate)
        row.addWidget(self.video_btn)
        self.video_status_label = QLabel(
            "输入一句提示词，比如“孙悟空在花果山练功”，生成 5 秒视频。")
        self.video_status_label.setWordWrap(True)
        row.addWidget(self.video_status_label, 1)
        layout.addLayout(row)
        lrow = QHBoxLayout()
        self.video_list = QListWidget()
        self.video_list.setFixedHeight(52)
        lrow.addWidget(self.video_list, 1)
        brow = QVBoxLayout()
        b1 = QPushButton("打开播放")
        b1.clicked.connect(self._video_open)
        brow.addWidget(b1)
        b2 = QPushButton("刷新列表")
        b2.clicked.connect(self._refresh_video)
        brow.addWidget(b2)
        lrow.addLayout(brow)
        layout.addLayout(lrow)
        self.tabs.addTab(page, "视频 VIDEO")

    def _build_lessons_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        self.lesson_tv = None
        self.lesson_dir = self._find_lessons_dir()
        top = QHBoxLayout()
        self.lesson_status_label = QLabel("课程")
        top.addWidget(self.lesson_status_label)
        top.addWidget(QLabel("第 2 课动手跑探针那一步在开发工作台上做，"
                             "这里只读课、打勾。"))
        top.addStretch(1)
        layout.addLayout(top)
        if self.lesson_dir is None:
            layout.addWidget(QLabel("课程文件夹没找到：这次安装没带课程，"
                                    "游戏其他玩法不受影响。"))
            self.tabs.addTab(page, "课程 LESSONS")
            return
        try:
            sys.path.insert(0, str(self.lesson_dir))
            import track_viewer as ltv
        except Exception as e:
            layout.addWidget(QLabel(f"课程读不出来：{e}"))
            self.tabs.addTab(page, "课程 LESSONS")
            return
        self.lesson_tv = ltv
        self.lesson_manifest = ltv.load_manifest(
            self.lesson_dir / "lessons.json")
        self.lessons = self.lesson_manifest["lessons"]
        self.lesson_progress_path = self.lesson_dir / "progress.json"
        self.lesson_progress = ltv.load_progress(
            self.lesson_progress_path,
            [l["id"] for l in self.lessons])
        for l in self.lessons:
            self.lesson_progress.setdefault("lessons", {}).setdefault(
                l["id"], {"done": False, "done_at": None, "note": ""})
        self.lesson_current = 0
        main = QHBoxLayout()
        self.lesson_list = QListWidget()
        self.lesson_list.setFixedWidth(300)
        self.lesson_list.currentRowChanged.connect(
            lambda i: self._select_lesson(i))
        main.addWidget(self.lesson_list)
        self.lesson_text = QPlainTextEdit()
        self.lesson_text.setReadOnly(True)
        main.addWidget(self.lesson_text, 1)
        layout.addLayout(main, 1)
        bottom = QHBoxLayout()
        bottom.addWidget(QLabel("你的观察（一句）："))
        self.lesson_note_edit = QLineEdit()
        bottom.addWidget(self.lesson_note_edit, 1)
        b1 = QPushButton("标记完成")
        b1.clicked.connect(self._lesson_mark_done)
        bottom.addWidget(b1)
        b2 = QPushButton("取消完成")
        b2.clicked.connect(self._lesson_unmark)
        bottom.addWidget(b2)
        layout.addLayout(bottom)
        self._refresh_lessons()
        self._select_lesson(0)
        self.tabs.addTab(page, "课程 LESSONS")

    def _build_world_log_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(QLabel("世界记得最近 12 件事。不催你，不记分，"
                                "只是发生过。"))
        self.world_log_text = QPlainTextEdit()
        self.world_log_text.setReadOnly(True)
        layout.addWidget(self.world_log_text, 1)
        self.tabs.addTab(page, "世界日志 LOG")


    # ---- 启动 / 状态刷新 ----
    def _startup(self, ckpt):
        if ckpt is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "选一个模型产品（.npz）", str(HERE),
                "NumPy 模型 (*.npz);;全部文件 (*.*)")
            if not path:
                QMessageBox.information(self, "Omega 小世界", "没有选模型，退出。")
                self.close()
                return
            ckpt = path
        self._set_status(f"正在加载模型 {Path(ckpt).name}…")
        try:
            self.game = Game(ckpt, data_dir=self.data_dir)
        except Exception as e:
            QMessageBox.critical(self, "加载失败", f"模型加载失败：\n{e}")
            self.close()
            return
        self.map_widget.set_game(self.game)
        self._set_enabled(True)
        prov = getattr(self.game.model, "provenance", None)
        src = (f" 来源 {prov['source_sha256'][:12]}…"
               if prov and prov.get("source_sha256") else "（无来源元数据）")
        self._set_status(f"模型 {Path(ckpt).name}（{self.game.step} 步）已加载{src}，开始玩吧。")
        if self.game.restored:
            self._log(f"欢迎回来。你在{self.game.state.visitor_location}，"
                      f"第{self.game.state.time_step}步"
                      f"{self.game.state.day_night()}。世界还记得上次的事，"
                      "日志页签里能看到。")
        else:
            self._log(f"欢迎来到小世界。你在{self.game.state.visitor_location}，"
                      f"{self.game.state.day_night()}。")
        self._refresh_world()
        if self.game.presence_packs:
            self._log(f"在场就有：这次来了 {self.game.presence_packs} 包卡包，卡册页签里能开。")
        self._refresh_video()

    def _apply_self(self):
        if not self.game:
            return
        self.game.me.set_persona(self.persona_cb.currentText())
        self.game.me.set_intent(self.intent_edit.text().strip())
        self.game.save_world()  # 自我设定也是世界的一部分，改了就存
        self._log(f"你现在是{self.game.me.persona}。想：{self.intent_edit.text().strip() or '（无）'}")
        self._refresh_world()

    def _toggle_archive(self):
        if self.game:
            self.game.archive_on = self.archive_cb.isChecked()

    def _refresh_world(self):
        if not self.game:
            return
        st = self.game.state
        join = lambda xs: "、".join(xs) if xs else "无"
        self.world_labels["地点"].setText(st.visitor_location)
        self.world_labels["时间"].setText(f"第 {st.time_step} 步 {st.day_night()}")
        self.world_labels["在场人物"].setText(join(st.present_characters()))
        self.world_labels["可见物品"].setText(join(st.present_items()))
        self.world_labels["随身物品"].setText(join(st.carried_items()))
        self.world_labels["自我"].setText(self.game.me.anchor_lines())
        self.score_label.setText(f"答对 {self.game.correct} / {self.game.total}")
        self.progress_label.setText(self.game.progress.progress_text())
        self.pack_label.setText(f"卡包 {self.game.gacha.packs}")
        self.album_label.setText(f"卡册 · 已遇见 {self.game.gacha.owned_count()} 张")
        self._refresh_album()
        if hasattr(self, "boss_label"):
            self._refresh_battle()
        if hasattr(self, "lesson_status_label") and self.lesson_tv is not None:
            self._refresh_lessons()
        self.step_label.setText(f"第 {st.time_step} 步 STEP {st.time_step}")
        self.day_label.setText(f"{st.day_night()} "
                               f"{'NIGHT' if st.day_night() == '夜晚' else 'DAY'}")
        # 当前位置的走动按钮高亮（朱砂底）。
        for loc, b in self.move_buttons.items():
            b.setProperty("current", loc == st.visitor_location)
            b.style().unpolish(b)
            b.style().polish(b)
        self.map_widget.update()
        for box, items, verb, fn in (
                (self.take_box, st.present_items(), "拾取", self.game.take),
                (self.talk_box, st.present_characters(), "对话", self.game.talk)):
            while box.count():
                w = box.takeAt(0).widget()
                if w is not None:
                    w.deleteLater()
            if not items:
                box.addWidget(QLabel(f"{verb}：无"))
            for name in items:
                b = QPushButton(f"{verb}{name}")
                b.clicked.connect(lambda _c=False, n=name, f=fn, v=verb: self._do(
                    f"{v}{n}", lambda: f(n)))
                box.addWidget(b)
        self._refresh_world_log()

    def _refresh_world_log(self):
        if not self.game or not hasattr(self, "world_log_text"):
            return
        events = self.game.state.events
        if events:
            lines = [f"第{ws.int_to_zh(e['step'])}步{e['text']}"
                     for e in events]
            text = "\n".join(lines)
        else:
            text = "世界刚开始，还没发生什么事。走走看看，世界就记住了。"
        self.world_log_text.setPlainText(text)
        self.world_log_text.verticalScrollBar().setValue(
            self.world_log_text.verticalScrollBar().maximum())

    # ---- 卡册 / 对战 / 分享 ----
    def _refresh_album(self):
        g = self.game.gacha if self.game else None
        owned = g.cards if g is not None else {}
        for kind in ("人物", "法宝", "地点"):
            cards = [c for c in gz.CARDS if c["kind"] == kind]
            got = sum(1 for c in cards if c["name"] in owned)
            self.album_headers[kind].setText(f"{kind} · 已遇见 {got} 张")
            for c in cards:
                lab = self.album_chips[c["name"]]
                if c["name"] in owned:
                    col = RARITY_COLOR[c["rarity"]]
                    lab.setText(f"【{c['rarity']}】{c['name']}")
                    lab.setStyleSheet(f"color: {col}; background: {CARD};"
                                      f"border: 1px solid {col}; padding: 2px;")
                else:
                    lab.setText("？？？")
                    lab.setStyleSheet(f"color: {DIM}; background: {PAPER_PANEL};"
                                      f"border: 1px solid {BORDER}; padding: 2px;")
        if g is not None:
            self.album_count_label.setText(
                f"卡册 · 已遇见 {g.owned_count()} 张 · 尘 {g.dust}")
            self.pack_btn.setText(f"开包（{g.packs} 包）")
            self.pack_btn.setEnabled(g.packs > 0)

    def _refresh_battle(self):
        g = self.game.gacha if self.game else None
        if g is None:
            return
        boss = gz.daily_boss_team()
        self.boss_label.setText(
            f"Boss：{boss[0]['name']}队（战力 {gz.team_power(boss)}）"
            f"——{'、'.join(c['name'] for c in boss)}")
        team = gz.strongest_team(g)
        if len(team) < 5:
            self.team_label.setText(
                f"你的战队：已有 {len(team)}/5 张，有 5 张才能出战")
            self.boss_btn.setEnabled(False)
            self.rival_btn.setEnabled(False)
            self.battle_label.setText("有 5 张卡才能出战。")
        else:
            self.team_label.setText(
                f"你的战队：{'、'.join(c['name'] for c in team)}"
                f"（战力 {gz.team_power(team)}）")
            self.boss_btn.setEnabled(True)
            self.rival_btn.setEnabled(True)
            self.battle_label.setText("Boss 在那儿，想打就打。")
        self.record_label.setText(
            f"战绩：胜 {g.battles_won} 负 {g.battles_lost}"
            f" · Boss 胜场 {g.boss_wins}")
        self.share_btn.setEnabled(bool(g.cards))

    def _challenge_boss(self):
        if not self.game or self.busy:
            return
        g = self.game.gacha
        res = g.challenge_boss()
        if res is None:
            self._set_status("有 5 张卡才能出战，先去开包。")
            return
        line = (f"Boss {res['boss_name']}队：战力 {res['team_power']} 对 "
                f"{res['rival_power']}，{'胜' if res['win'] else '负'}。")
        if res["win"]:
            self._log(f"打赢 Boss！{line}得 {res['granted']} 包。")
            self.battle_label.setText(f"打赢 Boss！{line}")
        else:
            self._log(f"Boss 太强，{line}想再打就再打。")
            self.battle_label.setText(f"Boss 太强，{line}")
        self._refresh_world()

    def _practice_battle(self):
        if not self.game or self.busy:
            return
        g = self.game.gacha
        res = g.practice_battle(random.Random())
        if res is None:
            self._set_status("有 5 张卡才能出战，先去开包。")
            return
        self._log(f"切磋：战力 {res['team_power']} 对 {res['rival_power']}，"
                  f"{'赢了' if res['win'] else '输了'}"
                  f"（对手：{'、'.join(res['rival'])}）。")
        self._refresh_world()

    def _share_card(self):
        if not self.game or self.busy:
            return
        g = self.game.gacha
        text = g.share_card()
        if text is None:
            self._set_status("还没抽到卡，先去开一包。")
            return
        got = g.earn_for_share()
        self._log("分享：\n" + text)
        if got:
            self._set_status(f"分享成功，得 {got} 包卡包。")
        else:
            self._set_status("今天分享过了，明天再来得包。")
        self._refresh_world()

    def _open_pack(self):
        if not self.game or self.busy:
            return
        g = self.game.gacha
        if g.packs <= 0:
            self._set_status("没有卡包了：走路、到新地点、取经完成都有包，下次打开来玩也有。")
            return
        res = g.open_one(random.Random())
        if res is None:
            return
        parts = []
        for c in res["drawn"]:
            if c["name"] in res["new"]:
                parts.append(f"【{c['rarity']}】{c['name']}（新）")
            else:
                parts.append(f"【{c['rarity']}】{c['name']}（重复，尘+10）")
        pity = "（保底）" if res["pity"] else ""
        self._log(f"开包{pity}：{'、'.join(parts)}")
        self._refresh_world()
        self._set_status(f"开包完成：新卡 {len(res['new'])} 张，"
                         f"卡册已遇见 {g.owned_count()} 张，余 {g.packs} 包。")

    # ---- 交互主干 ----
    def _do(self, label, fn):
        if not self.game or self.busy:
            return
        self.busy = True
        self._set_status(f"{label}…（模型在想）")
        QApplication.processEvents()
        try:
            reply, err, note = fn()
        except Exception as e:
            reply, err, note = f"出错了：{e}", 1.0, ""
        self.game.record(label, reply, err, note)
        mark = "✓ 答对" if err == 0.0 else "✗ 答错"
        self._log(f"你：{label}")
        self._log(f"欧米伽：{reply}  [{mark}]" + (f"（{note}）" if note else ""))
        self._set_status("就绪。")
        self._refresh_world()
        self.busy = False

    def _ask_free(self):
        text = self.free_edit.text().strip()
        if not text or not self.game:
            return
        self.free_edit.setText("")
        self._do(f"问：{text}", lambda: self.game.ask_free(text))

    # ---- 终端着色 ----
    def _fmt(self, color, bold=False):
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        if bold:
            fmt.setFontWeight(QFont.Bold)
        return fmt

    def _log(self, text):
        cur = self.log.textCursor()
        cur.movePosition(QTextCursor.End)
        for line in str(text).split("\n"):
            if line.startswith("你："):
                cur.insertText("你：", self._fmt(INDIGO, bold=True))
                self._insert_verdict(cur, line[2:])
            elif line.startswith("欧米伽："):
                cur.insertText("欧米伽：", self._fmt(VERMILION, bold=True))
                self._insert_verdict(cur, line[4:])
            elif line:
                self._insert_verdict(cur, line)
            cur.insertText("\n")
        self.log.setTextCursor(cur)
        self.log.ensureCursorVisible()

    def _insert_verdict(self, cur, text):
        import re
        for part in re.split(r"(\[✓ 答对\]|\[✗ 答错\])", text):
            if part == "[✓ 答对]":
                cur.insertText(part, self._fmt(PINE, bold=True))
            elif part == "[✗ 答错]":
                cur.insertText(part, self._fmt(VERMILION, bold=True))
            elif part.startswith("（") and part.endswith("）"):
                cur.insertText(part, self._fmt(INK_SOFT))
            elif part:
                cur.insertText(part, self._fmt(INK))

    # ---- 视频 ----
    def _refresh_video(self):
        if not hasattr(self, "video_list"):
            return
        try:
            vids = vm.list_videos()
        except Exception:
            vids = []
        cur = self.video_list.currentItem()
        cur_name = cur.text() if cur is not None else None
        self.video_list.clear()
        for p in vids:
            self.video_list.addItem(p.name)
        if cur_name is not None:
            for i in range(self.video_list.count()):
                if self.video_list.item(i).text() == cur_name:
                    self.video_list.setCurrentRow(i)
                    break

    def _video_generate(self):
        if not self.game:
            self.video_status_label.setText("还没加载模型，等一下再点。")
            return
        if self.video_busy:
            return
        prompt = self.video_edit.text().strip()
        if not prompt:
            self.video_status_label.setText("先输入一句提示词，比如“孙悟空在花果山练功”。")
            return
        info = vm.parse_prompt(prompt)
        self.video_busy = True
        self._video_result = None
        self._video_progress = None
        self.video_btn.setEnabled(False)
        self.video_status_label.setText(f"正在生成视频…（{info['note']}）")
        self._log(f"你想看“{prompt}”的视频：正在生成…")

        def _run():
            try:
                path, info2 = vm.render_video(
                    prompt,
                    progress=lambda i, n: setattr(
                        self, "_video_progress", (i, n)))
                self._video_result = ("ok", (path, info2))
            except Exception as e:
                self._video_result = ("err", str(e))
        self._video_thread = threading.Thread(target=_run, daemon=True)
        self._video_thread.start()
        QTimer.singleShot(200, self._video_poll)

    def _video_poll(self):
        if self._video_thread is not None and self._video_thread.is_alive():
            if self._video_progress is not None:
                i, n = self._video_progress
                self.video_status_label.setText(f"正在生成视频…（{i}/{n} 帧）")
            QTimer.singleShot(200, self._video_poll)
            return
        self.video_busy = False
        self.video_btn.setEnabled(True)
        kind, val = self._video_result or ("err", "生成中断了。")
        if kind == "ok":
            path, info = val
            self._refresh_video()
            self.video_status_label.setText(f"视频已生成：{info['note']}")
            self._log(f"{path.name} 已生成（{info['note']}），"
                      f"视频页签里点“打开播放”就能看。")
        else:
            self.video_status_label.setText(val)
            self._log(f"视频没生成：{val}")

    def _video_open(self):
        item = self.video_list.currentItem()
        if item is None:
            self.video_status_label.setText("先在列表里选一个视频。")
            return
        try:
            vm.open_video(vm.video_dir() / item.text())
        except Exception as e:
            self.video_status_label.setText(str(e))

    # ---- 课程 ----
    @staticmethod
    def _find_lessons_dir():
        cands = []
        if getattr(sys, "frozen", False):
            cands.append(Path(sys.executable).resolve().parent
                         / "learning-track")
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                cands.append(Path(meipass) / "learning-track")
        cands.append(HERE / "learning-track")
        if len(HERE.parents) > 2:
            cands.append(HERE.parents[2] / "learning-track")
        for d in cands:
            if (d / "lessons.json").is_file():
                return d
        return None

    def _refresh_lessons(self):
        if self.lesson_tv is None:
            return
        lb = getattr(self, "lesson_list", None)
        if lb is None:
            return
        lb.clear()
        done = 0
        for l in self.lessons:
            st = self.lesson_progress["lessons"][l["id"]]
            mark = "✓" if st["done"] else "○"
            done += bool(st["done"])
            lb.addItem(f"{mark} 第 {l['id']} 课 {l['title']}（{l['level']}）")
        self.lesson_status_label.setText(f"已完成 {done}/{len(self.lessons)}")
        lb.setCurrentRow(self.lesson_current)

    def _select_lesson(self, index=None):
        if self.lesson_tv is None:
            return
        if index is None or index < 0:
            index = self.lesson_list.currentRow()
            if index < 0:
                return
        self.lesson_current = index
        lesson = self.lessons[index]
        path = self.lesson_dir / lesson["file"]
        try:
            body = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            body = f"课文件找不到了：{path}"
        self.lesson_text.setPlainText(body)
        note = self.lesson_progress["lessons"][lesson["id"]].get("note", "")
        self.lesson_note_edit.setText(note)

    def _lesson_mark_done(self):
        if self.lesson_tv is None:
            return
        lesson = self.lessons[self.lesson_current]
        self.lesson_tv.mark_done(self.lesson_progress, lesson["id"],
                                 self.lesson_note_edit.text())
        self.lesson_tv.save_progress(self.lesson_progress_path,
                                     self.lesson_progress)
        self._refresh_lessons()
        self._select_lesson(self.lesson_current)

    def _lesson_unmark(self):
        if self.lesson_tv is None:
            return
        lesson = self.lessons[self.lesson_current]
        self.lesson_tv.unmark(self.lesson_progress, lesson["id"])
        self.lesson_tv.save_progress(self.lesson_progress_path,
                                     self.lesson_progress)
        self._refresh_lessons()
        self._select_lesson(self.lesson_current)

    # ---- 内核自动玩 ----
    def _auto_start(self, steps=AUTO_STEPS):
        """内核自动玩：每一步由桥接器里的内核按接地分选动作。

        没有桥接器就明说、不启动——固定轮换已经拿掉，不会悄悄轮换。
        手动查看、移动、拾取和对话不受影响。"""
        if not self.game or self.auto_running:
            return
        bridge = ka.find_bridge()
        if bridge is None:
            QMessageBox.information(
                self, "内核自动玩",
                "界面旁没有找到桥接器（omega-world-bridge），这一步没法"
                "由内核选，所以自动玩没有启动。\n\n手动查看、移动、拾取"
                "和对话不受影响。")
            self._set_status("自动玩未启动：没有找到桥接器。")
            return
        self.driver = ka.KernelDriver(HERE / "run_kernel", steps=steps,
                                      bridge=bridge)
        try:
            self.driver.start()
        except Exception as e:
            QMessageBox.critical(self, "内核自动玩", f"桥接器启动失败：\n{e}")
            return
        self.auto_running = True
        self.auto_left = steps
        self._k_step = 1
        self._k_deadline = time.time() + ka.ACTION_TIMEOUT_SECS
        self.auto_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.auto_label.setText(f"内核自动玩：剩 {self.auto_left} 步")
        self.game.last_reply = ""
        self.game.last_err = 0.0
        self.driver.write_observation(self.game.observation(0))
        self._log("内核自动玩开始：每一步由内核按接地分选。")
        self._kernel_tick()

    def _kernel_tick(self):
        """一轮内核自动玩的心跳（QTimer 驱动，不卡界面）：
        等内核给动作 -> 执行 -> 把新状态和接地分交回桥接器 -> 下一步。"""
        if not self.auto_running:
            return
        if self.auto_left <= 0:
            self._kernel_finish()
            return
        if not self.driver.alive():
            self._log("桥接器已退出，自动玩停止。")
            self._kernel_finish()
            return
        step = self._k_step
        action = self.driver.read_action(step)
        if action is None:
            if time.time() > self._k_deadline:
                self._log(f"第 {step} 步：等不到内核的动作，自动玩停止。")
                self._kernel_finish()
                return
            QTimer.singleShot(200, self._kernel_tick)
            return
        if self.busy:
            QTimer.singleShot(300, self._kernel_tick)
            return
        raw = self.driver.last_raw_action
        label, reply, err, note = self.game.run_kernel_action(action)
        self.game.last_reply = reply
        self.game.last_err = err
        # 先写新状态的观察，再写本步的结果：桥接器下一步读到的永远是新状态。
        self.driver.write_observation(self.game.observation(step))
        self.driver.write_outcome(step, action, reply, err, note)
        self.driver.record_step(step, action, err, reply)
        self.game.record(f"[内核]{label}", reply, err, note)
        mark = "✓ 答对" if err == 0.0 else "✗ 答错"
        extra = f"（内核给了白名单外的动作 {raw}，按 noop 处理）" if raw != action else ""
        self._log(f"内核选了 {action}：{label}{extra}")
        self._log(f"欧米伽：{reply}  [{mark}]" + (f"（{note}）" if note else ""))
        self.auto_left -= 1
        self._k_step += 1
        self._k_deadline = time.time() + ka.ACTION_TIMEOUT_SECS
        self.auto_label.setText(f"内核自动玩：剩 {self.auto_left} 步")
        self._refresh_world()
        QTimer.singleShot(1200, self._kernel_tick)

    def _kernel_finish(self):
        self.auto_running = False
        if getattr(self, "driver", None) is not None:
            self.driver.stop()
            self.driver = None
        self.auto_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.auto_label.setText("")
        self._set_status("就绪。")
        self._log(f"内核自动玩结束：答对 {self.game.correct} / {self.game.total}。")

    def _auto_stop(self):
        self._kernel_finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--auto", type=int, default=0,
                    help="启动后自动玩 N 步（测试用）")
    ap.add_argument("--quit-after-auto", action="store_true")
    args = ap.parse_args()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(INK_QSS)
    win = MainWindow(ckpt=args.ckpt)
    win.show()
    if args.auto:
        def _kick():
            if win.game is not None:
                win._auto_start(steps=args.auto)
            else:
                QTimer.singleShot(500, _kick)
        QTimer.singleShot(500, _kick)
        if args.quit_after_auto:
            def _watch():
                if not win.auto_running and win.game is not None:
                    QTimer.singleShot(500, app.quit)
                else:
                    QTimer.singleShot(500, _watch)
            QTimer.singleShot(1000, _watch)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Omega 小世界 GUI — PySide6 外壳（水墨风）。

和旧 tkinter 外壳（omega_world_gui.py）同一套逻辑层（game_core.Game），
只重写表现层。表现层是三页流程（QStackedWidget，不再用页签）：
第一页选模型、第二页游戏种类、第三页玩法；内核自动跑 12 步、存档读写，
功能和旧七页签一一对上。存档格式（world_save.json、player_progress.json、
gacha_progress.json、dialog_log.jsonl）原样保留，老存档照常读；上次选
的模型另记一个小文件 last_model.json（和 player_progress.json 同目录）。

v32 第7关「风起石落」推理对话进GUI:先集线索再选推理链才能作答。
v30 第一幕关1-6进GUI+问一问「为啥」推理追问+窗口自适应防截断。
v27 炼丹炉进第 3 关：选料/选火候/后台炼丹/loss 曲线/收丹导出
（liandanlu.py 同文件可单独复制出去跑）。
v25 视觉锚点第一步：B 暗夜星图进开屏与主线页（紫薇垣环星/北斗连线，
紫薇星亮度随已通关数变亮；画面是状态的镜子，叙事第一视觉第二）。
v24 主线按设计稿重做：三纪青阳补地/红阳补人/白阳补天、
书/律双进度、81关节点含地点剧情、玩家自起名封号紫薇、纪末补字；
水墨环境乐三纪变调（music.py），中英互换覆盖 v24 全部文案。
v18 一页经：主屏一页纸（竖排主线/三纪元印章/81关西行路点线图/三门竖排大字），关内状态题跋，经页冬至行金字。
水墨主题：宣纸米白底、墨色字、朱砂点缀、留白；等宽字体只留在终端输出区；
顶栏压成一行；封面（omega_v010/packaging/omega_cover_600x800.png，
没有时用 gui/assets/cover_ink_600x800.png）做顶栏配图和窗口图标。
LGPL 的 PySide6，不是 PyQt6。

启动：python omega_qt_gui.py [--ckpt 模型.npz]（给了且存在就预选，
仍先显示选模型页；不给就自动发现 exe 目录 / _internal / 当前目录
下的 *.npz，找不到才要手动浏览）。
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from PySide6.QtCore import Qt, QTimer, QRectF, QPointF
from PySide6.QtGui import (QAction, QBrush, QColor, QFont, QIcon,
                           QLinearGradient, QPainter, QPen, QPixmap,
                           QRadialGradient, QTextCharFormat, QTextCursor)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox,
                               QFileDialog, QFrame, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QScrollArea, QSizePolicy,
                               QStackedWidget, QStatusBar, QVBoxLayout,
                               QWidget)

import agent_runtime as ar
import world_state as ws  # 先于 world_anchor/world_loop 导入（见 game_core.py
# 的注释）：那两个模块导入时会把旧镜像插到 sys.path 最前面。
import kernel_autoplay as ka
import mainline as ml
import world_anchor as wa
import world_loop as wl
import world_persist as wp
import world_self_probe as wsp
from game_core import Game, LOCATIONS
from player_progress import PlayerProgress
import gacha as gz  # 抽卡：60 张卡池 + 开包经济（v0.1.4，见 gacha.py）
import video_maker as vm  # 视频：输入提示词生成 MP4（v0.1.6，见 video_maker.py）
import ollama_provider as op  # 本地服务提供方：Ollama（只用标准库 urllib）
import openai_compat_provider as ocp  # 云端模型提供方：OpenAI 兼容接口
import benchmark as bm  # 模型成绩单：自动跑完记一条（benchmark_results.json）
import auto_trace as at  # 12 步逐歩偏离判定（确定性规则）
import resident_arena as ra  # 常驻游戏场：三节奏计分、迟到单列
import exam as ex  # 考场：同一张卷子，人机都考（paper-v1-24 / paper-v2）
import kernel_exam_guard as keg  # Omega Cognitive Kernel v3.2+ 考场闭环护栏
import v22 as v22mod  # v22 整改：双语/人话错误/3-9关/尘经济/分享卡
import music as musicmod  # 水墨环境乐：三纪变调循环，静音持久化
import liandanlu as ldl  # 炼丹炉（第3关）：一键训练小模型，纯 numpy
import act1 as act1mod  # 第一幕「醒·我是谁」关1-6（v30 进 GUI）
import reasoning_level as rlmod  # 第7关「风起石落」推理对话（v32 进 GUI）
import level8 as l8mod  # 第8关「山下有人」推理对话（v33 进 GUI）
import cosmos_video as cvmod  # Cosmos3-Nano 云端 text2video（v34 进 GUI）

PERSONAS = ["omega", "紫薇", "悟空", "一一", "Dayan"]
AUTO_STEPS = 12
VERSION = "v34"  # Ubuntu 包版本号，每版递增，玩家一眼知道玩的哪版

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
QPushButton#bigCard {{ background: {CARD}; color: {INK};
    border: 1px solid {BORDER}; border-radius: 4px; padding: 18px 10px;
    font-size: 14pt; font-weight: bold; text-align: center; }}
QPushButton#bigCard:hover {{ border-color: {VERMILION};
    background: #f3e9d6; }}
QPushButton#smallEntry {{ background: {PAPER}; color: {INK_SOFT};
    border: 1px solid {BORDER}; border-radius: 3px; padding: 6px 14px; }}
QPushButton#smallEntry:hover {{ color: {VERMILION};
    border-color: {VERMILION}; }}
QPushButton#modelCard {{ background: {CARD}; color: {INK};
    border: 1px solid {BORDER}; border-radius: 4px; padding: 10px 14px;
    font-size: 11pt; text-align: left; }}
QPushButton#modelCard:hover {{ border-color: {VERMILION}; }}
QPushButton#backBtn {{ background: {PAPER}; color: {INK_SOFT};
    border: 1px solid {BORDER}; border-radius: 3px; padding: 5px 12px; }}
QPushButton#backBtn:hover {{ color: {VERMILION};
    border-color: {VERMILION}; }}
QPlainTextEdit, QListWidget, QProgressBar {{ background: {PAPER_PANEL}; color: {INK};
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


# ---- 选模型：自动发现 + 记住上次 ----
def model_roots():
    """找模型文件的三个目录：exe 所在目录、exe 目录下的 _internal、
    当前工作目录。开发时（没打包）exe 目录就是本脚本所在目录。"""
    if getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent
    else:
        root = HERE
    return [root, root / "_internal", Path.cwd()]


def model_step(name):
    """从文件名解析步数：generalist2_s5100.npz -> 5100；解析不出返回 None。"""
    m = re.search(r"[sS](\d+)\.npz$", name)
    return int(m.group(1)) if m else None


def discover_models(roots=None):
    """三个目录里找 *.npz，按路径去重，按步数从大到小排。
    返回 [{path, name, step, size_mb}]；只列文件，不加载、不读内容。"""
    found = {}
    for d in (roots if roots is not None else model_roots()):
        try:
            if not Path(d).is_dir():
                continue
            for p in sorted(Path(d).glob("*.npz")):
                found[p.resolve()] = p
        except Exception:
            continue
    out = []
    for p in found.values():
        try:
            size_mb = p.stat().st_size / (1024 * 1024)
        except Exception:
            size_mb = 0.0
        out.append({"path": str(p), "name": p.name,
                    "step": model_step(p.name), "size_mb": size_mb})
    out.sort(key=lambda e: (e["step"] is None, -(e["step"] or 0), e["name"]))
    return out


def last_selection(data_dir=None):
    """上次选的提供方+模型（last_model.json，和 player_progress.json
    同目录）：("npz", 路径) 或 ("ollama", 模型名) 或 ("openai", 模型名)。
    文件丢了、坏了、指的模型不在了，都当没有。旧格式 {"last_ckpt": 路径}
    当 ("npz", 路径) 读。只记提供方 + 模型名，Key 从来不进这个文件。"""
    base = Path(data_dir) if data_dir is not None else HERE
    try:
        data = json.loads((base / "last_model.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if "last_ckpt" in data:
        p = data.get("last_ckpt")
        if p and Path(p).is_file():
            return ("npz", str(Path(p)))
        return None
    kind, val = data.get("provider"), data.get("model")
    if kind == "npz" and val and Path(val).is_file():
        return ("npz", str(Path(val)))
    if kind == "ollama" and val:
        return ("ollama", val)
    if kind == "openai" and val:
        return ("openai", val)
    return None


def remember_selection(sel, data_dir=None):
    """记住这次选的提供方+模型；写盘失败不崩界面（只读目录等情况）。"""
    base = Path(data_dir) if data_dir is not None else HERE
    try:
        (base / "last_model.json").write_text(
            json.dumps({"provider": sel[0], "model": sel[1]},
                       ensure_ascii=False),
            encoding="utf-8")
    except Exception:
        pass


# ---- 云端模型（OpenAI 兼容）的本地文件：配置和 Key 分两个文件放 ----
# 分工说死：openai_config.json 只放地址 + 模型名（不敏感，丢了能重填）；
# openai_key.txt 只放 Key 一个值（敏感）。Key 绝不进仓库（见 .gitignore）、
# 不进 last_model.json、不进 benchmark_results.json、不进日志、不进测试
# （测试只用 "test-key" 这种假值）。两个文件都放在存档目录
# （和 last_model.json、player_progress.json 同目录）。
OPENAI_KEY_FILE = "openai_key.txt"
OPENAI_CONFIG_FILE = "openai_config.json"


def load_openai_config(data_dir=None):
    """读云端模型的非敏感配置：{"base_url", "model"}。
    读不到、坏了就返回 {}，界面留空，不崩。"""
    base = Path(data_dir) if data_dir is not None else HERE
    try:
        data = json.loads((base / OPENAI_CONFIG_FILE).read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return {"base_url": str(data.get("base_url") or "").strip(),
            "model": str(data.get("model") or "").strip()}


def save_openai_config(base_url, model, data_dir=None):
    """只存地址 + 模型名。Key 绝不进这个文件（见 save_openai_key）。"""
    base = Path(data_dir) if data_dir is not None else HERE
    try:
        (base / OPENAI_CONFIG_FILE).write_text(
            json.dumps({"base_url": base_url, "model": model},
                       ensure_ascii=False),
            encoding="utf-8")
    except Exception:
        pass


def load_openai_key(data_dir=None):
    """读本机 Key：openai_key.txt。没有、读不出就返回 ""。"""
    base = Path(data_dir) if data_dir is not None else HERE
    try:
        return (base / OPENAI_KEY_FILE).read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def save_openai_key(api_key, data_dir=None):
    """只存 Key 这一个值。写盘失败不崩界面；尽力把权限收到仅自己可读。"""
    base = Path(data_dir) if data_dir is not None else HERE
    try:
        p = base / OPENAI_KEY_FILE
        p.write_text(api_key.strip() + "\n", encoding="utf-8")
        try:
            os.chmod(p, 0o600)
        except Exception:
            pass
    except Exception:
        pass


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



class LevelRoadWidget(QWidget):
    """81 关西行路点线图（v18 一页经）：蛇形点线，走过落红点，
    当前关朱砂圈，未开淡墨点。点点进关（回调 level）。只画画+点选，
    状态由 mainline 给。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._current = 1
        self.on_level = None
        self.lang = "zh"

    def sizeHint(self):
        from PySide6.QtCore import QSize
        return QSize(360, 360)

    def set_current(self, level, cleared=()):
        self._current = max(1, min(81, int(level)))
        self._cleared = set(cleared)
        self.update()

    def _points(self):
        w, h = self.width(), self.height()
        mx, my = 34, 30
        pts = []
        for i in range(81):
            row, col = divmod(i, 9)
            if row % 2:
                col = 8 - col
            x = mx + col * (w - 2 * mx) / 8
            y = my + row * (h - 2 * my) / 8
            pts.append((x, y))
        return pts

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(PAPER_PANEL))
        p.setPen(QPen(QColor(BORDER), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(6, 6, w - 12, h - 12)
        pts = self._points()
        # 路：淡墨线串起 81 关
        p.setPen(QPen(QColor("#b3a582"), 1))
        for a, b in zip(pts, pts[1:]):
            p.drawLine(QPointF(*a), QPointF(*b))
        # 三纪分界题字（青阳补地1-26/红阳补人27-53/白阳补天54-81）
        p.setFont(QFont(FONT_UI, 9, QFont.Bold))
        for _i, (name, _when, mend, lo, _hi, color, _boss) in enumerate(ml.ERA_INFO):
            x, y = pts[lo - 1]
            p.setPen(QPen(QColor(color if name != "白阳" else INK_SOFT)))
            _lab = (f"{ml.ERA_INFO_EN[_i][0]}" if self.lang == "en"
                    else f"{name}·{mend}")
            p.drawText(QRectF(min(max(x - 40, 8), w - 88), y - 26, 80, 14),
                       Qt.AlignCenter, _lab)
        cleared = getattr(self, "_cleared", set())
        for i, (x, y) in enumerate(pts):
            lv = i + 1
            era_color = ml.ERA_INFO[ml.era_index(lv)][5]
            if lv in cleared:
                p.setPen(QPen(QColor(era_color), 1))
                p.setBrush(QBrush(QColor(era_color)))
                p.drawEllipse(QPointF(x, y), 4.5, 4.5)
            elif lv == self._current:
                p.setPen(QPen(QColor(VERMILION), 2))
                p.setBrush(QBrush(QColor(CARD)))
                p.drawEllipse(QPointF(x, y), 9, 9)
                p.setBrush(QBrush(QColor(era_color)))
                p.drawEllipse(QPointF(x, y), 3.5, 3.5)
            else:
                p.setPen(QPen(QColor(era_color), 1))
                p.setBrush(QBrush(QColor(PAPER)))
                p.drawEllipse(QPointF(x, y), 3.5, 3.5)
            if lv in (1, 27, 54, 81) or lv == self._current:
                p.setPen(QPen(QColor(INK_SOFT)))
                p.setFont(QFont(FONT_MONO, 8))
                p.drawText(QRectF(x - 14, y + 8, 28, 12),
                           Qt.AlignCenter, str(lv))
        # 当前关题字
        cx, cy = pts[self._current - 1]
        p.setPen(QPen(QColor(VERMILION)))
        p.setFont(QFont(FONT_UI, 11, QFont.Bold))
        _info = ml.level_info(self._current, self.lang)
        title = (f"Lv {self._current} · {_info['place']} · {_info['title']}"
                 if self.lang == "en" else
                 f"第{self._current}关 · {_info['place']} · {_info['title']}")
        p.drawText(QRectF(min(max(cx - 160, 8), w - 328), max(cy - 50, 8),
                          320, 18), Qt.AlignCenter, title)

    def mousePressEvent(self, event):
        pos = event.position()
        best, best_d = None, 26.0
        for i, (x, y) in enumerate(self._points()):
            d = math.hypot(pos.x() - x, pos.y() - y)
            if d < best_d:
                best, best_d = i + 1, d
        if best and self.on_level:
            self.on_level(best)


class StarChartWidget(QWidget):
    """v25 B 暗夜星图：紫薇垣环星 + 北斗连线，紫薇星亮度随进度。

    画面是状态的镜子（叙事大纲锚点）：已通关越多，紫薇星越亮、
    光晕越大、垣墙星越显；北斗勺柄指向紫薇。纯 QPainter 程序绘制，
    无图片素材；星点位置固定种子，每次打开同一片天。
    """

    # 北斗七星（归一化坐标）：勺口在左下，勺柄向右上指紫薇
    BEIDOU = [(0.10, 0.80), (0.17, 0.70), (0.25, 0.73), (0.30, 0.63),
              (0.37, 0.59), (0.43, 0.52), (0.48, 0.46)]
    CENTER = (0.56, 0.40)  # 紫薇星

    def __init__(self, parent=None, height=170):
        super().__init__(parent)
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._cleared = 0
        self._current = 1
        self.lang = "zh"
        rng = random.Random(20261221)  # 冬至种子：同一片天
        self._bg_stars = [(rng.random(), rng.random() ** 1.4,
                           rng.choice((0.7, 0.9, 1.2, 1.6)),
                           rng.randint(50, 190)) for _ in range(170)]

    def set_progress(self, cleared_count, current_level=1, lang=None):
        self._cleared = max(0, min(81, int(cleared_count)))
        self._current = max(1, min(81, int(current_level)))
        if lang:
            self.lang = lang
        self.update()

    def _ziwei_brightness(self):
        """0..1：起步微光，随已通关数线性变亮。"""
        return 0.18 + 0.82 * (self._cleared / 81.0)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        # 夜空渐变：深蓝黑 -> 靛蓝地平
        grad = QLinearGradient(0, 0, 0, h)
        grad.setColorAt(0.0, QColor("#050914"))
        grad.setColorAt(0.65, QColor("#0b1530"))
        grad.setColorAt(1.0, QColor("#16264d"))
        p.fillRect(0, 0, w, h, QBrush(grad))
        # 银河淡带
        p.setPen(Qt.NoPen)
        for i in range(26):
            t = i / 25.0
            x, y = w * (0.08 + 0.84 * t), h * (0.88 - 0.72 * t)
            c = QColor(170, 190, 235, 4)
            p.setBrush(QBrush(c))
            p.drawEllipse(QPointF(x, y), w * 0.040, h * 0.075)
        # 背景星
        for fx, fy, r, a in self._bg_stars:
            p.setBrush(QBrush(QColor(225, 233, 255, a)))
            p.drawEllipse(QPointF(fx * w, fy * h), r, r)
        cx, cy = self.CENTER[0] * w, self.CENTER[1] * h
        bright = self._ziwei_brightness()
        # 紫薇垣：环星墙（椭圆环 12 星，连线成垣）
        ring = []
        for i in range(12):
            ang = 2 * math.pi * i / 12 + 0.26
            ring.append((cx + math.cos(ang) * w * 0.155,
                         cy + math.sin(ang) * h * 0.34))
        wall_a = int(45 + 120 * bright)
        p.setPen(QPen(QColor(150, 175, 230, wall_a), 1))
        for a, b in zip(ring, ring[1:] + ring[:1]):
            p.drawLine(QPointF(*a), QPointF(*b))
        p.setPen(Qt.NoPen)
        for x, y in ring:
            p.setBrush(QBrush(QColor(205, 220, 255, int(90 + 140 * bright))))
            p.drawEllipse(QPointF(x, y), 2.0, 2.0)
        # 北斗连线 + 星
        pts = [(fx * w, fy * h) for fx, fy in self.BEIDOU]
        p.setPen(QPen(QColor(170, 195, 245, 150), 1.2))
        for a, b in zip(pts, pts[1:]):
            p.drawLine(QPointF(*a), QPointF(*b))
        # 勺柄延长虚线指紫薇
        pen = QPen(QColor(200, 215, 255, int(60 + 110 * bright)), 1)
        pen.setStyle(Qt.DashLine)
        p.setPen(pen)
        p.drawLine(QPointF(*pts[-1]), QPointF(cx, cy))
        p.setPen(Qt.NoPen)
        for x, y in pts:
            glow = QRadialGradient(x, y, 9)
            glow.setColorAt(0.0, QColor(210, 225, 255, 110))
            glow.setColorAt(1.0, QColor(210, 225, 255, 0))
            p.setBrush(QBrush(glow))
            p.drawEllipse(QPointF(x, y), 9, 9)
            p.setBrush(QBrush(QColor("#eef3ff")))
            p.drawEllipse(QPointF(x, y), 2.4, 2.4)
        # 紫薇星：光晕随进度长大变亮 + 十字芒
        halo_r = min(w, h) * (0.16 + 0.30 * bright)
        halo = QRadialGradient(cx, cy, halo_r)
        halo.setColorAt(0.0, QColor(255, 240, 205, int(70 + 170 * bright)))
        halo.setColorAt(0.35, QColor(255, 225, 170, int(30 + 80 * bright)))
        halo.setColorAt(1.0, QColor(255, 225, 170, 0))
        p.setBrush(QBrush(halo))
        p.drawEllipse(QPointF(cx, cy), halo_r, halo_r)
        spike = halo_r * 0.85
        p.setPen(QPen(QColor(255, 244, 214, int(90 + 150 * bright)), 1.4))
        p.drawLine(QPointF(cx - spike, cy), QPointF(cx + spike, cy))
        p.drawLine(QPointF(cx, cy - spike * 0.72), QPointF(cx, cy + spike * 0.72))
        p.setPen(Qt.NoPen)
        core = 2.6 + 3.2 * bright
        p.setBrush(QBrush(QColor("#fff8e6")))
        p.drawEllipse(QPointF(cx, cy), core, core)
        # 远山剪影
        p.setBrush(QBrush(QColor(4, 8, 20, 235)))
        ridge = [(0, h), (0, h * 0.93), (w * 0.16, h * 0.86),
                 (w * 0.34, h * 0.92), (w * 0.52, h * 0.85),
                 (w * 0.70, h * 0.91), (w * 0.86, h * 0.87),
                 (w, h * 0.92), (w, h)]
        from PySide6.QtGui import QPolygonF
        p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in ridge]))
        # 题字
        en = self.lang == "en"
        p.setPen(QPen(QColor(226, 233, 252, 235)))
        p.setFont(QFont(FONT_UI, 13, QFont.Bold))
        p.drawText(QRectF(16, 10, w - 32, 24), Qt.AlignLeft,
                   "Ziwei Enclosure · Beidou" if en else "紫薇垣 · 北斗连线")
        p.setFont(QFont(FONT_UI, 10))
        p.setPen(QPen(QColor(255, 240, 205, int(140 + 110 * bright))))
        p.drawText(QRectF(cx + 12, cy - 26, 90, 18), Qt.AlignLeft,
                   "Ziwei" if en else "紫薇")
        p.setPen(QPen(QColor(190, 208, 248, 210)))
        bx, by = pts[1]
        p.drawText(QRectF(bx - 8, by + 8, 90, 18), Qt.AlignLeft,
                   "Beidou" if en else "北斗")
        p.setFont(QFont(FONT_UI, 9))
        p.setPen(QPen(QColor(170, 188, 228, 200)))
        cap = (f"Lit {self._cleared}/81 · a story, not a prophecy" if en
               else f"已亮 {self._cleared}/81 关 · 不当真，破一切幻")
        p.drawText(QRectF(16, h - 24, w - 32, 18), Qt.AlignRight, cap)



class LossCurveWidget(QWidget):
    """炼丹 loss 曲线：深蓝黑底（呼应暗夜星图），训练线朱砂、
    验证线黛青，QPainter 程序绘制，无图片素材。"""

    def __init__(self, height=170):
        super().__init__()
        self.setFixedHeight(height)
        self._pts = []          # (step, train, val)
        self._total = 0

    def reset(self, total=0):
        self._pts = []
        self._total = int(total or 0)
        self.update()

    def add_point(self, step, train, val):
        self._pts.append((int(step), float(train), float(val)))
        self.update()

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#101623"))
        pad_l, pad_r, pad_t, pad_b = 44, 14, 14, 24
        x0, x1 = pad_l, w - pad_r
        y0, y1 = pad_t, h - pad_b
        p.setPen(QPen(QColor(140, 160, 200, 90), 1))
        p.drawRect(x0, y0, x1 - x0, y1 - y0)
        p.setFont(QFont(FONT_UI, 9))
        if len(self._pts) < 2:
            p.setPen(QPen(QColor(190, 208, 248, 200)))
            p.drawText(QRectF(0, 0, w, h), Qt.AlignCenter,
                       "开炉后，这里画 loss 曲线（越低越学会）")
            p.end()
            return
        vals = [v for _s, t, v in self._pts for v in (t, v)]
        lo, hi = min(vals), max(vals)
        if hi - lo < 0.5:
            hi = lo + 0.5
        total = max(self._total, self._pts[-1][0], 1)

        def xy(step, val):
            return (x0 + (x1 - x0) * step / total,
                    y1 - (y1 - y0) * (val - lo) / (hi - lo))

        for idx, color in ((1, QColor("#e0685a")), (2, QColor("#7fb2d9"))):
            p.setPen(QPen(color, 2))
            prev = None
            for pt in self._pts:
                cur = xy(pt[0], pt[idx])
                if prev is not None:
                    p.drawLine(QPointF(*prev), QPointF(*cur))
                prev = cur
            p.setBrush(QBrush(color))
            p.drawEllipse(QPointF(*prev), 3, 3)
            p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(190, 208, 248, 210)))
        p.drawText(QRectF(4, y0 - 4, pad_l - 6, 16), Qt.AlignRight,
                   f"{hi:.1f}")
        p.drawText(QRectF(4, y1 - 12, pad_l - 6, 16), Qt.AlignRight,
                   f"{lo:.1f}")
        p.drawText(QRectF(x0, y1 + 4, 120, 16), Qt.AlignLeft, "步数 →")
        last = self._pts[-1]
        p.setPen(QPen(QColor("#e0685a")))
        p.drawText(QRectF(x1 - 230, y0 + 2, 110, 16), Qt.AlignRight,
                   f"训练 {last[1]:.3f}")
        p.setPen(QPen(QColor("#7fb2d9")))
        p.drawText(QRectF(x1 - 115, y0 + 2, 110, 16), Qt.AlignRight,
                   f"验证 {last[2]:.3f}")
        p.end()


class MainWindow(QMainWindow):
    def __init__(self, ckpt=None, data_dir=None, auto_load=False):
        super().__init__()
        self.data_dir = data_dir
        self.ckpt_arg = ckpt
        # --auto（测试/脚本用）才自动进模型：平时启动只预选、不自动加载。
        self._auto_load = bool(auto_load)
        self.setWindowTitle(f"Omega 小世界 {VERSION}")
        screen = QApplication.primaryScreen().availableGeometry()
        # v30 窗口适配：宽高都按可用屏幕收，矮屏/小屏不再右切底切
        _w = min(860, max(640, screen.width() - 40))
        _h = min(880, max(560, screen.height() - 60))
        self.resize(_w, _h)
        self.setMinimumSize(640, 560)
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
        # 三页流程的状态：当前玩法、自动玩是否已在进问一问时触发过。
        self._current_kind = None
        self._auto_started_once = False
        self._models = []          # 第一页发现的模型 [{path, name, step, size_mb}]
        self._selected_model = None  # 第一页当前高亮的模型 ("npz", path) / ("ollama", 名)
        self._current_model = None  # 已加载的 ("npz", path) / ("ollama", 名)
        self._current_model_display = "—"
        self._run_recorded = True  # 没开跑就不记分；_run_begin 置 False
        self._run_trace = []       # 本次自动跑的逐歩判定行（auto_trace）
        self._run_before = None    # 当前步的步前世界快照
        self._resident_busy = False  # 常驻游戏场三节奏测评进行中
        # 考场的状态：卷子按 paper 各读一次缓存；mode 是
        # None/"model"/"human"；_exam_current 是当前正在答的题
        # （变体时是变体记录）。默认选 paper-v1-24，旧成绩可比。
        self._exam_paper = ex.PAPER_ID
        self._exam_banks = {}
        self._exam_bank = None
        self._exam_mode = None
        self._exam_busy = False
        self._exam_idx = 0
        self._exam_current = None
        self._exam_variant = False
        self._exam_results = []
        self._exam_prog = {"done": 0, "total": 0}
        self._v22 = None
        self._last_witness = None  # (name, values) 分享卡用
        self._last_answer = None  # (label, reply) 「为啥」追问用
        self._act1 = None  # 第一幕状态（进页时懒建，共用主线存档）
        self._act1_level = 1
        self._rl = None  # 第7关推理对话状态（懒建）
        self._rl_place = "山岭"
        self._l8 = None  # 第8关推理对话状态（懒建）
        self._l8_place = "山脚"
        self._i18n = []  # (widget, key) 双语刷新
        self._build()
        self._music = musicmod.MusicPlayer(self._save_dir())
        self._refresh_music_btn()
        self.setStatusBar(QStatusBar(self))
        self.statusBar().showMessage("正在准备…")
        self._set_enabled(False)
        QTimer.singleShot(200, lambda: self._startup(ckpt))


    def closeEvent(self, event):
        try:
            self._music.stop()
        except Exception:
            pass
        super().closeEvent(event)

    def _refresh_music_btn(self):
        if hasattr(self, "music_btn"):
            key = "music_off" if self._music.muted else "music_on"
            self.music_btn.setText(self._t(key))

    def _toggle_music(self):
        self._music.set_muted(not self._music.muted)
        self._refresh_music_btn()
        self._set_status("音乐已静音。" if self._music.muted and self._lang() == "zh"
                         else "Music muted." if self._music.muted
                         else "音乐开。" if self._lang() == "zh" else "Music on.")

    # ---- v22 整改 helpers ----
    def _v22_state(self):
        if self._v22 is None:
            self._v22 = v22mod.V22State(self._save_dir())
        return self._v22

    def _lang(self):
        return self._v22_state().lang

    def _t(self, key):
        return v22mod.tr(self._lang(), key)

    def _reg_i18n(self, widget, key):
        self._i18n.append((widget, key))
        widget.setText(self._t(key))
        return widget

    def _apply_lang(self):
        for w, key in self._i18n:
            try:
                w.setText(self._t(key))
            except Exception:
                pass
        self._refresh_home()
        self._refresh_onboard()
        self._refresh_mainline_page()
        self._refresh_music_btn()
        if hasattr(self, "furnace_title"):
            self._refresh_furnace_lang()
        if hasattr(self, "lang_btn"):
            self.lang_btn.setText("EN" if self._lang() == "zh" else "中文")

    def _toggle_lang(self):
        st = self._v22_state()
        st.set_lang("en" if st.lang == "zh" else "zh")
        self._apply_lang()
        self._set_status("Language: English" if st.lang == "en" else "语言：中文")

    def _human(self, msg):
        return v22mod.humanize_error(msg, self._lang())

    def _stats(self):
        """3-9关计数：复用现有系统存档，规则代码定。"""
        runs = []
        try:
            runs = bm.load_results(self._save_dir() / bm.RESULTS_FILE)["runs"]
        except Exception:
            pass
        resident_done = 0
        for r in runs:
            if r.get("kind") == "resident":
                resident_done += sum(
                    1 for v in (r.get("results") or {}).values()
                    if v.get("completed"))
        g = self.game.gacha if self.game else None
        prog = self.game.progress if self.game else None
        return {
            "visited": (len(prog.visited) + 7 * prog.pilgrimages) if prog else 0,
            "collected": len(prog.collected) if prog else 0,
            "exam_runs": len([r for r in runs if r.get("kind") == "exam"]),
            "resident_done": resident_done,
            "owned": g.owned_count() if g else 0,
            "boss_wins": g.boss_wins if g else 0,
            "scripture": len(ex.load_scripture(self._save_dir())),
        }

    def _award(self, award_id, dust=0, keys=0, note=""):
        g = self.game.gacha if self.game else None
        got = self._v22_state().award(award_id, g, dust=dust, keys=keys)
        if got or keys:
            self._log(f"得尘 +{got}" + (f"，钥匙 +{keys}" if keys else "")
                      + (f"（{note}）" if note else "")
                      + "。尘可在卡册换包。")
            self._refresh_world()
        return got

    # ---- 界面搭建：三页流程（选模型 -> 游戏种类 -> 玩法）----
    def _build(self):
        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.page_home = self._build_home_page()
        self.page_model = self._build_model_page()
        self.page_kinds = self._build_kinds_page()
        self.page_play = self._build_play_page()
        # v30 防截断：首页/选模型/种类页也进滚动区，小窗不切边
        for _pg in (self.page_home, self.page_model, self.page_kinds):
            _sc = QScrollArea(); _sc.setWidgetResizable(True)
            _sc.setFrameShape(QFrame.NoFrame); _sc.setWidget(_pg)
            self.stack.addWidget(_sc)
        self.stack.addWidget(self.page_play)
        self.stack.setCurrentIndex(0)

    # ---- 首页：一页经（v18）。主屏一页纸：竖排主线、三纪元印章、
    # 81关西行路、三门竖排大字；选同行者退到页脚小字。----
    def _build_home_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 12, 18, 10)
        layout.setSpacing(8)
        self._mainline = None
        # v25 开屏暗夜星图（紫薇亮度随进度）
        self.home_starchart = StarChartWidget(height=158)
        layout.addWidget(self.home_starchart)
        # 页眉：三纪元印章（走到哪亮哪）+ 角色
        head = QHBoxLayout()
        head.setSpacing(8)
        self.era_seals = {}
        for era in ml.ERAS:
            seal = QLabel(era)
            seal.setAlignment(Qt.AlignCenter)
            seal.setFixedSize(52, 52)
            self.era_seals[era] = seal
            head.addWidget(seal)
        head.addStretch(1)
        self.char_label = QLabel("还没起名 · 封号紫薇")
        self.char_label.setStyleSheet(f"color: {INK_SOFT}; font-size: 12pt;")
        head.addWidget(self.char_label)
        layout.addLayout(head)
        # v22 P0 新手引导三步 + P3 语言切换（一页一主行动：当前步高亮）
        onboard = QHBoxLayout()
        self.onboard_label = QLabel("")
        self.onboard_label.setStyleSheet(f"color: {INK_SOFT}; font-weight: bold;")
        self.onboard_label.setMinimumWidth(90)
        onboard.addWidget(self.onboard_label)
        self.onboard_btns = []
        for _i, _key in enumerate(("onboard1", "onboard2", "onboard3")):
            _b = QPushButton()
            _b.clicked.connect(lambda _c=False, i=_i: self._onboard_go(i))
            self._reg_i18n(_b, _key)
            onboard.addWidget(_b)
            self.onboard_btns.append(_b)
        onboard.addStretch(1)
        self.music_btn = QPushButton("♪ 音乐")
        self.music_btn.clicked.connect(self._toggle_music)
        onboard.addWidget(self.music_btn)
        self.lang_btn = QPushButton("EN")
        self.lang_btn.clicked.connect(self._toggle_lang)
        onboard.addWidget(self.lang_btn)
        layout.addLayout(onboard)
        # 页身：左竖排主线 | 中三门竖排大字 | 右81关西行路
        body = QHBoxLayout()
        body.setSpacing(14)
        spine = QLabel("\n".join("书成紫薇动律定凤凰训"))
        self.spine_label = spine
        spine.setAlignment(Qt.AlignCenter)
        spine.setStyleSheet(
            f"color: {INK}; font-size: 20pt; font-weight: bold;"
            f" border-right: 1px solid {BORDER}; padding-right: 10px;")
        body.addWidget(spine)
        doors = QVBoxLayout()
        doors.setSpacing(10)
        self.door_btns = []
        for title, sub, fn in (
                ("walk", "walk_sub", self._door_walk),
                ("witness", "witness_sub", self._door_witness),
                ("scripture", "scripture_sub", self._door_scripture)):
            b = QPushButton()
            self.door_btns.append((b, title, sub))
            b.setObjectName("bigCard")
            b.setMinimumWidth(110)
            b.clicked.connect(fn)
            doors.addWidget(b, 1)
        self._refresh_doors()
        body.addLayout(doors)
        road_box = QVBoxLayout()
        road_box.setSpacing(2)
        road_title = self._reg_i18n(QLabel(), "road")
        road_title.setAlignment(Qt.AlignCenter)
        road_title.setStyleSheet(f"color: {INK_SOFT};")
        road_box.addWidget(road_title)
        self.level_road = LevelRoadWidget()
        self.level_road.on_level = self._level_clicked
        road_box.addWidget(self.level_road, 1)
        body.addLayout(road_box, 1)
        layout.addLayout(body, 1)
        tag = self._reg_i18n(QLabel(), "tagline")
        tag.setAlignment(Qt.AlignCenter)
        tag.setWordWrap(True)
        tag.setStyleSheet(f"color: {INK_SOFT};")
        layout.addWidget(tag)
        # 页脚小字：选角色 / 选同行者 / 版本
        foot = QHBoxLayout()
        foot.setSpacing(6)
        foot.addWidget(self._reg_i18n(QLabel(), "choose_char"))
        self.home_name_edit = QLineEdit()
        self.home_name_edit.setPlaceholderText(self._t("name_placeholder"))
        self.home_name_edit.setMaximumWidth(150)
        self.home_name_edit.returnPressed.connect(
            lambda: self._set_player_name(self.home_name_edit))
        foot.addWidget(self.home_name_edit)
        _name_btn = self._reg_i18n(QPushButton(), "set_name")
        _name_btn.clicked.connect(
            lambda: self._set_player_name(self.home_name_edit))
        foot.addWidget(_name_btn)
        _map_btn = self._reg_i18n(QPushButton(), "level1")
        _map_btn.clicked.connect(lambda: self._show_play("mainline"))
        foot.addWidget(_map_btn)
        foot.addStretch(1)
        self.home_model_btn = self._reg_i18n(QPushButton(), "choose_companion")
        self.home_model_btn.clicked.connect(
            lambda: self.stack.setCurrentIndex(1))
        foot.addWidget(self.home_model_btn)
        ver = QLabel(f"小世界 {VERSION} · 星对石")
        self.ver_label = ver
        ver.setStyleSheet(f"color: {INK_SOFT};")
        foot.addWidget(ver)
        layout.addLayout(foot)
        QTimer.singleShot(0, self._refresh_home)
        return page

    def _refresh_doors(self):
        for b, title, sub in getattr(self, "door_btns", []):
            t = self._t(title)
            b.setText("\n".join(t) + f"\n{self._t(sub)}"
                      if self._lang() == "zh" else f"{t}\n{self._t(sub)}")

    def _refresh_onboard(self):
        if not hasattr(self, "onboard_btns"):
            return
        st = self._mainline_state()
        v = self._v22_state()
        if st.player_name:
            v.advance_onboard(1)
        if self.game is not None:
            v.advance_onboard(2)
        self.onboard_label.setText(self._t("onboard_title"))
        for i, b in enumerate(self.onboard_btns):
            b.setProperty("current", i == v.onboard_step)
            b.setEnabled(v.onboard_step < 3)
            b.style().unpolish(b); b.style().polish(b)
        if v.onboard_step >= 3:
            self.onboard_label.setText(self._t("onboard_done"))

    def _onboard_go(self, step):
        if step == 0:
            self._set_status("在页脚给自己起个名字，封号紫薇。"
                             if self._lang() == "zh"
                             else "Name yourself in the footer; your title is Ziwei.")
            if hasattr(self, "home_name_edit"):
                self.home_name_edit.setFocus()
        elif step == 1:
            self.stack.setCurrentIndex(1)
        else:
            self._door_walk()

    def _refresh_home(self):
        """一页经主屏刷新：纪元印章亮当前纪元、路点亮当前关、角色名。"""
        if not hasattr(self, "level_road"):
            return
        st = self._mainline_state()
        cur_era = ml.era_of(st.current_level())
        if getattr(self, "_music", None) is not None:
            self._music.play_era(cur_era)
        self.level_road.lang = self._lang()
        self.level_road.update()
        for _i, era in enumerate(ml.ERAS):
            self.era_seals[era].setText(
                ml.ERA_INFO_EN[_i][0][:4] + "\n" + ml.ERA_INFO_EN[_i][0][4:] if self._lang() == "en" else era)
        if hasattr(self, "spine_label"):
            self.spine_label.setText(
                "\n".join(self._t("spine")) if self._lang() == "zh"
                else "Book\nMoves\nZiwei\n·\nLaw\nTrains\nPhoenix")
        if hasattr(self, "home_name_edit"):
            self.home_name_edit.setPlaceholderText(
                self._t("name_placeholder"))
        if hasattr(self, "ver_label"):
            self.ver_label.setText(
                f"Omega World {VERSION} · Star & Stone"
                if self._lang() == "en" else f"小世界 {VERSION} · 星对石")
        _era_color = {e[0]: e[5] for e in ml.ERA_INFO}
        for era, seal in self.era_seals.items():
            _c = _era_color[era]
            if era == cur_era:
                seal.setStyleSheet(
                    f"background: {_c};"
                    f" color: {INK if era == '白阳' else CARD};"
                    f" border: 2px solid {VERMILION_DARK}; border-radius: 4px;"
                    " font-size: 14pt; font-weight: bold;")
            else:
                seal.setStyleSheet(
                    f"background: {PAPER_PANEL};"
                    f" color: {INK_SOFT if era == '白阳' else _c};"
                    f" border: 1px solid {_c}; border-radius: 4px;"
                    " font-size: 14pt;")
        self.level_road.set_current(st.current_level(), st.cleared)
        if hasattr(self, "home_starchart"):
            self.home_starchart.set_progress(
                len(st.cleared), st.current_level(), self._lang())
        self.char_label.setText(st.display_name(self._lang()))
        if hasattr(self, "home_name_edit") and st.player_name \
                and not self.home_name_edit.text():
            self.home_name_edit.setText(st.player_name)
        if getattr(self, "_current_model", None):
            self.home_model_btn.setText(
                f"Companion: {self._current_model_display} →"
                if self._lang() == "en"
                else f"同行者：{self._current_model_display} →")
        self._refresh_doors()
        self._refresh_onboard()

    def _level_clicked(self, level):
        self._selected_level = int(level)
        self._show_play("mainline")
        _info = ml.level_info(level, self._lang())
        self._set_status(
            f"Level {level} · {_info['place']} “{_info['title']}”"
            if self._lang() == "en" else
            f"第{level}关 · {_info['place']}「{_info['title']}」")

    def _door_walk(self):
        # 还没选同行者就先去选；选过直接进世界。
        if self.game is None:
            self.stack.setCurrentIndex(1)
            self._set_status("Pick a companion first, then walk." if self._lang() == "en" else "先选一个同行者，再走一程。")
        else:
            self._show_play("ask")

    def _door_witness(self):
        if self.game is None:
            self.stack.setCurrentIndex(1)
            self._set_status("Pick a companion first, then witness." if self._lang() == "en" else "先选一个同行者，再看同行见证。")
        else:
            self._show_play("exam")

    def _door_scripture(self):
        self._show_play("scripture")


    def _mainline_state(self):
        if getattr(self, "_mainline", None) is None:
            self._mainline = ml.MainlineState(self._save_dir())
        return self._mainline

    def _choose_character(self, name):
        st = self._mainline_state()
        st.choose_character(name)
        self._v22_state().advance_onboard(1)
        self._set_status(f"你是{name}——{ml.CHARACTERS[name]}。")
        self._refresh_mainline_page()
        self._refresh_home()

    def _set_player_name(self, edit):
        st = self._mainline_state()
        name = st.set_player_name(edit.text())
        if name:
            self._v22_state().advance_onboard(1)
            self._set_status(
                f"{name}, titled Ziwei. The stone is a fallen star; "
                "the star is the stone returned."
                if self._lang() == "en" else
                f"{name}，封号紫薇。石是下凡的星，星是归位的石。")
        self._refresh_mainline_page()
        self._refresh_home()

    def _build_mainline_page(self):
        """v24 主线地图（按 html 稿）：星对石开场、双进度、三纪卡片
        81 节点、关卡详情（地点/剧情/抉择/纪末补字/81 心得）；
        接模型小关、3-9 关与尘经济保留在页尾。"""
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(8)
        intro = QLabel(ml.INTRO_VERSE + chr(10) + ml.INTRO_LINE +
                       "书成紫薇动，律定凤凰训，参悟大品天仙诀。")
        self.mainline_intro = intro
        intro.setAlignment(Qt.AlignCenter)
        intro.setStyleSheet(f"color: {INK}; font-size: 13pt;")
        layout.addWidget(intro)
        # v25 主线星图大图（锚点：星图空位随关卡亮起）
        self.mainline_starchart = StarChartWidget(height=252)
        layout.addWidget(self.mainline_starchart)
        # 命名行
        name_row = QHBoxLayout()
        self.mainline_name_label = QLabel("")
        self.mainline_name_label.setStyleSheet(
            f"color: {VERMILION}; font-weight: bold; font-size: 12pt;")
        name_row.addWidget(self.mainline_name_label)
        self.mainline_name_edit = QLineEdit()
        self.mainline_name_edit.setPlaceholderText(
            self._t("name_placeholder"))
        self.mainline_name_edit.setMaximumWidth(180)
        self.mainline_name_edit.returnPressed.connect(
            lambda: self._set_player_name(self.mainline_name_edit))
        name_row.addWidget(self.mainline_name_edit)
        _nb = self._reg_i18n(QPushButton(), "set_name")
        _nb.clicked.connect(
            lambda: self._set_player_name(self.mainline_name_edit))
        name_row.addWidget(_nb)
        name_row.addStretch(1)
        self.mainline_prog_label = QLabel("")
        self.mainline_prog_label.setStyleSheet(f"color: {INK_SOFT};")
        name_row.addWidget(self.mainline_prog_label)
        layout.addLayout(name_row)
        # 双进度：书 / 律
        for attr, label in (("book", "书 · 书成紫薇动（诀字）"),
                            ("law", "律 · 律定凤凰训（抉择）")):
            r = QHBoxLayout()
            lab = QLabel(label)
            setattr(self, f"mainline_{attr}_bar_label", lab)
            lab.setMinimumWidth(190)
            r.addWidget(lab)
            bar = QProgressBar()
            bar.setTextVisible(True)
            bar.setAlignment(Qt.AlignCenter)
            r.addWidget(bar, 1)
            layout.addLayout(r)
            setattr(self, f"mainline_{attr}_bar", bar)
        self.mainline_tally_label = QLabel("")
        self.mainline_tally_label.setStyleSheet(f"color: {INK_SOFT};")
        layout.addWidget(self.mainline_tally_label)
        # 关卡详情
        detail = QFrame()
        detail.setObjectName("levelDetail")
        detail.setStyleSheet(
            f"QFrame#levelDetail {{ background: {CARD};"
            f" border: 1px solid {BORDER}; border-radius: 6px; }}")
        detail.setMaximumHeight(230)
        dl = QVBoxLayout(detail)
        self.level_place_label = QLabel("")
        self.level_place_label.setStyleSheet(
            f"color: {VERMILION}; letter-spacing: 2px;")
        self.level_place_label.setAlignment(Qt.AlignCenter)
        dl.addWidget(self.level_place_label)
        self.level_title_label = QLabel("")
        self.level_title_label.setAlignment(Qt.AlignCenter)
        self.level_title_label.setStyleSheet(
            "font-size: 16pt; font-weight: bold;")
        dl.addWidget(self.level_title_label)
        self.level_story_label = QLabel("")
        self.level_story_label.setAlignment(Qt.AlignCenter)
        self.level_story_label.setWordWrap(True)
        self.level_story_label.setStyleSheet("font-size: 12pt;")
        dl.addWidget(self.level_story_label)
        self.level_btn_row = QHBoxLayout()
        dl.addLayout(self.level_btn_row)
        self.level_result_label = QLabel("")
        self.level_result_label.setAlignment(Qt.AlignCenter)
        self.level_result_label.setWordWrap(True)
        self.level_result_label.setStyleSheet(f"color: {INK_SOFT};")
        dl.addWidget(self.level_result_label)
        layout.addWidget(detail)
        # 三纪卡片 + 81 节点
        self.level_node_btns = {}
        self.era_head_labels = []
        for name, when, mend, lo, hi, color, boss in ml.ERA_INFO:
            head = QLabel(f"{name} · {when} · {mend}　第 {lo}–{hi} 关"
                          + ("　（纪末补字）" if name != "白阳"
                             else "　（80 纪末补字 · 81 北极星）"))
            self.era_head_labels.append(head)
            head.setStyleSheet(
                f"color: {INK if name == '白阳' else color};"
                f" border-left: 6px solid {color}; padding-left: 8px;"
                " font-size: 13pt; font-weight: bold;")
            layout.addWidget(head)
            grid = QGridLayout()
            grid.setSpacing(6)
            for lv in range(lo, hi + 1):
                b = QPushButton(str(lv))
                b.setFixedHeight(36)
                _info = ml.level_info(lv)
                b.setToolTip(f"{_info['place']} · {_info['title']}")
                b.clicked.connect(
                    lambda _c=False, l=lv: self._select_level(l))
                grid.addWidget(b, (lv - lo) // 9, (lv - lo) % 9)
                self.level_node_btns[lv] = b
            layout.addLayout(grid)
        # 书末空缺框
        self.mainline_book_label = QLabel("")
        self.mainline_book_label.setWordWrap(True)
        self.mainline_book_label.setAlignment(Qt.AlignCenter)
        self.mainline_book_label.setStyleSheet(
            f"color: {VERMILION}; font-size: 13pt; letter-spacing: 3px;")
        layout.addWidget(self._reg_i18n(QLabel(), "book_full"))
        layout.addWidget(self.mainline_book_label)
        # v28 经页：一生经历导出成传记（本地文件，可带走）
        bio_row = QHBoxLayout()
        self.biography_btn = QPushButton("导出经页 · 这一生的传记")
        self.biography_btn.setObjectName("autoBtn")
        self.biography_btn.clicked.connect(self._export_biography)
        bio_row.addWidget(self.biography_btn)
        self.biography_label = QLabel("")
        self.biography_label.setStyleSheet(f"color: {INK_SOFT};")
        self.biography_label.setWordWrap(True)
        bio_row.addWidget(self.biography_label, 1)
        layout.addLayout(bio_row)
        # 保留：接模型小关 + 走一程
        row = QHBoxLayout()
        row.addWidget(self._reg_i18n(QLabel(), "connect_side"))
        self.level1_btns = {}
        for src in ml.LEVEL1_SOURCES:
            b = QPushButton(src)
            b.clicked.connect(lambda _c=False, s=src: self._toggle_level1(s))
            row.addWidget(b)
            self.level1_btns[src] = b
        go2 = self._reg_i18n(QPushButton(), "walk_auto")
        go2.clicked.connect(lambda: self._show_play("ask"))
        row.addWidget(go2)
        row.addStretch(1)
        layout.addLayout(row)
        guard = QLabel("把关：" + "；".join(ml.GUARD_LINES) + "。")
        self.guard_label = guard
        guard.setStyleSheet(f"color: {INK_SOFT};")
        guard.setWordWrap(True)
        layout.addWidget(guard)
        # 保留：v22 第 3-9 关目标/进度/领取（尘经济）
        self.level_rows = {}
        for lv in sorted(v22mod.LEVELS_3_9):
            spec = v22mod.LEVELS_3_9[lv]
            r = QHBoxLayout()
            lab = QLabel("")
            lab.setWordWrap(True)
            r.addWidget(lab, 1)
            go = QPushButton(self._t("go_do"))
            go.clicked.connect(lambda _c=False, k=spec["go"]: self._show_play(k))
            r.addWidget(go)
            claim = QPushButton(self._t("claim"))
            claim.clicked.connect(lambda _c=False, l=lv: self._claim_level(l))
            r.addWidget(claim)
            layout.addLayout(r)
            self.level_rows[lv] = (lab, claim)
        self.econ_label = QLabel("")
        self.econ_label.setWordWrap(True)
        layout.addWidget(self.econ_label)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        self._selected_level = None
        self._boss_state = None
        self._level_result = ("", None)
        QTimer.singleShot(0, self._refresh_mainline_page)
        return page

    def _select_level(self, level):
        self._selected_level = int(level)
        self._boss_state = None
        self._refresh_mainline_page()

    def _clear_level_btns(self):
        while self.level_btn_row.count():
            item = self.level_btn_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _render_level_detail(self, st):
        lv = self._selected_level or st.current_level()
        en = self._lang() == "en"
        info = ml.level_info(lv, self._lang())
        era_name, _w, mend, _lo, _hi, color, _b = ml.ERA_INFO[ml.era_index(lv)]
        if en:
            _en_name, _en_when, mend = ml.ERA_INFO_EN[ml.era_index(lv)]
            era_name = _en_name
        kind = (("Era Boss · fill characters" if en else "纪末补字")
                if info["boss"] else
                ("The End · reflection" if en else "终点 · 心得")
                if lv == 81 else mend)
        self.level_place_label.setText(
            f"{era_name} · {info['place']} · Level {lv} · {kind}" if en
            else f"{era_name} · {info['place']} · 第 {lv} 关 · {kind}")
        self.level_place_label.setStyleSheet(
            f"color: {INK_SOFT if era_name == '白阳' else color};"
            " letter-spacing: 2px; font-weight: bold;")
        self.level_title_label.setText(info["title"])
        _echo = ml.echo_line(st, lv, self._lang())  # v28 回声：上一关抉择
        self.level_story_label.setText(
            (_echo + "\n" if _echo else "") + info["story"])
        self._clear_level_btns()
        result, result_lv = getattr(self, "_level_result", ("", None))
        self.level_result_label.setText(result if result_lv == lv else "")
        if not st.is_open(lv):
            self.level_result_label.setText(
                "Not reached yet. Walk the earlier levels and the road "
                "lights up, one by one." if en else
                "还没走到这一关。先走前面的关，路会一关关亮起来。")
            return
        if lv == 81:
            if lv in st.cleared:
                self.level_result_label.setText(
                    (f"The brightest star. Characters {len(st.got_chars)}/109. "
                     + (f"Carved on the stone: {st.final_text}"
                        if st.final_text
                        else "Reflection left blank; the light is dimmer."))
                    if en else
                    f"最亮的星。已得字 {len(st.got_chars)}/109。"
                    + (f"心得已刻在石上：{st.final_text}" if st.final_text
                       else "心得留空，星光略暗。"))
                return
            edit = QLineEdit()
            edit.setPlaceholderText(
                "Who are you? Write your reflection — blank is fine"
                if en else "你是谁？写下心得，留空也可以")
            edit.setMinimumWidth(320)
            self.level_btn_row.addWidget(edit)
            for starter in (("What I learned is", "The hardest level was",
                             "To the next stone I say:") if en else
                            ("我学到的是", "最难的一关是",
                             "我想对下一个石头说：")):
                sb = QPushButton(starter + "…")
                sb.clicked.connect(
                    lambda _c=False, t=starter, e=edit: e.setText(t + e.text()))
                self.level_btn_row.addWidget(sb)
            fb = QPushButton("Carve it on the stone" if en else "刻在石上")
            fb.setObjectName("autoBtn")
            fb.clicked.connect(lambda: self._finish_final(edit))
            self.level_btn_row.addWidget(fb)
            return
        if info["boss"]:
            self._render_boss(st, lv)
            return
        if lv == 3:
            self.level_story_label.setText(
                self.level_story_label.text()
                + ("\nThe furnace is here: feed it text, "
                   "train a small model of your own."
                   if en else
                   "\n碑后有炉：喂它文字，炼一个自己的小模型。"))
            fb = QPushButton("Open the Furnace · Level 3" if en
                             else "开炉炼丹 · 第3关")
            fb.setObjectName("autoBtn")
            fb.clicked.connect(lambda: self._show_play("furnace"))
            self.level_btn_row.addWidget(fb)
        chosen = st.choices.get(str(lv))
        for i, label in enumerate(info["options"]):
            b = QPushButton(("✓ " if chosen == i else "") + label)
            if i == 0:
                b.setObjectName("autoBtn")
            b.clicked.connect(
                lambda _c=False, l=lv, k=i: self._choose_level_option(l, k))
            self.level_btn_row.addWidget(b)
        if lv in st.cleared and result_lv != lv:
            chars = ml.level_chars(lv)
            self.level_result_label.setText(
                ("Level cleared." + (f" Into the Book: {chars}." if chars else ""))
                if en else
                "这一关走过了。" + (f"书上落下：{chars}。" if chars else ""))

    def _render_boss(self, st, lv):
        era = ml.BOSS_LEVELS[lv]
        en = self._lang() == "en"
        if lv in st.cleared:
            self.level_result_label.setText(
                "Characters complete; the Book's blanks are lit." if en
                else "补字完成，书末的空缺被点亮。")
            return
        bs = self._boss_state
        if not bs or bs["level"] != lv:
            bs = self._boss_state = {"level": lv, "era": era, "k": 0,
                                     "filled": set()}
        a, bnd = ml.ERA_CHAR_RANGE[era]
        blanks = ml.BOSS_BLANKS[era]
        seg = "".join(
            (ml.FULL_TEXT[i] if i in bs["filled"] else "□")
            if i in blanks else ml.FULL_TEXT[i]
            for i in range(a, bnd))
        self.level_story_label.setText(
            ("Characters are missing from the Formula. Pick the right one."
             if en else "诀文中缺了几个字，选出正确的那一个。")
            + chr(10) + seg)
        if bs["k"] >= len(blanks):
            return
        target = blanks[bs["k"]]
        correct = ml.FULL_TEXT[target]
        pool = [c for c in dict.fromkeys(ml.FULL_TEXT) if c != correct]
        rng = random.Random(lv * 100 + bs["k"])
        picks = [correct] + rng.sample(pool, 3)
        rng.shuffle(picks)
        for c in picks:
            b = QPushButton(c)
            b.setFixedSize(52, 52)
            b.setStyleSheet("font-size: 18pt;")
            b.clicked.connect(
                lambda _c=False, ch=c, ok=correct, t=target:
                self._boss_pick(ch, ok, t))
            self.level_btn_row.addWidget(b)

    def _boss_pick(self, ch, correct, target):
        bs = self._boss_state
        if not bs:
            return
        if ch != correct:
            self.level_result_label.setText(
                "Not that one. Think again." if self._lang() == "en"
                else "不是这个，再想想。")
            return
        bs["filled"].add(target)
        bs["k"] += 1
        lv = bs["level"]
        if bs["k"] >= len(ml.BOSS_BLANKS[bs["era"]]):
            res = self._mainline_state().complete_boss(lv)
            self._boss_state = None
            self._level_result = (
                (f"Complete — the blanks are lit: {res['chars']}."
                 if self._lang() == "en" else
                 f"补字完成，书末的空缺被点亮：{res['chars']}。"), lv)
            self._refresh_mainline_page()
            self._refresh_home()
        else:
            self._level_result = (
                ("Correct." if self._lang() == "en" else "对。"), lv)
            self._refresh_mainline_page()

    def _choose_level_option(self, lv, idx):
        st = self._mainline_state()
        res = st.choose(lv, idx)
        if res:
            en = self._lang() == "en"
            picked = (ml.level_info(lv, "en")["options"][idx] if en
                      else res["picked"])
            txt = (f"You chose “{picked}”." if en
                   else f"你选择了“{res['picked']}”。")
            if res["first"] and res["chars"]:
                txt += (f" Into the Book: {res['chars']}." if en
                        else f" 书上落下：{res['chars']}。")
            if res["first"]:
                _tag = (ml.TAG_NAMES_EN if en else ml.TAG_NAMES)[res["tag"]]
                txt += (f" Law: {_tag} +1." if en
                        else f" 律：{_tag} +1。")
            self._level_result = (txt, lv)
            self._selected_level = min(81, lv + 1) if res["first"] else lv
            if res["first"]:
                self._level_result = (
                    txt + (f" Next: Level {lv + 1}." if en
                           else f" 下一关：第 {lv + 1} 关。"), lv + 1)
        self._refresh_mainline_page()
        self._refresh_home()

    def _finish_final(self, edit):
        st = self._mainline_state()
        res = st.finish_final(edit.text())
        if res:
            self._level_result = (
                (f"The stone returns, the brightest star. "
                 f"Characters {res['got']}/109."
                 if self._lang() == "en" else
                 f"石头归位，成为最亮的星。已得字 {res['got']}/109。"), 81)
        self._refresh_mainline_page()
        self._refresh_home()

    def _export_biography(self):
        """v28 经页导出：写本地文件（存档目录），路径报在页上。"""
        en = self._lang() == "en"
        text = ml.biography_text(self._mainline_state(), self._lang())
        path = self._save_dir() / ("scripture-page.txt" if en else "经页.txt")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            msg = (f"Scripture page written: {path}" if en
                   else f"经页已写好：{path}")
        except Exception as e:  # 写不了就明说，不假装
            msg = (f"Could not write scripture page: {e}" if en
                   else f"经页没写成：{e}")
        if hasattr(self, "biography_label"):
            self.biography_label.setText(msg)
        self._set_status(msg)

    def _claim_level(self, level):
        g = self.game.gacha if self.game else None
        ok, dust, keys = self._v22_state().claim_level(level, self._stats(), g)
        if ok:
            self._log(
                (f"Level {level} cleared: +{dust} dust"
                 + (f", +{keys} key(s)" if keys else "") + ".")
                if self._lang() == "en" else
                f"第{level}关过关：得尘 +{dust}"
                + (f"，钥匙 +{keys}" if keys else "") + "。")
            self._refresh_world()
        else:
            self._set_status(
                "Not met yet, or already claimed."
                if self._lang() == "en" else "还没达标，或已经领过了。")
        self._refresh_mainline_page()
        self._refresh_home()

    def _toggle_level1(self, source):
        st = self._mainline_state()
        score = st.toggle_level1(source)
        if self._lang() == "en":
            self._set_status(
                f"Level 1: {score} point(s)"
                + (" — passed; auto-run is open." if st.level1_passed()
                   else "."))
        else:
            self._set_status(f"第一关 {score} 分" + ("，过关，第二关自动跑开着。" if st.level1_passed() else "。"))
        self._refresh_mainline_page()
        self._refresh_home()

    def _refresh_mainline_page(self):
        if not hasattr(self, "level_node_btns"):
            return
        st = self._mainline_state()
        en = self._lang() == "en"
        if hasattr(self, "mainline_intro"):
            self.mainline_intro.setText(
                ml.INTRO_VERSE + chr(10) + ml.INTRO_LINE_EN + chr(10)
                + self._t("intro_line") if en else
                ml.INTRO_VERSE + chr(10) + ml.INTRO_LINE
                + "书成紫薇动，律定凤凰训，参悟大品天仙诀。")
        if hasattr(self, "mainline_name_edit"):
            self.mainline_name_edit.setPlaceholderText(
                self._t("name_placeholder"))
        if hasattr(self, "biography_btn"):
            self.biography_btn.setText(
                "Export Scripture Page · biography of one life" if en
                else "导出经页 · 这一生的传记")
        for _attr, _key in (("book", "book_bar"), ("law", "law_bar")):
            _lab = getattr(self, f"mainline_{_attr}_bar_label", None)
            if _lab is not None:
                _lab.setText(self._t(_key))
        for _i, _head in enumerate(getattr(self, "era_head_labels", [])):
            _name, _when, _mend, _lo, _hi, _c, _b = ml.ERA_INFO[_i]
            if en:
                _en, _ew, _em = ml.ERA_INFO_EN[_i]
                _head.setText(
                    f"{_en} · {_ew} · {_em}  Levels {_lo}–{_hi}"
                    + ("  (80: fill characters · 81: North Star)"
                       if _name == "白阳" else "  (era Boss: fill characters)"))
            else:
                _head.setText(
                    f"{_name} · {_when} · {_mend}　第 {_lo}–{_hi} 关"
                    + ("　（纪末补字）" if _name != "白阳"
                       else "　（80 纪末补字 · 81 北极星）"))
        for _lv, _btn in self.level_node_btns.items():
            _info = ml.level_info(_lv, self._lang())
            _btn.setToolTip(f"{_info['place']} · {_info['title']}")
        for _src, _btn in getattr(self, "level1_btns", {}).items():
            _btn.setText(ml.LEVEL1_SOURCES_EN[_src] if en else _src)
        if hasattr(self, "guard_label"):
            self.guard_label.setText(
                self._t("guard_prefix")
                + ("; ".join(ml.GUARD_LINES_EN) + "." if en
                   else "；".join(ml.GUARD_LINES) + "。"))
        if hasattr(self, "mainline_starchart"):
            self.mainline_starchart.set_progress(
                len(st.cleared), st.current_level(), self._lang())
        self.mainline_name_label.setText(st.display_name(self._lang()))
        if st.player_name and not self.mainline_name_edit.text():
            self.mainline_name_edit.setText(st.player_name)
        got, total = st.book_progress()
        law, law_total = st.law_progress()
        self.mainline_prog_label.setText(
            f"Cleared {len(st.cleared)} / 81 levels" if en
            else f"已通过 {len(st.cleared)} / 81 关")
        self.mainline_book_bar.setRange(0, total)
        self.mainline_book_bar.setValue(got)
        self.mainline_book_bar.setFormat(
            f"Book {got} / {total}" if en else f"书 {got} / {total} 字")
        self.mainline_law_bar.setRange(0, law_total)
        self.mainline_law_bar.setValue(law)
        self.mainline_law_bar.setFormat(
            f"Law {law} / {law_total}" if en else f"律 {law} / {law_total}")
        self.mainline_tally_label.setText(
            (f"Focus {st.tally['f']}  Luck {st.tally['l']}  "
             f"Mystery {st.tally['m']}  ·  Models connected "
             f"{st.level1_score()}") if en else
            f"专注 {st.tally['f']}　幸运 {st.tally['l']}　"
            f"神秘 {st.tally['m']}　·　接模型 {st.level1_score()} 分")
        cur = st.current_level()
        sel = self._selected_level or cur
        for lv, b in self.level_node_btns.items():
            color = ml.ERA_INFO[ml.era_index(lv)][5]
            boss = lv in ml.BOSS_LEVELS
            if lv in st.cleared:
                style = (f"background: {color};"
                         f" color: {INK if ml.era_of(lv) == '白阳' else '#fff'};"
                         f" border: 1px solid {color}; border-radius: 6px;")
            elif lv == cur:
                style = (f"background: {CARD}; color: {INK};"
                         f" border: 2px solid {VERMILION};"
                         " border-radius: 6px; font-weight: bold;")
            elif st.is_open(lv):
                style = (f"background: #f1eee8; color: {INK};"
                         f" border: 1px solid {color}; border-radius: 6px;")
            else:
                style = (f"background: {PAPER}; color: #bbb;"
                         f" border: 1px solid {BORDER}; border-radius: 6px;")
            if boss and lv not in st.cleared:
                style += f" border: 1px solid {VERMILION};"
            if lv == sel:
                style += f" border: 2px solid {INK};"
            b.setStyleSheet(style)
        self.mainline_book_label.setText(st.book_text())
        self._render_level_detail(st)
        if hasattr(self, "level_rows"):
            stats = self._stats(); v = self._v22_state()
            for lv, (lab, claim) in self.level_rows.items():
                spec = v22mod.LEVELS_3_9[lv]
                done, cur_n, need = v.level_status(lv, stats)
                title = spec["title"] if self._lang() == "zh" else spec["title_en"]
                goal = spec["goal"] if self._lang() == "zh" else spec["goal_en"]
                state = self._t("cleared") if lv in v.claimed_levels else f"{cur_n}/{need}"
                lab.setText(
                    f"Level {lv} “{title}” {goal} · {state} · "
                    f"+{spec['dust']} dust" if en else
                    f"第{lv}关「{title}」{goal} · {state} · +{spec['dust']}尘")
                claim.setEnabled(done and lv not in v.claimed_levels)
            g = self.game.gacha if self.game else None
            self.econ_label.setText(
                f"{self._t('dust')} {g.dust if g else 0} · "
                f"{self._t('keys')} {v.keys} · "
                + ("Witness +30 dust / resident tempo +20 / Boss win "
                   "+50 + key / " if en else
                   "考场+30尘 / 常驻每节奏+20尘 / Boss胜+50尘+钥匙 / ")
                + (f"{v22mod.PACK_COST_DUST} dust = 1 pack (Cards)"
                   if en else
                   f"{v22mod.PACK_COST_DUST}尘换1包（卡册页）"))

    def _build_scripture_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(QLabel("空白经页：见证说清了 95%，最后一行空着。"
                                "走过的人在这里留字，字会留在世界里。"))
        from PySide6.QtWidgets import QTextEdit as _QTextEdit
        self.scripture_page_text = _QTextEdit()
        self.scripture_page_text.setReadOnly(True)
        layout.addWidget(self.scripture_page_text, 1)
        row = QHBoxLayout()
        self.scripture_page_edit = QLineEdit()
        self.scripture_page_edit.setPlaceholderText(
            "那 5% 的神秘，写一句留在这里…")
        self.scripture_page_edit.returnPressed.connect(
            self._scripture_page_write)
        row.addWidget(self.scripture_page_edit, 1)
        btn = QPushButton("写下")
        btn.clicked.connect(self._scripture_page_write)
        row.addWidget(btn)
        layout.addLayout(row)
        return page

    def _refresh_scripture_page(self):
        try:
            import solstice_mark as _sm
            _sm.maybe_inscribe(self._save_dir())
        except Exception:  # noqa: BLE001
            pass
        entries = ex.load_scripture(self._save_dir())
        _st = self._mainline_state()
        _head = (f"【{ml.era_of(_st.current_level())}纪元 · 第{_st.current_level()}关"
                 f"「{ml.level_title(_st.current_level())}」"
                 + (f" · {_st.display_name()}" if _st.player_name else "") + "】")
        import html as _html
        if entries:
            rows = []
            for e in entries:
                line = _html.escape(str(e["line"]))
                when = _html.escape(str(e.get("time", "?")))
                if "冬至" in str(e["line"]):
                    rows.append(f'<div style="color:#b8860b; font-weight:bold;">'
                                f"· {line}（{when}）</div>")
                else:
                    rows.append(f"<div>· {line}（{when}）</div>")
            body_html = "".join(rows)
        else:
            body_html = "<div>经页还空着。走完一程的人，会在这里留第一行字。</div>"
        self.scripture_page_text.setHtml(
            f'<div style="color:{INK_SOFT};">{_html.escape(_head)}</div>'
            + body_html)

    def _scripture_page_write(self):
        line = self.scripture_page_edit.text().strip()
        if not line:
            return
        ex.append_scripture(self._save_dir(), line)
        self.scripture_page_edit.clear()
        self._log(f"空白经页写下：{line}")
        self._refresh_scripture_page()

    # ---- 第一页：选模型 ----
    def _build_model_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        head = QHBoxLayout()
        cover = find_cover_image()
        if cover:
            pm = QPixmap(cover)
            thumb = QLabel()
            thumb.setPixmap(pm.scaled(52, 70, Qt.KeepAspectRatio,
                                      Qt.SmoothTransformation))
            thumb.setStyleSheet(f"border: 1px solid {BORDER};")
            head.addWidget(thumb)
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        t1 = QLabel("小世界")
        t1.setObjectName("titleBig")
        title_box.addWidget(t1)
        t2 = QLabel("OMEGA · 取经 · 水墨文字冒险")
        t2.setObjectName("titleSub")
        title_box.addWidget(t2)
        head.addLayout(title_box)
        head.addStretch(1)
        layout.addLayout(head)
        hint = self._reg_i18n(QLabel(), "model_hint")
        hint.setStyleSheet(f"color: {INK_SOFT};")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        # 自带模型
        layout.addWidget(self._reg_i18n(self._section_label(""), "bundled"))
        self.model_cards_box = QVBoxLayout()
        self.model_cards_box.setSpacing(6)
        layout.addLayout(self.model_cards_box)
        self.model_empty_label = QLabel("正在找模型…")
        self.model_empty_label.setStyleSheet(f"color: {INK_SOFT};")
        layout.addWidget(self.model_empty_label)
        self.model_cards = {}  # key（解析后路径） -> 卡片按钮
        browse = self._reg_i18n(QPushButton(), "browse")
        browse.clicked.connect(self._browse_model)
        layout.addWidget(browse)
        # 本地服务 · Ollama
        layout.addWidget(self._section_label("本地服务 · Ollama"))
        self.ollama_status_label = QLabel("正在探测本地服务…")
        self.ollama_status_label.setStyleSheet(f"color: {INK_SOFT};")
        self.ollama_status_label.setWordWrap(True)
        layout.addWidget(self.ollama_status_label)
        self.ollama_cards_box = QVBoxLayout()
        self.ollama_cards_box.setSpacing(6)
        layout.addLayout(self.ollama_cards_box)
        self.ollama_cards = {}  # 模型名 -> 卡片按钮
        # 云端模型 · OpenAI 兼容
        layout.addWidget(self._reg_i18n(self._section_label(""), "cloud"))
        self.openai_base_edit = QLineEdit()
        self.openai_base_edit.setPlaceholderText(
            "地址，如 https://api.openai.com/v1")
        layout.addWidget(self.openai_base_edit)
        self.openai_key_edit = QLineEdit()
        self.openai_key_edit.setPlaceholderText("Key（只存本机，不上传）")
        self.openai_key_edit.setEchoMode(QLineEdit.Password)
        layout.addWidget(self.openai_key_edit)
        self.openai_model_edit = QLineEdit()
        self.openai_model_edit.setPlaceholderText(
            "模型名可留空（连接后自动识别），也可手填")
        layout.addWidget(self.openai_model_edit)
        self.openai_connect_btn = self._reg_i18n(QPushButton(), "connect")
        self.openai_connect_btn.clicked.connect(self._on_openai_connect)
        layout.addWidget(self.openai_connect_btn)
        self.openai_status_label = QLabel("")
        self.openai_status_label.setStyleSheet(f"color: {INK_SOFT};")
        self.openai_status_label.setWordWrap(True)
        layout.addWidget(self.openai_status_label)
        # 连接后服务返回的模型列表：下拉选一个，选完出卡。没连上之前藏着。
        self.openai_model_combo = QComboBox()
        self.openai_model_combo.setVisible(False)
        self.openai_model_combo.activated.connect(
            self._on_openai_model_picked)
        layout.addWidget(self.openai_model_combo)
        self._openai_connected_base = None  # 最近一次连上的地址
        self.openai_cards_box = QVBoxLayout()
        self.openai_cards_box.setSpacing(6)
        layout.addLayout(self.openai_cards_box)
        self.openai_cards = {}  # 模型名 -> 卡片按钮
        layout.addStretch(1)
        return page

    @staticmethod
    def _section_label(text):
        lab = QLabel(text)
        lab.setStyleSheet(f"color: {INK_SOFT}; font-weight: bold;")
        return lab

    def _save_dir(self):
        """存档目录：data_dir 给了就用它，否则是脚本所在目录。
        last_model.json、benchmark_results.json 都放这里。"""
        return Path(self.data_dir) if self.data_dir is not None else HERE

    def _refresh_model_list(self, models=None):
        """画第一页的自带模型卡片。models 不给就现场发现一次。"""
        if models is None:
            models = discover_models()
        self._models = models
        while self.model_cards_box.count():
            w = self.model_cards_box.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.model_cards = {}
        last = last_selection(self._save_dir())
        for m in models:
            key = str(Path(m["path"]).resolve())
            step = f"{m['step']} 步" if m["step"] is not None else "步数未知"
            text = f"{m['name']}\n{step} · {m['size_mb']:.0f} MB"
            if last == ("npz", key) or (last and last[0] == "npz"
                                        and str(Path(last[1]).resolve()) == key):
                text += "（上次用过）"
            b = QPushButton(text)
            b.setObjectName("modelCard")
            b.clicked.connect(lambda _c=False, p=m["path"]: self._select_model(("npz", p)))
            self.model_cards_box.addWidget(b)
            self.model_cards[key] = b
        if last and last[0] == "npz":
            self._mark_model_card(("npz", last[1]))
        if models:
            self.model_empty_label.setText("")
            self.model_empty_label.hide()
        else:
            self.model_empty_label.setText(
                "没找到自带模型：点下面“浏览其他模型…”选一个 .npz。")
            self.model_empty_label.show()

    def _refresh_ollama_list(self, models):
        """画第一页的 Ollama 卡片。models 是 probe() 的结果：
        None 表示没探到服务，[] 表示服务在但没装模型。"""
        while self.ollama_cards_box.count():
            w = self.ollama_cards_box.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.ollama_cards = {}
        if models is None:
            self.ollama_status_label.setText(
                "未检测到本地服务（需先在电脑上装好 Ollama 并运行）。")
            return
        if not models:
            self.ollama_status_label.setText(
                "本地服务在，但还没装模型：先在 Ollama 里 pull 一个模型再来。")
            return
        self.ollama_status_label.setText(f"本地服务已连上，共 {len(models)} 个模型。")
        last = last_selection(self._save_dir())
        for m in models:
            text = f"{m['name']}\n{op.format_size(m.get('size', 0))}"
            if last == ("ollama", m["name"]):
                text += "（上次用过）"
            b = QPushButton(text)
            b.setObjectName("modelCard")
            b.clicked.connect(
                lambda _c=False, n=m["name"]: self._select_model(("ollama", n)))
            self.ollama_cards_box.addWidget(b)
            self.ollama_cards[m["name"]] = b
        if last and last[0] == "ollama":
            self._mark_model_card(last)

    def _on_ollama_probed(self, kind, val):
        if kind == "ok":
            self._refresh_ollama_list(val)
        else:
            self._refresh_ollama_list(None)
            self._set_status(self._human(val))

    def _refresh_openai_section(self):
        """第一页云端区：按保存的配置预填地址/模型名；上次用的是云端模型
        就把那张卡画出来（不用联网，点卡才连）。Key 不回填，只提示已存。"""
        cfg = load_openai_config(self._save_dir())
        if cfg.get("base_url"):
            self.openai_base_edit.setText(cfg["base_url"])
        if cfg.get("model"):
            self.openai_model_edit.setText(cfg["model"])
        if load_openai_key(self._save_dir()):
            self.openai_status_label.setText("Key 已保存在本机（不用重填）。")
        last = last_selection(self._save_dir())
        if last and last[0] == "openai" and last[1]:
            self._refresh_openai_cards(last[1])

    def _refresh_openai_cards(self, model):
        """画第一页的云端模型卡（用户选定/手填的那一个，和 Ollama 卡
        一样点选）。model 为空就不画卡。"""
        while self.openai_cards_box.count():
            w = self.openai_cards_box.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.openai_cards = {}
        if not model:
            return
        cfg = load_openai_config(self._save_dir())
        base = cfg.get("base_url") or ocp.DEFAULT_BASE_URL
        host = base.replace("https://", "").replace("http://", "").rstrip("/")
        text = f"{model}\n云端 · {host}"
        last = last_selection(self._save_dir())
        if last == ("openai", model):
            text += "（上次用过）"
        b = QPushButton(text)
        b.setObjectName("modelCard")
        b.clicked.connect(
            lambda _c=False, n=model: self._select_model(("openai", n)))
        self.openai_cards_box.addWidget(b)
        self.openai_cards[model] = b
        if last == ("openai", model):
            self._mark_model_card(last)

    def _on_openai_connect(self):
        """“连接”按钮：拿地址 + Key 探一下云端服务，模型名可留空。
        探测在后台跑，界面不卡。模型名填了就直接用填的；没填就把
        服务返回的模型列表列出来让用户选。成功才存配置和 Key（只在
        用户新输了 Key 时才重写 Key 文件），失败只在界面写一句人话，
        不弹窗。"""
        base_url = self.openai_base_edit.text().strip() or ocp.DEFAULT_BASE_URL
        typed_key = self.openai_key_edit.text().strip()
        model = self.openai_model_edit.text().strip()
        api_key = typed_key or load_openai_key(self._save_dir())
        if not api_key:
            self.openai_status_label.setText("先填 Key。")
            return
        self.openai_connect_btn.setEnabled(False)
        self.openai_status_label.setText("正在连云端服务…")
        self._run_bg(
            lambda: ocp.probe_reason(base_url, api_key),
            lambda k, v: self._on_openai_connected(k, v, base_url, typed_key,
                                                   model))

    def _on_openai_connected(self, kind, val, base_url, typed_key, model):
        self.openai_connect_btn.setEnabled(True)
        if kind != "ok":
            self.openai_status_label.setText(self._human(val))
            return
        models, reason = val
        if models is None and reason in ("unauthorized", "unreachable",
                                         "timeout"):
            msg = {
                "unauthorized": "Key 不对（云端返回 401/403），检查一下 Key。",
                "unreachable": "连不上这个地址，检查一下地址、网络。",
                "timeout": "连云端服务超时，网络可能太慢，再试一次。",
            }[reason]
            self.openai_status_label.setText(msg)
            return
        # 服务应了：models 是列表（可能为空）；models 为 None 且走到
        # 这里，说明服务没有 /models 接口（error / http xxx），Key
        # 还没验过，手填模型名兜底。
        self._openai_connected_base = base_url
        if model:
            # 手填模型名：直接用他填的，不看列表。
            save_openai_config(base_url, model, self._save_dir())
            if typed_key:
                save_openai_key(typed_key, self._save_dir())
                self.openai_key_edit.clear()
            self.openai_model_combo.setVisible(False)
            if models is not None:
                self.openai_status_label.setText(
                    f"已连上云端服务（能查到 {len(models)} 个模型）。"
                    "点下面卡片选这个模型。")
            else:
                self.openai_status_label.setText(
                    "这个服务没返回模型列表，先按手填的模型名用。"
                    "点下面卡片选这个模型。")
            self._refresh_openai_cards(model)
            return
        if not models:
            # 没填模型名，列表也没回来：提示手填。Key 验过了
            # （列表为空也算）才存；没验过就留在输入框里，
            # 用户填完模型名再点连接时还用得上。
            cfg = load_openai_config(self._save_dir())
            save_openai_config(base_url, cfg.get("model", ""),
                               self._save_dir())
            if typed_key and models is not None:
                save_openai_key(typed_key, self._save_dir())
                self.openai_key_edit.clear()
            self.openai_model_combo.setVisible(False)
            self.openai_status_label.setText(
                "连上了，但服务没返回模型列表。"
                "在上面手填模型名，再点“连接”。")
            return
        # 列表回来了：列出来让用户选，选完出卡。
        cfg = load_openai_config(self._save_dir())
        save_openai_config(base_url, cfg.get("model", ""), self._save_dir())
        if typed_key:
            save_openai_key(typed_key, self._save_dir())
            self.openai_key_edit.clear()
        names = v22mod.filter_chat_models([m["name"] for m in models])
        if not names:
            self.openai_status_label.setText(
                "这个服务返回的都不是聊天模型（像向量模型）。"
                "手填一个聊天模型名再点连接。")
            return
        combo = self.openai_model_combo
        combo.clear()
        combo.addItems(names)
        if cfg.get("model") in names:
            combo.setCurrentIndex(names.index(cfg["model"]))
        combo.setVisible(True)
        self.openai_status_label.setText(
            f"已连上云端服务，共 {len(names)} 个模型。在下面选一个。")

    def _on_openai_model_picked(self, index):
        """用户在下拉里选了云端模型：填回模型名框、存配置、出卡。
        点卡才真正进小世界，和 Ollama 卡一样。"""
        model = self.openai_model_combo.itemText(index).strip()
        if not model:
            return
        base_url = (self._openai_connected_base
                    or self.openai_base_edit.text().strip()
                    or ocp.DEFAULT_BASE_URL)
        self.openai_model_edit.setText(model)
        save_openai_config(base_url, model, self._save_dir())
        self.openai_status_label.setText(
            f"已选 {model}。点下面卡片选这个模型。")
        self._refresh_openai_cards(model)

    def _mark_model_card(self, sel):
        """高亮一张模型卡（自带、Ollama 或云端），别的卡恢复原样。"""
        kind, val = sel
        for b in (list(self.model_cards.values())
                  + list(self.ollama_cards.values())
                  + list(self.openai_cards.values())):
            b.setProperty("current", False)
            b.style().unpolish(b)
            b.style().polish(b)
        target = None
        if kind == "npz":
            target = self.model_cards.get(str(Path(val).resolve()))
        elif kind == "ollama":
            target = self.ollama_cards.get(val)
        else:
            target = self.openai_cards.get(val)
        if target is not None:
            target.setProperty("current", True)
            target.style().unpolish(target)
            target.style().polish(target)
        self._selected_model = sel

    def _select_model(self, sel):
        """第一页点一张卡：高亮、记住、加载、进第二页。加载失败留在第一页
        plain 报错，不退出。"""
        self._mark_model_card(sel)
        remember_selection(sel, self._save_dir())
        self._load_selection(sel)

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选一个模型产品（.npz）", str(HERE),
            "NumPy 模型 (*.npz);;全部文件 (*.*)")
        if not path:
            return
        key = str(Path(path).resolve())
        if key not in self.model_cards:
            try:
                size_mb = Path(path).stat().st_size / (1024 * 1024)
            except Exception:
                size_mb = 0.0
            self._refresh_model_list(self._models + [
                {"path": path, "name": Path(path).name,
                 "step": model_step(Path(path).name), "size_mb": size_mb}])
        self._select_model(("npz", path))

    def _run_bg(self, fn, done):
        """后台线程跑 fn（可能是慢 HTTP），跑完回主线程调 done。
        done 收到 ("ok", 结果) 或 ("err", 异常字符串）。照视频生成
        那套 QTimer 轮询的写法，界面不卡。"""
        box = {}

        def _run():
            try:
                box["res"] = ("ok", fn())
            except Exception as e:  # noqa: BLE001 - 后台异常要带回界面
                box["res"] = ("err", str(e))

        threading.Thread(target=_run, daemon=True).start()

        def _poll():
            if "res" not in box:
                QTimer.singleShot(200, _poll)
                return
            done(*box["res"])

        QTimer.singleShot(200, _poll)

    # ---- 第二页：游戏种类 ----
    def _build_kinds_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(10)
        top = QHBoxLayout()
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
        self.kinds_model_label = QLabel("模型：—")
        self.kinds_model_label.setStyleSheet(f"color: {INK_SOFT};")
        top.addWidget(self.kinds_model_label)
        change = self._reg_i18n(QPushButton(), "change_model")
        change.clicked.connect(self._show_model_page)
        top.addWidget(change)
        home_btn = self._reg_i18n(QPushButton(), "home")
        home_btn.clicked.connect(
            lambda: self.stack.setCurrentIndex(0))
        top.addWidget(home_btn)
        layout.addLayout(top)
        cards = QHBoxLayout()
        cards.setSpacing(10)
        self.kind_buttons = {}
        for kind, key in (("ask", "kind_ask"), ("exam", "kind_exam"),
                          ("album", "kind_album"), ("video", "kind_video")):
            b = self._reg_i18n(QPushButton(), key)
            b.setObjectName("bigCard")
            b.setMinimumHeight(120)
            b.clicked.connect(lambda _c=False, k=kind: self._show_play(k))
            cards.addWidget(b, 1)
            self.kind_buttons[kind] = b
        layout.addLayout(cards, 1)
        small = QHBoxLayout()
        small.addStretch(1)
        for kind, key in (("act1", None), ("reasoning", "reasoning"),
                          ("level8", "level8"),
                          ("lessons", "lessons"), ("log", "world_log"),
                          ("bench", "bench"), ("resident", "resident")):
            b = (QPushButton("第一幕 · 我是谁") if key is None
                 else QPushButton("第7关 · 风起石落") if key == "reasoning"
                 else QPushButton("第8关 · 山下有人") if key == "level8"
                 else self._reg_i18n(QPushButton(), key))
            b.setObjectName("smallEntry")
            b.clicked.connect(lambda _c=False, k=kind: self._show_play(k))
            small.addWidget(b)
            self.kind_buttons[kind] = b
        small.addStretch(1)
        layout.addLayout(small)
        layout.addStretch(1)
        return page

    # ---- 第三页：玩法（按种类进整页）----
    def _build_play_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self.play_stack = QStackedWidget()
        layout.addWidget(self.play_stack, 1)
        self.play_pages = {
            "ask": self._build_ask_page(),
            "album": self._play_page("抽卡", self._build_album_page()),
            "video": self._play_page("做视频", self._build_video_page()),
            "lessons": self._play_page("课程", self._build_lessons_page()),
            "log": self._play_page("世界日志", self._build_world_log_page()),
            "bench": self._play_page("成绩单", self._build_bench_page()),
            "resident": self._play_page("常驻游戏场",
                                        self._build_resident_page()),
            "exam": self._play_page("同行见证", self._build_exam_page()),
            "scripture": self._play_page("空白经页",
                                         self._build_scripture_page()),
            "mainline": self._play_page("书成紫薇动，律定凤凰训",
                                        self._build_mainline_page()),
            "furnace": self._play_page("炼丹炉 · 第3关",
                                       self._build_furnace_page()),
            "act1": self._play_page("第一幕 · 醒 —— 我是谁",
                                    self._build_act1_page()),
            "reasoning": self._play_page("第7关 · 风起石落",
                                         self._build_reasoning_page()),
            "level8": self._play_page("第8关 · 山下有人",
                                      self._build_level8_page()),
        }
        for p in self.play_pages.values():
            self.play_stack.addWidget(p)
        return page

    def _back_bar(self, title):
        row = QHBoxLayout()
        b = self._reg_i18n(QPushButton(), "back")
        b.setObjectName("backBtn")
        b.clicked.connect(self._show_kinds_page)
        row.addWidget(b)
        _keys = {"抽卡": "title_album", "做视频": "title_video",
                 "课程": "lessons", "世界日志": "world_log",
                 "成绩单": "bench", "常驻游戏场": "resident",
                 "同行见证": "witness", "空白经页": "scripture",
                 "书成紫薇动，律定凤凰训": "title_mainline"}
        t = (self._reg_i18n(QLabel(), _keys[title]) if title in _keys
             else QLabel(title))
        t.setObjectName("titleBig")
        row.addWidget(t)
        row.addStretch(1)
        return row

    def _play_page(self, title, content):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)
        layout.addLayout(self._back_bar(title))
        # v30 防截断：玩法页内容进滚动区，小窗滚动看全、不切边
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        return page

    # ---- 问一问页：原来的走动 + 动作 + 问问题合在一页 ----
    def _build_ask_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)
        layout.addLayout(self._back_bar("问一问"))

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
        self.persona_cb.setMinimumWidth(76)
        top.addWidget(self.persona_cb)
        top.addWidget(QLabel("我想："))
        self.intent_edit = QLineEdit()
        self.intent_edit.setMinimumWidth(70)
        top.addWidget(self.intent_edit)
        self.apply_btn = QPushButton("应用")
        self.apply_btn.clicked.connect(self._apply_self)
        top.addWidget(self.apply_btn)
        self.archive_cb = QCheckBox("记录对话")
        self.archive_cb.setChecked(True)
        self.archive_cb.toggled.connect(self._toggle_archive)
        top.addWidget(self.archive_cb)
        layout.addLayout(top)

        # ---- 状态题跋行（v18 关内上半页）：地点 · 昼夜 · 人物 ----
        self.inscription_label = QLabel("题跋：—")
        self.inscription_label.setStyleSheet(
            f"color: {VERMILION}; font-size: 13pt; font-weight: bold;"
            f" border-bottom: 1px solid {BORDER}; padding: 2px 4px;")
        self.inscription_label.setWordWrap(True)
        layout.addWidget(self.inscription_label)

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
            v.setWordWrap(True)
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

        # ---- 走动一行 ----
        row = QHBoxLayout()
        row.setContentsMargins(4, 4, 4, 4)
        for loc in LOCATIONS:
            b = QPushButton(loc)
            b.setMinimumWidth(60)
            b.clicked.connect(lambda _c=False, d=loc: self._do(
                f"去{loc}", lambda: self.game.move(d)))
            row.addWidget(b)
            self.move_buttons[loc] = b
        row.addStretch(1)
        layout.addLayout(row)

        # ---- 动作一行 ----
        row = QHBoxLayout()
        row.setContentsMargins(4, 4, 4, 4)
        b = QPushButton("查看")
        b.setMinimumWidth(60)
        b.clicked.connect(lambda: self._do("查看", self.game.look))
        row.addWidget(b)
        self.take_box = QHBoxLayout()
        row.addLayout(self.take_box)
        self.talk_box = QHBoxLayout()
        row.addLayout(self.talk_box)
        row.addStretch(1)
        layout.addLayout(row)

        # ---- 问问题：v30 两行网格，小窗按钮字不切 ----
        grid = QGridLayout()
        grid.setContentsMargins(4, 4, 4, 4)
        self.ask_buttons = []
        for qi, q in enumerate(wsp.QUESTIONS):
            b = QPushButton(q)
            b.clicked.connect(lambda _c=False, i=qi: self._do(
                f"问：{wsp.QUESTIONS[i]}", lambda: self.game.ask(i)))
            grid.addWidget(b, qi // 2, qi % 2)
            self.ask_buttons.append(b)
        self.free_edit = QLineEdit()
        self.free_edit.setMinimumWidth(80)
        self.free_edit.setPlaceholderText("自由问…")
        grid.addWidget(self.free_edit, 2, 0)
        send_row = QHBoxLayout()
        send = QPushButton("发送")
        send.clicked.connect(self._ask_free)
        send_row.addWidget(send)
        # v30 推理追问（轻量）：答完追问一句为啥，模型说依据
        self.why_btn = QPushButton("为啥？")
        self.why_btn.setEnabled(False)
        self.why_btn.clicked.connect(self._ask_why)
        send_row.addWidget(self.why_btn)
        grid.addLayout(send_row, 2, 1)
        layout.addLayout(grid)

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
        return page

    # ---- 页间导航 ----
    def _show_model_page(self):
        if self.busy or self._resident_busy:
            self._set_status("模型在想，等一下再换。")
            return
        self.stack.setCurrentIndex(1)
        self._current_kind = None

    def _show_kinds_page(self):
        if self.busy:
            self._set_status("模型在想，等一下再走。")
            return
        if self.game is not None:
            self.kinds_model_label.setText(f"模型：{self._current_model_display}")
        self.stack.setCurrentIndex(2)
        self._current_kind = None

    def _show_play(self, kind):
        if kind == "mainline":
            self._refresh_mainline_page()
        if kind == "act1":
            self._refresh_act1_page()
        if kind == "reasoning":
            self._refresh_reasoning_page()
        if kind == "level8":
            self._refresh_level8_page()
        """进第三页的某一种玩法。问一问第一次进时触发自动玩（静默：
        没桥接器就不跑，不弹框；按钮随时能再跑）。"""
        if self.busy:
            self._set_status("模型在想，等一下再走。")
            return
        self._current_kind = kind
        self.play_stack.setCurrentWidget(self.play_pages[kind])
        self.stack.setCurrentIndex(3)
        if kind == "bench":
            self._refresh_bench()
        if kind == "exam":
            self._refresh_exam()
        if kind == "album":
            self._refresh_album()
        if kind == "scripture":
            self._refresh_scripture_page()
        if kind == "ask" and self.game is not None:
            self._v22_state().advance_onboard(3)
        if kind == "ask" and self.game is not None and not self._auto_started_once:
            self._auto_started_once = True
            if ka.find_bridge() is not None:
                self._auto_start()
            else:
                self._set_status("自动玩未启动：没有找到桥接器。")

    # ---- 炼丹炉（第3关）：选料/选火候/后台炼丹/收丹 ----
    def _furnace_sample_path(self):
        for cand in (HERE / "assets" / "sample_liao.txt",
                     HERE / "_internal" / "assets" / "sample_liao.txt",
                     Path(sys.executable).parent / "assets"
                     / "sample_liao.txt",
                     Path(sys.executable).parent / "_internal" / "assets"
                     / "sample_liao.txt"):
            if cand.is_file():
                return cand
        return None

    def _build_furnace_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(8)
        self.furnace_title = QLabel("")
        self.furnace_title.setAlignment(Qt.AlignCenter)
        self.furnace_title.setStyleSheet(
            f"color: {VERMILION}; font-size: 15pt; font-weight: bold;")
        layout.addWidget(self.furnace_title)
        self.furnace_intro = QLabel("")
        self.furnace_intro.setWordWrap(True)
        self.furnace_intro.setAlignment(Qt.AlignCenter)
        self.furnace_intro.setStyleSheet(f"color: {INK_SOFT};")
        layout.addWidget(self.furnace_intro)
        # 选料
        src_row = QHBoxLayout()
        self.furnace_src_label = QLabel("")
        src_row.addWidget(self.furnace_src_label)
        self.furnace_sample_btn = QPushButton("")
        self.furnace_sample_btn.clicked.connect(self._furnace_load_sample)
        src_row.addWidget(self.furnace_sample_btn)
        self.furnace_file_btn = QPushButton("")
        self.furnace_file_btn.clicked.connect(self._furnace_load_file)
        src_row.addWidget(self.furnace_file_btn)
        self.furnace_liao_info = QLabel("")
        self.furnace_liao_info.setStyleSheet(f"color: {INK_SOFT};")
        src_row.addWidget(self.furnace_liao_info, 1)
        layout.addLayout(src_row)
        self.furnace_text = QPlainTextEdit()
        self.furnace_text.setPlaceholderText("")
        self.furnace_text.setMinimumHeight(110)
        layout.addWidget(self.furnace_text, 1)
        self._furnace_source = "粘贴文本"
        # 选火候 + 开头
        fire_row = QHBoxLayout()
        self.furnace_fire_label = QLabel("")
        fire_row.addWidget(self.furnace_fire_label)
        self.furnace_fire_btns = {}
        for key in ("small", "medium", "large"):
            b = QPushButton(ldl.FIRES[key]["label"])
            b.setCheckable(True)
            b.clicked.connect(
                lambda _c=False, k=key: self._furnace_pick_fire(k))
            fire_row.addWidget(b)
            self.furnace_fire_btns[key] = b
        self._furnace_fire = "small"
        self.furnace_fire_btns["small"].setChecked(True)
        self.furnace_prompt_label = QLabel("")
        fire_row.addWidget(self.furnace_prompt_label)
        self.furnace_prompt = QLineEdit()
        self.furnace_prompt.setMaximumWidth(150)
        fire_row.addWidget(self.furnace_prompt)
        fire_row.addStretch(1)
        layout.addLayout(fire_row)
        # 开炉/熄火/进度
        run_row = QHBoxLayout()
        self.furnace_start_btn = QPushButton("")
        self.furnace_start_btn.setObjectName("autoBtn")
        self.furnace_start_btn.clicked.connect(self._furnace_start)
        run_row.addWidget(self.furnace_start_btn)
        self.furnace_stop_btn = QPushButton("")
        self.furnace_stop_btn.setEnabled(False)
        self.furnace_stop_btn.clicked.connect(self._furnace_stop)
        run_row.addWidget(self.furnace_stop_btn)
        self.furnace_bar = QProgressBar()
        self.furnace_bar.setRange(0, 100)
        self.furnace_bar.setValue(0)
        run_row.addWidget(self.furnace_bar, 1)
        layout.addLayout(run_row)
        self.furnace_status = QLabel("")
        self.furnace_status.setWordWrap(True)
        self.furnace_status.setStyleSheet(f"color: {INK_SOFT};")
        layout.addWidget(self.furnace_status)
        self.furnace_curve = LossCurveWidget()
        layout.addWidget(self.furnace_curve)
        # 收丹
        dan_row = QHBoxLayout()
        self.furnace_export_btn = QPushButton("")
        self.furnace_export_btn.setEnabled(False)
        self.furnace_export_btn.clicked.connect(self._furnace_export)
        dan_row.addWidget(self.furnace_export_btn)
        self.furnace_taste_btn = QPushButton("")
        self.furnace_taste_btn.setEnabled(False)
        self.furnace_taste_btn.clicked.connect(self._furnace_taste)
        dan_row.addWidget(self.furnace_taste_btn)
        self.furnace_dan_info = QLabel("")
        self.furnace_dan_info.setStyleSheet(f"color: {INK_SOFT};")
        dan_row.addWidget(self.furnace_dan_info, 1)
        layout.addLayout(dan_row)
        self.furnace_sample_out = QPlainTextEdit()
        self.furnace_sample_out.setReadOnly(True)
        self.furnace_sample_out.setMinimumHeight(70)
        layout.addWidget(self.furnace_sample_out)
        self._furnace_running = False
        self._furnace_stop_flag = False
        self._furnace_queue = []
        self._furnace_result = None
        self._refresh_furnace_lang()
        return page

    def _refresh_furnace_lang(self):
        en = self._lang() == "en"
        t = (lambda zh, en_: en_ if en else zh)
        self.furnace_title.setText(t("炼丹炉 · 第3关",
                                     "The Furnace · Level 3"))
        self.furnace_intro.setText(t(
            "普通人训练太专业，咱们造炉子：喂文字、选火候，"
            "用你自己的电脑炼一个小模型。学的是用词句式的味道，"
            "不是知识问答；料越集中干净，味道越像。",
            "Feed it text, pick a fire, train a small model on your "
            "own computer. It learns the flavour of the writing, "
            "not facts."))
        self.furnace_src_label.setText(t("选料：", "Material:"))
        self.furnace_sample_btn.setText(t("内置样例（论语节选）",
                                          "Built-in sample"))
        self.furnace_file_btn.setText(t("选文本文件…", "Text file…"))
        self.furnace_text.setPlaceholderText(t(
            "或者把要炼的文字直接粘贴到这里（几千字以上，几万字更好）",
            "Or paste your text here (a few thousand characters+)"))
        self.furnace_fire_label.setText(t("火候：", "Fire:"))
        self.furnace_prompt_label.setText(t("样例开头：", "Sample start:"))
        self.furnace_start_btn.setText(t("开炉", "Light the furnace"))
        self.furnace_stop_btn.setText(t("熄火", "Put it out"))
        self.furnace_export_btn.setText(t("收丹：导出丹+丹方+炉子…",
                                           "Export dan + recipe…"))
        self.furnace_taste_btn.setText(t("试吃一口", "Taste it"))

    def _furnace_pick_fire(self, key):
        self._furnace_fire = key
        for k, b in self.furnace_fire_btns.items():
            b.setChecked(k == key)

    def _furnace_set_liao(self, raw, source):
        self.furnace_text.setPlainText(raw)
        self._furnace_source = source
        en = self._lang() == "en"
        self.furnace_liao_info.setText(
            f"{source} · {len(raw):,} chars" if en
            else f"{source} · {len(raw):,} 字")

    def _furnace_load_sample(self):
        path = self._furnace_sample_path()
        if path is None:
            self.furnace_status.setText(
                "内置样例没找到，粘贴或选文件也一样炼。"
                if self._lang() != "en" else
                "Built-in sample not found; paste or pick a file.")
            return
        raw = path.read_text(encoding="utf-8", errors="replace")
        self._furnace_set_liao(raw, "内置样例·论语节选（维基文库公版）")

    def _furnace_load_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选要炼的文本文件", "",
            "文本文件 (*.txt *.md);;所有文件 (*)")
        if not path:
            return
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
        self._furnace_set_liao(raw, Path(path).name)

    def _furnace_start(self):
        if self._furnace_running:
            return
        raw = self.furnace_text.toPlainText()
        en = self._lang() == "en"
        if len(raw.strip()) < 500:
            self.furnace_status.setText(
                "料太少了（不足 500 字）。点内置样例，或粘贴几千字再开炉。"
                if not en else
                "Too little material (<500 chars). Load the sample "
                "or paste a few thousand characters.")
            return
        fire = self._furnace_fire
        total = ldl.FIRES[fire]["steps"]
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_dir = self._save_dir() / "liandan_out" / stamp
        self._furnace_running = True
        self._furnace_stop_flag = False
        self._furnace_queue = []
        self._furnace_result = None
        self.furnace_start_btn.setEnabled(False)
        self.furnace_stop_btn.setEnabled(True)
        self.furnace_export_btn.setEnabled(False)
        self.furnace_taste_btn.setEnabled(False)
        self.furnace_curve.reset(total)
        self.furnace_bar.setRange(0, total)
        self.furnace_bar.setValue(0)
        self.furnace_sample_out.setPlainText("")
        self.furnace_status.setText(
            f"开炉：{ldl.FIRES[fire]['label']}，{total} 步，"
            "后台炼，界面不卡。" if not en else
            f"Firing: {total} steps, training in background.")
        prompt = self.furnace_prompt.text().strip()
        source = self._furnace_source
        queue = self._furnace_queue

        def _prog(step, tot, tr, va, el):
            queue.append((step, tot, tr, va, el))

        def _run():
            try:
                r = ldl.train_furnace(
                    raw, fire=fire, out_dir=str(out_dir), source=source,
                    prompt=prompt, progress=_prog,
                    should_stop=lambda: self._furnace_stop_flag)
                queue.append(("done", r))
            except ldl.FurnaceStopped as e:
                queue.append(("stopped", str(e)))
            except Exception as e:  # noqa: BLE001 - 带回界面人话显示
                queue.append(("err", str(e)))

        threading.Thread(target=_run, daemon=True).start()
        QTimer.singleShot(200, self._furnace_poll)

    def _furnace_stop(self):
        self._furnace_stop_flag = True
        self.furnace_stop_btn.setEnabled(False)

    def _furnace_poll(self):
        en = self._lang() == "en"
        while self._furnace_queue:
            item = self._furnace_queue.pop(0)
            if item[0] in ("done", "stopped", "err"):
                self._furnace_running = False
                self.furnace_start_btn.setEnabled(True)
                self.furnace_stop_btn.setEnabled(False)
                if item[0] == "done":
                    self._furnace_done(item[1])
                elif item[0] == "stopped":
                    self.furnace_status.setText(
                        "熄火了，这一炉没出丹。料还在，改天再炼。"
                        if not en else
                        "Put out. No dan this time; material kept.")
                else:
                    self.furnace_status.setText(
                        f"炼砸了：{item[1]}" if not en
                        else f"Furnace failed: {item[1]}")
                return
            step, tot, tr, va, el = item
            self.furnace_curve.add_point(step, tr, va)
            self.furnace_bar.setValue(step)
            self.furnace_status.setText(
                f"第 {step}/{tot} 步 · 训练 loss {tr:.3f} · "
                f"验证 loss {va:.3f} · 已用 {el:.0f} 秒" if not en else
                f"Step {step}/{tot} · train {tr:.3f} · val {va:.3f} "
                f"· {el:.0f}s")
        if self._furnace_running:
            QTimer.singleShot(200, self._furnace_poll)

    def _furnace_done(self, r):
        en = self._lang() == "en"
        self._furnace_result = r
        self.furnace_bar.setValue(self.furnace_bar.maximum())
        self.furnace_export_btn.setEnabled(True)
        self.furnace_taste_btn.setEnabled(True)
        val_end = r["loss_curve"][-1]["val"] if r["loss_curve"] else 0
        self.furnace_status.setText(
            f"出丹！用时 {r['duration_sec']:.0f} 秒，验证 loss "
            f"{r['val_loss_before']:.3f} → {val_end:.3f}，"
            f"模型 {r['n_params']:,} 参数。" if not en else
            f"Dan out! {r['duration_sec']:.0f}s, val loss "
            f"{r['val_loss_before']:.3f} → {val_end:.3f}.")
        self.furnace_dan_info.setText(
            f"丹在 {r['dan_path']}" if not en
            else f"Dan: {r['dan_path']}")
        self.furnace_sample_out.setPlainText(
            (f"样例（开头「{r['sample_prompt']}」）：\n" if not en
             else f"Sample (start: {r['sample_prompt']}):\n")
            + r["sample"])
        # 炼成一炉 = 第3关过关（首次落字计律，规则代码定）
        st = self._mainline_state()
        if 3 not in st.cleared and st.is_open(3):
            res = st.choose(3, 0)
            if res and res["first"]:
                self._level_result = (
                    f"炼丹成丹，第3关过关。书上落下：{res['chars']}。"
                    if not en else
                    "Furnace done — Level 3 cleared.", 3)
                self._refresh_mainline_page()
                self._refresh_home()

    def _furnace_export(self):
        r = self._furnace_result
        if not r:
            return
        dest = QFileDialog.getExistingDirectory(self, "收丹到哪个文件夹")
        if not dest:
            return
        src_dir = Path(r["dan_path"]).parent
        out = Path(dest) / "liandan_dan"
        out.mkdir(parents=True, exist_ok=True)
        for name in ("dan.npz", "danfang.md", "danfang.json"):
            if (src_dir / name).is_file():
                shutil.copy2(src_dir / name, out / name)
        # 炉子本体一起带走：一键复制粘贴，自己的电脑接着炼
        furnace_src = HERE / "liandanlu.py"
        if furnace_src.is_file():
            shutil.copy2(furnace_src, out / "liandanlu.py")
        self.furnace_status.setText(
            f"收丹完成：丹、丹方、炉子都在 {out}。"
            "换台电脑装了 Python3+numpy 就能接着炼、试吃。"
            if self._lang() != "en" else
            f"Exported to {out} (dan, recipe, furnace).")

    def _furnace_taste(self):
        r = self._furnace_result
        if not r:
            return
        prompt = (self.furnace_prompt.text().strip()
                  or r["sample_prompt"])
        try:
            model, vocab, stoi, _cfg = ldl.load_dan(r["dan_path"])
            text = model.generate(vocab, stoi, prompt, n=200)
        except Exception as e:  # noqa: BLE001
            text = f"试吃失败：{e}"
        self.furnace_sample_out.setPlainText(
            f"试吃（开头「{prompt}」）：\n" + text)


    # ---- 成绩单 ----
    def _build_bench_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(QLabel("成绩单：每次内核自动跑完记一条，只记游戏里实测到的数。"))
        self.bench_text = QPlainTextEdit()
        self.bench_text.setReadOnly(True)
        layout.addWidget(self.bench_text, 1)
        go = QPushButton("去走一程自动跑，成绩单就有第一条")
        go.setObjectName("autoBtn")
        go.clicked.connect(lambda: self._show_play("ask"))
        layout.addWidget(go)
        self._refresh_bench()
        return page

    def _refresh_bench(self):
        if not hasattr(self, "bench_text"):
            return
        all_runs = bm.load_results(
            self._save_dir() / bm.RESULTS_FILE)["runs"]
        runs = bm.auto_runs(all_runs)
        lines = []
        best = bm.best_by_model(runs)
        if best:
            lines.append("各模型最好成绩：")
            for model in sorted(best):
                lines.append(f"  {model}：{bm.format_record_line(best[model])}")
            lines.append("")
        if runs:
            lines.append("历史跑分（新的在前）：")
            for r in reversed(runs):
                lines.append(f"  {bm.format_record_line(r)}")
            lines.append("")
            # 最近两次逐歩并排对照；旧记录没逐歩数据就整列明说，不补造。
            latest = runs[-1]
            previous = runs[-2] if len(runs) > 1 else None
            lines.append("最近两次逐歩对照：")
            lines.append(at.format_trace_comparison(latest, previous))
            lines.append("")
            lines.append("最新一次逐歩明细：")
            lines.append(at.format_trace_table(latest.get("step_trace")))
        else:
            lines.append("还没跑过分：进“问一问”跑一次内核自动玩，跑完就记一条。")
        resident = bm.resident_runs(all_runs)
        if resident:
            lines.append("")
            lines.append("常驻游戏场（三种节奏分开记，迟到单列）：")
            for r in reversed(resident):
                lines.append(f"  {bm.format_resident_line(r)}")
        self.bench_text.setPlainText("\n".join(lines))

    def _run_begin(self):
        """一次自动跑开始：记下起手分和各题型起手数，跑完算增量。"""
        self._run_correct0 = self.game.correct
        self._run_total0 = self.game.total
        self._run_q = {0: [0, 0], 1: [0, 0], 2: [0, 0], 3: [0, 0]}
        self._run_steps = 0
        self._run_trace = []
        self._run_before = None
        self._run_recorded = False

    def _run_tally(self, label, err):
        """内核一步的题型记分：只有问答步才进 Q0-Q3；走动/拾取/对话只算总分。
        分母是实测问到的次数，不凑 3。"""
        qi = None
        for prefix in ("[observe] ", "[stabilize] "):
            if label.startswith(prefix):
                q = label[len(prefix):]
                if q in wsp.QUESTIONS:
                    qi = wsp.QUESTIONS.index(q)
        if label == "[exploit] 问在场人物":
            qi = 1
        self._run_steps += 1
        if qi is not None:
            self._run_q[qi][1] += 1
            if err == 0.0:
                self._run_q[qi][0] += 1

    def _run_finish_record(self):
        """一次自动跑结束：写一条成绩记录（benchmark_results.json）。
        一步都没跑成就什么都不记；同一次跑只记一条。"""
        if getattr(self, "_run_recorded", True) or self.game is None:
            return None
        if self._run_steps == 0:
            self._run_recorded = True
            return None
        self._run_recorded = True
        record = {
            "kind": "auto",
            "provider": self._current_model[0],
            "model": self._current_model_display,
            "model_name": self._current_model[1],
            "time": time.strftime("%Y-%m-%d %H:%M"),
            "steps": self._run_steps,
            "correct": self.game.correct - self._run_correct0,
            "q": {str(k): v for k, v in self._run_q.items()},
        }
        # 逐歩表是新增字段：原有总分/Q0-Q3 口径不变。没采到逐歩
        # （例如测试里手工 tally）就不写这个字段，成绩单页显示
        # 「无逐歩数据」，和旧记录同一种待遇，不补造。
        if self._run_trace:
            record["step_trace"] = list(self._run_trace)
            record["first_deviation_step"] = at.first_deviation(
                self._run_trace)
            record["trace_counts"] = at.trace_counts(self._run_trace)
        bm.append_run(self._save_dir() / bm.RESULTS_FILE, record)
        try:
            anchor = ex.paper_anchor_hash(record["paper"], getattr(self, "_exam_bank", None))
            receipt = ex.record_exam_witness(self._save_dir(), record, anchor_hash=anchor)
            self._last_exam_receipt_hash = receipt.get("receipt_hash", "")
        except Exception:  # noqa: BLE001 - 见证账本写失败不崩界面
            pass
        return record

    def _show_scorecard(self, record):
        """跑完在问一问页展示本次成绩：本次分数 + 该模型之前最好的一次。"""
        runs = bm.auto_runs(
            bm.load_results(self._save_dir() / bm.RESULTS_FILE)["runs"])
        prev = [r for r in runs if r is not record]
        best = bm.best_by_model(prev).get(record["model"])
        msg = f"本次成绩：{bm.format_record_line(record)}"
        if record.get("step_trace"):
            msg += f"\n逐歩：{at.trace_summary(record['step_trace'])}"
        if best is not None:
            msg += f"\n该模型历史最好：{bm.format_record_line(best)}"
        else:
            msg += "\n这是该模型的第一次跑分。"
        self._log(f"成绩单——{msg}")
        QMessageBox.information(self, "成绩单", msg)
        self._refresh_bench()

    # ---- 常驻游戏场：世界按节拍走，同一任务三节奏分别计分 ----
    def _build_resident_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        intro = QLabel(
            f"常驻任务：{ra.TASK_TEXT}。同一任务依次在暂停、半速、常速"
            "三种节奏下各跑一遍，结果分开记、不合并总分；行动超过该"
            "节奏时限记为「迟到」类失败，不并入做错。模型只读状态提"
            "行动，规则与判分由确定性代码决定。常驻世界是独立的一局，"
            "不碰主游戏存档。")
        intro.setWordWrap(True)
        intro.setVisible(False)  # v22 说明折叠：一页一主行动
        self.resident_intro = intro
        how = QPushButton(self._t("how"))
        how.clicked.connect(lambda: intro.setVisible(not intro.isVisible()))
        layout.addWidget(how)
        layout.addWidget(intro)
        # v22 状态卡：大字目标 + 进度条，日志折叠在下
        self.resident_card = QLabel(f"目标：{ra.TASK_TEXT}")
        self.resident_card.setWordWrap(True)
        self.resident_card.setMaximumHeight(90)
        self.resident_card.setStyleSheet(
            f"font-size: 16pt; font-weight: bold; color: {INK};"
            f" background: {CARD}; border: 1px solid {BORDER}; padding: 10px;")
        layout.addWidget(self.resident_card)
        self.resident_progress = QProgressBar()
        self.resident_progress.setRange(0, 9)
        self.resident_progress.setValue(0)
        layout.addWidget(self.resident_progress)
        self.resident_status = QLabel("还没开始。点下面按钮，用当前模型跑三节奏。")
        self.resident_status.setWordWrap(True)
        self.resident_status.setMinimumHeight(40)
        layout.addWidget(self.resident_status)
        self.resident_btn = QPushButton("开始三节奏测评（暂停 / 半速 / 常速）")
        self.resident_btn.setObjectName("autoBtn")
        self.resident_btn.clicked.connect(self._resident_start)
        layout.addWidget(self.resident_btn)
        self.resident_text = QPlainTextEdit()
        self.resident_text.setReadOnly(True)
        self.resident_text.setFont(QFont(FONT_MONO, 10))
        self.resident_text.setPlainText(
            "世界状态会随节拍在这里推进：每回合先显示当前状态，"
            "判定后追加一行结果。")
        self.resident_text.setVisible(False)
        fold = QPushButton(self._t("unfold_log"))
        fold.clicked.connect(lambda: (
            self.resident_text.setVisible(not self.resident_text.isVisible()),
            fold.setText(self._t("fold_log") if self.resident_text.isVisible()
                         else self._t("unfold_log"))))
        layout.addWidget(fold)
        layout.addWidget(self.resident_text, 1)
        return page

    def _resident_start(self):
        if self._resident_busy or self.busy or self.auto_running:
            return
        if self.game is None:
            self._set_status("先回第一页选个模型。")
            return
        game = self.game
        sel = self._current_model
        display = self._current_model_display
        self._resident_busy = True
        self.resident_btn.setEnabled(False)
        self.resident_status.setText("常驻测评进行中：世界在走，模型在想…")
        box = {"lines": [], "status": ""}

        def _callback(session, phase):
            box["status"] = session.status_text()
            if phase == "judged" and session.rows:
                row = session.rows[-1]
                box["lines"].append(
                    f"[{ra.SPEED_LABELS[session.speed]}] 第 {row['turn']} 回合 "
                    f"[{row['category']}] {row['before']} → {row['after']}"
                    f"｜{row['reason']}")

        def _run():
            try:
                box["res"] = ("ok", ra.run_all_speeds(
                    lambda p, m: game.generate_clean(p, m),
                    callback=_callback))
            except Exception as e:  # noqa: BLE001 - 后台异常带回界面
                box["res"] = ("err", str(e))

        threading.Thread(target=_run, daemon=True).start()

        def _poll():
            if box["status"]:
                self.resident_status.setText(box["status"])
            self.resident_progress.setValue(min(9, len(box["lines"])))
            if box["lines"]:
                self.resident_text.setPlainText("\n".join(box["lines"]))
                bar = self.resident_text.verticalScrollBar()
                bar.setValue(bar.maximum())
            if "res" not in box:
                QTimer.singleShot(250, _poll)
                return
            self._resident_done(sel, display, box)

        QTimer.singleShot(250, _poll)

    def _resident_done(self, sel, display, box):
        self._resident_busy = False
        self.resident_btn.setEnabled(True)
        kind, val = box["res"]
        if kind != "ok":
            self.resident_status.setText(self._human(val))
            self._log(f"常驻游戏场：{self._human(val)}")
            return
        record = ra.build_record(
            sel[0] if sel else "?", display, val,
            time.strftime("%Y-%m-%d %H:%M"))
        bm.append_run(self._save_dir() / bm.RESULTS_FILE, record)
        line = bm.format_resident_line(record)
        done = " · ".join(
            f"{ra.SPEED_LABELS[s]}"
            f"{'完成' if record['results'][s]['completed'] else '未完成'}"
            for s in ra.SPEEDS)
        self.resident_status.setText(
            f"测评完成，已记成绩单：{done}；迟到共 {record['late_total']} 次。")
        lines = list(box["lines"]) + ["", line]
        self.resident_text.setPlainText("\n".join(lines))
        self._log(f"常驻游戏场——{line}")
        self.resident_progress.setValue(9)
        done_n = sum(1 for v in record["results"].values() if v["completed"])
        if done_n:
            self._award(f"resident-{record['time']}-{display}",
                        dust=v22mod.RESIDENT_DUST_PER_TEMPO * done_n,
                        note="常驻完成节奏")
        self._refresh_bench()

    # ---- 考场 v1：同一张卷子，人机都考 ----
    def _build_exam_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        self.exam_info = QLabel("")
        self.exam_info.setWordWrap(True)
        self.exam_info.setVisible(False)
        how = QPushButton(self._t("how"))
        how.clicked.connect(
            lambda: self.exam_info.setVisible(not self.exam_info.isVisible()))
        layout.addWidget(how)
        layout.addWidget(self.exam_info)
        self.exam_card = QLabel("目标：同一张卷子，大家一起走完这一程。")
        self.exam_card.setWordWrap(True)
        self.exam_card.setMaximumHeight(90)
        self.exam_card.setStyleSheet(
            f"font-size: 16pt; font-weight: bold; color: {INK};"
            f" background: {CARD}; border: 1px solid {BORDER}; padding: 10px;")
        layout.addWidget(self.exam_card)
        self.exam_bar = QProgressBar()
        self.exam_bar.setRange(0, 100)
        layout.addWidget(self.exam_bar)
        row = QHBoxLayout()
        row.addWidget(QLabel("卷子"))
        self.exam_paper_combo = QComboBox()
        for paper in ex.PAPERS:
            self.exam_paper_combo.addItem(paper, paper)
        self.exam_paper_combo.setCurrentIndex(
            list(ex.PAPERS).index(self._exam_paper))
        self.exam_paper_combo.currentIndexChanged.connect(
            self._exam_paper_changed)
        row.addWidget(self.exam_paper_combo)
        self.exam_model_btn = QPushButton("开始测评（模型）")
        self.exam_model_btn.clicked.connect(self._exam_start_model)
        row.addWidget(self.exam_model_btn)
        # 内核槽位兜底开关：默认关=模型考场模式（测模型本身）；
        # 开=系统模式（Q0-Q3 纯读状态内核答，成绩单标注系统分）。
        self.exam_slot_cb = QCheckBox("系统模式（内核槽位兜底）")
        self.exam_slot_cb.setChecked(False)
        self.exam_slot_cb.setToolTip(
            "关：模型考场模式，测模型本身。开：系统模式，地点/人物/"
            "物品/昼夜由内核读状态槽位答，因果/工具/抗编造仍交模型；"
            "成绩单标注口径，系统分不冒充模型分。")
        row.addWidget(self.exam_slot_cb)
        self.exam_kernel_btn = QPushButton("开始测评（模型 + Omega 内核）")
        self.exam_kernel_btn.clicked.connect(self._exam_start_kernel_model)
        row.addWidget(self.exam_kernel_btn)
        self.exam_quad_btn = QPushButton("一键四方同考")
        self.exam_quad_btn.clicked.connect(self._exam_start_quad)
        row.addWidget(self.exam_quad_btn)
        self.exam_human_btn = QPushButton("人来考")
        self.exam_human_btn.clicked.connect(self._exam_start_human)
        row.addWidget(self.exam_human_btn)
        self.exam_progress = QLabel("")
        self.exam_progress.setStyleSheet(f"color: {INK_SOFT};")
        row.addWidget(self.exam_progress, 1)
        layout.addLayout(row)
        self.exam_result = QLabel("")
        self.exam_result.setWordWrap(True)
        layout.addWidget(self.exam_result)
        self.exam_question = QLabel("")
        self.exam_question.setWordWrap(True)
        self.exam_question.setStyleSheet(
            f"border: 1px solid {BORDER}; padding: 6px;")
        layout.addWidget(self.exam_question)
        grid = QGridLayout()
        self._exam_option_buttons = []
        for i in range(4):
            b = QPushButton("")
            b.setVisible(False)
            b.clicked.connect(lambda _c=False, idx=i:
                              self._exam_human_answer(
                                  self._exam_option_buttons[idx].text()))
            grid.addWidget(b, i // 2, i % 2)
            self._exam_option_buttons.append(b)
        layout.addLayout(grid)
        srow2 = QHBoxLayout()
        srow2.addWidget(QLabel("同行见证（同一张卷子，最新的一次）："))
        self.share_card_btn = QPushButton(self._t("save_share"))
        self.share_card_btn.setEnabled(False)
        self.share_card_btn.clicked.connect(self._save_share_card)
        srow2.addWidget(self.share_card_btn)
        fold = QPushButton(self._t("fold_log"))
        srow2.addWidget(fold)
        layout.addLayout(srow2)
        self.exam_cmp_text = QPlainTextEdit()
        fold.clicked.connect(lambda: (
            self.exam_cmp_text.setVisible(not self.exam_cmp_text.isVisible()),
            fold.setText(self._t("fold_log") if self.exam_cmp_text.isVisible()
                         else self._t("unfold_log"))))
        self.exam_cmp_text.setReadOnly(True)
        layout.addWidget(self.exam_cmp_text, 1)
        # 空白经页：见证说清 95%，最后一行留给走过的人自己写。
        srow = QHBoxLayout()
        self.scripture_edit = QLineEdit()
        self.scripture_edit.setPlaceholderText(
            "空白经页：那 5% 的神秘，写一句留在这里…")
        self.scripture_edit.returnPressed.connect(self._scripture_write)
        srow.addWidget(self.scripture_edit, 1)
        self.scripture_btn = QPushButton("写下")
        self.scripture_btn.clicked.connect(self._scripture_write)
        srow.addWidget(self.scripture_btn)
        layout.addLayout(srow)
        self._exam_info_refresh()
        return page

    def _exam_info_refresh(self):
        self.exam_info.setText(
            f"卷子 {ex.PAPER_LABELS[self._exam_paper]}答对才出变体，"
            "两道都对才算过；变体只改一个字段。")

    def _exam_paper_changed(self, _idx):
        if self._exam_busy:
            return
        self._exam_paper = self.exam_paper_combo.currentData()
        self._exam_bank = None
        self._exam_info_refresh()
        self._refresh_exam()

    def _exam_bank_load(self):
        """卷子按 paper 各读一次缓存；读不到或不合法就 plain 报错，
        考场停在原地。"""
        paper = self._exam_paper
        if paper in self._exam_banks:
            self._exam_bank = self._exam_banks[paper]
            return self._exam_bank
        try:
            bank = ex.load_bank(paper=paper)
        except Exception as e:  # noqa: BLE001 - 题库坏了不能崩游戏
            self._exam_bank = None
            self.exam_info.setText("题库打不开，考场先歇着。更新版本或重新下载完整包再试。")
            self.exam_info.setVisible(True)
            return None
        self._exam_banks[paper] = bank
        self._exam_bank = bank
        return bank

    def _exam_start_model(self):
        """模型考卷子：当前选中的提供方逐题生成作答，后台跑，界面不卡。
        跑的是捕获的 game（中途换模型不影响这张卷子）。"""
        if self._exam_busy or self._resident_busy:
            return
        if self.game is None:
            self._set_status("先回第一页选个模型。")
            return
        bank = self._exam_bank_load()
        if bank is None:
            return
        game = self.game
        sel = self._current_model
        display = self._current_model_display
        slot_fb = self.exam_slot_cb.isChecked()  # 系统模式开关，跑前定格
        self._exam_busy = True
        self._exam_mode = "system" if slot_fb else "model"
        self._exam_prog = {"done": 0, "total": len(bank)}
        self.exam_model_btn.setEnabled(False)
        self.exam_kernel_btn.setEnabled(False)
        self.exam_quad_btn.setEnabled(False)
        self.exam_human_btn.setEnabled(False)
        self.exam_paper_combo.setEnabled(False)
        for b in self._exam_option_buttons:
            b.setVisible(False)
        self.exam_result.setText("")
        self.exam_question.setText("模型在读卷子…")
        box = {}

        def _run():
            try:
                box["res"] = ("ok", ex.run_paper(
                    lambda p, m: game.generate_clean(p, m), bank,
                    on_progress=lambda d, t: self._exam_prog.update(
                        done=d, total=t),
                    slot_fallback=slot_fb))
            except Exception as e:  # noqa: BLE001 - 后台异常带回界面
                box["res"] = ("err", str(e))

        threading.Thread(target=_run, daemon=True).start()

        def _poll():
            done = self._exam_prog["done"]
            total = self._exam_prog["total"]
            self.exam_progress.setText(f"模型在考：第 {done}/{total} 道")
            self.exam_bar.setValue(int(done * 100 / max(1, total)))
            if done < total:
                q = bank[done]
                self.exam_question.setText(
                    ex.prompt_of(q) + f"\n（{q['id']} · {q['type']}）")
            if "res" not in box:
                QTimer.singleShot(300, _poll)
                return
            self._exam_model_done(sel, display, *box["res"])

        QTimer.singleShot(300, _poll)

    def _exam_model_done(self, sel, display, kind, val):
        self._exam_busy = False
        self._exam_mode = None
        self.exam_model_btn.setEnabled(True)
        self.exam_kernel_btn.setEnabled(True)
        self.exam_quad_btn.setEnabled(True)
        self.exam_human_btn.setEnabled(True)
        self.exam_paper_combo.setEnabled(True)
        self.exam_progress.setText("")
        if kind != "ok":
            self.exam_result.setText(self._human(val))
            self._log(f"考场：{self._human(val)}")
            return
        record = self._exam_save_record(sel, display, val)
        self._witness_done(f"模型 {display}", val,
                           f"exam-{record['time']}-{display}")
        self.exam_result.setText(ex.journey_story(val, f"模型 {display}")
            + "\n成绩单：" + ex.professional_lines(val))
        self.exam_question.setText("这一程走完了，见证在上面，大家的故事在下面。")
        self._log(f"考场——模型 {display}：{ex.score_lines(val)}")
        self._refresh_exam()

    def _exam_start_kernel_model(self):
        """模型 + Omega 内核闭环考卷子：前置事实安检 + 违规打回重答 + 审计账本。"""
        if self._exam_busy or self._resident_busy:
            return
        if not keg.kernel_available():
            self.exam_result.setText(
                "这一栏需要 Omega 内核，这包里没带上（打包漏了，"
                "不是你的问题）。其他栏照常玩，下一版会带上。"
            )
            return
        if self.game is None:
            self._set_status("先回第一页选个模型。")
            return
        bank = self._exam_bank_load()
        if bank is None:
            return
        game = self.game
        sel = self._current_model
        display = self._current_model_display
        state_dir = self._save_dir() / "exam_kernel_runtime"
        self._exam_busy = True
        self._exam_mode = "kernel_model"
        self._exam_prog = {"done": 0, "total": len(bank)}
        self.exam_model_btn.setEnabled(False)
        self.exam_kernel_btn.setEnabled(False)
        self.exam_quad_btn.setEnabled(False)
        self.exam_human_btn.setEnabled(False)
        self.exam_paper_combo.setEnabled(False)
        for b in self._exam_option_buttons:
            b.setVisible(False)
        self.exam_result.setText("")
        self.exam_question.setText("模型 + Omega 内核在读卷子…")
        box = {}

        def _run():
            try:
                box["res"] = ("ok", keg.run_guarded_paper(
                    lambda p, m: game.generate_clean(p, m), bank,
                    on_progress=lambda d, t: self._exam_prog.update(
                        done=d, total=t),
                    state_dir=state_dir))
            except Exception as e:  # noqa: BLE001 - 后台异常带回界面
                box["res"] = ("err", str(e))

        threading.Thread(target=_run, daemon=True).start()

        def _poll():
            done = self._exam_prog["done"]
            total = self._exam_prog["total"]
            self.exam_progress.setText(f"内核护栏在考：第 {done}/{total} 道")
            self.exam_bar.setValue(int(done * 100 / max(1, total)))
            if done < total:
                q = bank[done]
                self.exam_question.setText(
                    ex.prompt_of(q) + f"\n（{q['id']} · {q['type']}）")
            if "res" not in box:
                QTimer.singleShot(300, _poll)
                return
            self._exam_kernel_done(sel, display, *box["res"])

        QTimer.singleShot(300, _poll)

    def _exam_kernel_done(self, sel, display, kind, val):
        self._exam_busy = False
        self._exam_mode = None
        self.exam_model_btn.setEnabled(True)
        self.exam_kernel_btn.setEnabled(True)
        self.exam_quad_btn.setEnabled(True)
        self.exam_human_btn.setEnabled(True)
        self.exam_paper_combo.setEnabled(True)
        self.exam_progress.setText("")
        if kind != "ok":
            self.exam_result.setText(self._human(val))
            self._log(f"考场内核：{self._human(val)}")
            return
        _rec = self._exam_save_record(sel, display, val, kernel_guard=True)
        self._witness_done(f"模型 + Omega 内核 {display}", val,
                           f"exam-kernel-{_rec['time']}-{display}")
        ks = val.get("kernel_stats") or {}
        extra = (f"（内核拦截 {ks.get('intercepted', 0)} 次，"
                 f"救回 {ks.get('recovered', 0)} 道，"
                 f"审计 {ks.get('audit_events', 0)} 条）")
        self.exam_result.setText(
            ex.journey_story(val, f"模型 + Omega 内核 {display}") + extra)
        self.exam_question.setText("内核护栏卷子跑完了，三方对照在下面。")
        self._log(f"考场——模型+Omega内核 {display}：{ex.score_lines(val)} {extra}")
        self._refresh_exam()

    def _exam_build_game_for(self, sel):
        """按 (kind, val) 构造独立的 Game 实例，供四方同考并发使用。"""
        kind, val = sel
        if kind == "openai":
            cfg = load_openai_config(self._save_dir())
            api_key = load_openai_key(self._save_dir())
            if not api_key:
                raise RuntimeError("云端 Key 未配置")
            provider = ocp.OpenAICompatProvider(
                val, base_url=cfg.get("base_url") or ocp.DEFAULT_BASE_URL,
                api_key=api_key)
            return Game(None, data_dir=self.data_dir, provider=provider), provider.display_name
        if kind == "ollama":
            provider = op.OllamaProvider(val)
            return Game(None, data_dir=self.data_dir, provider=provider), provider.display_name
        g = Game(val, data_dir=self.data_dir)
        return g, f"{Path(val).name}（{g.step} 步）"

    def _exam_collect_quad_targets(self):
        """收集四方同考的候选：(slot, title, sel_or_None, use_kernel)。"""
        cur = self._current_model
        # 1) 本地 Ollama
        ollama_name = cur[1] if cur and cur[0] == "ollama" else (
            next(iter(self.ollama_cards), None) if getattr(self, "ollama_cards", None) else None
        )
        ollama_sel = ("ollama", ollama_name) if ollama_name else None
        # 2) 云端模型
        cfg = load_openai_config(self._save_dir())
        has_key = bool(load_openai_key(self._save_dir()))
        openai_name = cur[1] if cur and cur[0] == "openai" else (cfg.get("model") or "")
        openai_sel = ("openai", openai_name) if (openai_name and has_key) else None
        # 3) 我自己的模型 (.npz)
        npz_path = cur[1] if cur and cur[0] == "npz" else (
            next(iter(self.model_cards), None) if getattr(self, "model_cards", None) else None
        )
        npz_sel = ("npz", npz_path) if npz_path else None
        # 4) 模型 + Omega 内核（优先 Ollama，其次自带 .npz，再次当前选中）
        kernel_sel = ollama_sel or npz_sel or cur

        return [
            ("ollama", "本地 Ollama", ollama_sel, False),
            ("kernel", "模型 + Omega 内核", kernel_sel, True),
            ("openai", "云端大模型", openai_sel, False),
            ("npz", "我自己的模型 (.npz)", npz_sel, False),
        ]

    def _exam_start_quad(self):
        """一键四方同考：同时启动本地、内核护栏、云端、自有模型，并发出 4 方成绩。"""
        if self._exam_busy or self._resident_busy:
            return
        bank = self._exam_bank_load()
        if bank is None:
            return
        targets = self._exam_collect_quad_targets()
        self._exam_busy = True
        self._exam_mode = "quad"
        self._exam_quad_prog = {t[0]: f"{t[1]}：排队中" for t in targets}
        self.exam_model_btn.setEnabled(False)
        self.exam_kernel_btn.setEnabled(False)
        self.exam_quad_btn.setEnabled(False)
        self.exam_human_btn.setEnabled(False)
        self.exam_paper_combo.setEnabled(False)
        for b in self._exam_option_buttons:
            b.setVisible(False)
        self.exam_result.setText("")
        self.exam_question.setText("一键四方同考启动中：本地 / 内核 / 云端 / 自有模型并发答题…")
        box = {}
        save_dir = self._save_dir()
        ollama_lock = threading.Lock()

        def _run_one(slot, title, sel, use_kernel):
            if sel is None:
                self._exam_quad_prog[slot] = f"{title}：未配置"
                return slot, title, sel, use_kernel, "skip", "未检测到可用模型/Key"
            if use_kernel and not keg.kernel_available():
                self._exam_quad_prog[slot] = f"{title}：缺少内核包"
                return slot, title, sel, use_kernel, "err", "内核没带上（打包漏了），这一栏先跳过"
            try:
                g, disp = self._exam_build_game_for(sel)
                def _on_prog(d, tot):
                    self._exam_quad_prog[slot] = f"{title}：{d}/{tot}"
                def _exec_paper():
                    if use_kernel:
                        return keg.run_guarded_paper(
                            lambda pr, mx, _g=g: _g.generate_clean(pr, mx),
                            bank,
                            on_progress=_on_prog,
                            state_dir=save_dir / "exam_kernel_runtime",
                        )
                    return ex.run_paper(
                        lambda pr, mx, _g=g: _g.generate_clean(pr, mx),
                        bank,
                        on_progress=_on_prog,
                    )
                if sel[0] == "ollama":
                    self._exam_quad_prog[slot] = f"{title}：排队等本地 Ollama"
                    with ollama_lock:
                        res = _exec_paper()
                else:
                    res = _exec_paper()
                self._exam_quad_prog[slot] = f"{title}：完成 {res['correct']}/{res['total']}"
                return slot, title, sel, use_kernel, "ok", (disp, res)
            except Exception as e:  # noqa: BLE001 - 单方失败不拖垮其余三方
                self._exam_quad_prog[slot] = f"{title}：出错"
                return slot, title, sel, use_kernel, "err", str(e)

        def _run_all():
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(_run_one, *t) for t in targets]
                box["results"] = [f.result() for f in futs]

        threading.Thread(target=_run_all, daemon=True).start()

        def _poll():
            status_line = " ｜ ".join(self._exam_quad_prog[t[0]] for t in targets)
            self.exam_progress.setText(status_line)
            if "results" not in box:
                QTimer.singleShot(350, _poll)
                return
            self._exam_quad_done(box["results"])

        QTimer.singleShot(350, _poll)

    def _exam_quad_done(self, results):
        self._exam_busy = False
        self._exam_mode = None
        self.exam_model_btn.setEnabled(True)
        self.exam_kernel_btn.setEnabled(True)
        self.exam_quad_btn.setEnabled(True)
        self.exam_human_btn.setEnabled(True)
        self.exam_paper_combo.setEnabled(True)
        self.exam_progress.setText("")
        summary = []
        self._exam_quad_errors = {}
        for slot, title, sel, use_kernel, kind, payload in results:
            if kind == "ok":
                disp, val = payload
                _r = self._exam_save_record(sel, disp, val, kernel_guard=use_kernel, slot=slot)
                self._last_witness = (f"{title} {disp}", ex.journey_values(val))
                summary.append(f"{title} 完美通关")
            else:
                self._exam_quad_errors[slot] = payload
                summary.append(f"{title}（{self._human(payload)}）")
        if self._last_witness:
            self.share_card_btn.setEnabled(True)
            self._award(f"exam-quad-{time.strftime('%Y-%m-%d %H:%M')}",
                        dust=v22mod.EXAM_DUST, note="四方同考")
        self.exam_result.setText("四方同行完成：" + " ｜ ".join(summary))
        self.exam_question.setText("大家的故事已写入下方见证区。")
        self._log("考场一键四方同考：" + " ｜ ".join(summary))
        self._refresh_exam()

    def _exam_save_record(self, sel, display, result, kernel_guard=False, slot=None):
        """一张卷子的成绩写进 benchmark_results.json（和自动跑同文件，
        kind 区分：exam 是卷子，auto 是 12 步循环）。"""
        if slot is None and sel:
            slot = "kernel" if kernel_guard else sel[0]
        record = {
            "kind": "exam",
            "paper": result.get("paper", self._exam_paper),
            "provider": sel[0] if sel else "?",
            "model": display,
            "model_name": sel[1] if sel else "?",
            "time": time.strftime("%Y-%m-%d %H:%M"),
            "steps": result["total"],
            "correct": result["correct"],
            "q": {str(k): v for k, v in result["q"].items()},
            "invalid": result.get("invalid", 0),
            "dimensions": ex.dimension_scores(result),
            "slot": slot,
            # 口径：系统模式（兜底开）/模型考场模式（兜底关），
            # 人来考/旧路径为 None，不混分。
            "slot_fallback": result.get("slot_fallback"),
            "mode": result.get("mode"),
            "kernel_guard": bool(kernel_guard),
            "kernel_stats": result.get("kernel_stats"),
            # 每题明细：事后能查哪题错（旧记录没有这个字段，
            # 读取处都用 .get，成绩单页不崩）。答案截断 200 字。
            "details": [
                {"id": d.get("id"), "type": d.get("type"),
                 "route": d.get("route"),
                 "ok": bool(d.get("ok")),
                 "invalid": bool(d.get("invalid")),
                 "orig_ok": d.get("orig_ok"),
                 "var_ok": d.get("var_ok"),
                 "orig": (d.get("orig") or "")[:200],
                 "var": (d.get("var") or "")[:200] if d.get("var")
                        else None}
                for d in result.get("details") or []],
        }
        bm.append_run(self._save_dir() / bm.RESULTS_FILE, record)
        return record

    def _exam_start_human(self):
        """人来考：点选作答。变体规则和模型一样——原题点对了才出变体，
        两道都对才算过；人机对照才可比。"""
        if self._exam_busy:
            return
        bank = self._exam_bank_load()
        if bank is None:
            return
        self._exam_busy = True
        self._exam_mode = "human"
        self._exam_idx = 0
        self._exam_variant = False
        self._exam_current = bank[0]
        self._exam_results = []
        self.exam_model_btn.setEnabled(False)
        self.exam_kernel_btn.setEnabled(False)
        self.exam_quad_btn.setEnabled(False)
        self.exam_human_btn.setEnabled(False)
        self.exam_paper_combo.setEnabled(False)
        self.exam_result.setText("")
        self._exam_show_human_question()

    def _exam_show_human_question(self):
        q = self._exam_current
        tag = " · 变体（只改了一个地方）" if self._exam_variant else ""
        self.exam_question.setText(
            ex.prompt_of(q) + f"\n（{q['id']} · {q['type']}{tag}）")
        self.exam_bar.setValue(int((self._exam_idx + 1) * 100
                                   / max(1, len(self._exam_bank))))
        self.exam_progress.setText(
            f"人来考：第 {self._exam_idx + 1}/{len(self._exam_bank)} 道"
            + (" · 变体" if self._exam_variant else ""))
        opts = ex.options_for(q)
        for b, text in zip(self._exam_option_buttons, opts):
            b.setText(text)
            b.setVisible(True)
            b.setEnabled(True)

    def _exam_human_answer(self, opt):
        if self._exam_mode != "human" or self._exam_current is None:
            return
        bank = self._exam_bank
        q = self._exam_current
        if opt == q["answer"] and not self._exam_variant:
            # 原题点对了，出变体；变体也对了才算过。
            self._exam_human_orig = opt
            self._exam_current = ex.apply_variant(bank[self._exam_idx])
            self._exam_variant = True
            self._exam_show_human_question()
            return
        passed = opt == q["answer"]  # 变体对了才算过
        invalid = self._exam_variant and not passed
        self._exam_results.append(
            {"id": bank[self._exam_idx]["id"],
             "type": bank[self._exam_idx]["type"],
             "ok": passed, "invalid": invalid,
             "orig_ok": passed or invalid,
             "var_ok": (passed if self._exam_variant else None),
             "orig": getattr(self, "_exam_human_orig", opt)
                     if self._exam_variant else opt,
             "var": opt if self._exam_variant else None})
        self._exam_human_orig = None
        self._exam_idx += 1
        self._exam_variant = False
        if self._exam_idx >= len(bank):
            self._exam_human_finish()
            return
        self._exam_current = bank[self._exam_idx]
        self._exam_show_human_question()

    def _exam_human_finish(self):
        bank = self._exam_bank
        q = {}
        for question in bank:
            q.setdefault(str(ex.ALL_TYPES.index(question["type"])),
                         [0, 0])[1] += 1
        correct = 0
        invalid = 0
        for r in self._exam_results:
            qi = str(ex.ALL_TYPES.index(r["type"]))
            if r["ok"]:
                correct += 1
                q[qi][0] += 1
            if r["invalid"]:
                invalid += 1
        result = {"paper": self._exam_paper, "total": len(bank),
                  "correct": correct, "invalid": invalid, "q": q,
                  "details": list(self._exam_results)}
        _rec = self._exam_save_record(("human", "人"), "人", result)
        self._witness_done("人", result, f"exam-human-{_rec['time']}")
        self._exam_busy = False
        self._exam_mode = None
        self._exam_current = None
        self.exam_model_btn.setEnabled(True)
        self.exam_kernel_btn.setEnabled(True)
        self.exam_quad_btn.setEnabled(True)
        self.exam_human_btn.setEnabled(True)
        self.exam_paper_combo.setEnabled(True)
        self.exam_progress.setText("")
        for b in self._exam_option_buttons:
            b.setVisible(False)
        self.exam_result.setText(ex.journey_story(result, "人")
            + "\n成绩单：" + ex.professional_lines(result))
        self.exam_question.setText("你走完了这一程，见证在上面，大家的故事在下面。")
        self._log(f"考场——人：{ex.score_lines(result)}")
        self._refresh_exam()

    def _save_share_card(self):
        """见证五值分享卡：画成 PNG 保存，可发朋友圈。"""
        if not self._last_witness:
            self._set_status("先考完一张卷子，见证卡就有了。")
            return
        name, values = self._last_witness
        path, _ = QFileDialog.getSaveFileName(
            self, self._t("save_share"), "omega-witness.png",
            "PNG (*.png)")
        if not path:
            return
        from PySide6.QtGui import QImage
        img = QImage(720, 960, QImage.Format_RGB32)
        img.fill(QColor(PAPER))
        painter = QPainter(img)
        painter.setPen(QColor(VERMILION))
        painter.setFont(QFont(FONT_UI, 28, QFont.Bold))
        painter.drawText(60, 110, "Omega 小世界")
        painter.setPen(QColor(INK))
        y = 210
        for i, line in enumerate(
                v22mod.share_card_lines(name, values, self._lang())):
            painter.setFont(QFont(FONT_UI, 30 if i == 0 else 24,
                                  QFont.Bold if i < 2 else QFont.Normal))
            painter.drawText(60, y, line)
            y += 78
        # 五值条
        for k in ("专注", "智慧", "机灵", "诚实", "幸运"):
            if k in values:
                painter.setBrush(QBrush(QColor(VERMILION)))
                painter.setPen(QColor(VERMILION))
                painter.drawRect(60, y, int(values[k]) * 12, 18)
                y += 42
        painter.end()
        if img.save(path):
            self._set_status(f"见证卡已保存：{path}")
        else:
            self._set_status("没保存成，换个位置再试。")

    def _witness_done(self, name, result, award_id):
        self._last_witness = (name, ex.journey_values(result))
        if hasattr(self, "share_card_btn"):
            self.share_card_btn.setEnabled(True)
        self.exam_bar.setValue(100)
        self._award(award_id, dust=v22mod.EXAM_DUST, note="考场见证")

    def _refresh_exam(self):
        """人机对照：同一张卷子，模型最新一次和人最新一次并排。"""
        if not hasattr(self, "exam_cmp_text"):
            return
        self._exam_bank_load()
        runs = bm.exam_runs(
            bm.load_results(self._save_dir() / bm.RESULTS_FILE)["runs"])
        runs = [r for r in runs if r.get("paper") == self._exam_paper]
        human_runs = [r for r in runs if r.get("provider") == "human"]
        def _slot_of(r):
            if r.get("slot"):
                return r["slot"]
            if r.get("kernel_guard"):
                return "kernel"
            prov = (r.get("provider") or "").lower()
            if prov in ("ollama", "openai", "npz"):
                return prov
            return "npz" if str(r.get("model", "")).endswith(".npz") else "other"

        slot_runs = {}
        for r in runs:
            if r.get("provider") != "human":
                slot_runs[_slot_of(r)] = r
        lines = [f"同行见证（卷子 {self._exam_paper}，最新的一次）："]

        def _line(label, r):
            # 呈现层不打分：五值+神秘的旅程见证。真分/分项仍在
            # 成绩单记录里（工程数据），这里只讲怎么通关的。
            return (f"  {ex.journey_story(r, label)}"
                    f"（{r.get('time', '?')}）\n"
                    f"    成绩单：{ex.professional_lines(r)}")

        errs = getattr(self, "_exam_quad_errors", {}) or {}
        for slot_key, slot_label in (
            ("ollama", "本地 Ollama"),
            ("kernel", "模型 + Omega 内核"),
            ("openai", "云端大模型"),
            ("npz", "我自己的模型"),
        ):
            r = slot_runs.get(slot_key)
            if r:
                s = _line(f"{slot_label} {r.get('model', '?')}", r)
                ks = r.get("kernel_stats") or {}
                if slot_key == "kernel" and ks:
                    s += (f"｜拦截 {ks.get('intercepted', 0)} 次，"
                          f"救回 {ks.get('recovered', 0)} 道，"
                          f"审计 {ks.get('audit_events', 0)} 条")
                lines.append(s)
            elif slot_key in errs:
                lines.append(f"  {slot_label}：{self._human(errs[slot_key])}")
            else:
                lines.append(f"  {slot_label}：还没考过这张卷子。")
        if human_runs:
            lines.append(_line("人", human_runs[-1]))
        else:
            lines.append("  人还没考过这张卷子：点“人来考”。")
        entries = ex.load_scripture(self._save_dir())
        _st = self._mainline_state()
        _head = (f"【{ml.era_of(_st.current_level())}纪元 · 第{_st.current_level()}关"
                 f"「{ml.level_title(_st.current_level())}」"
                 + (f" · {_st.display_name()}" if _st.player_name else "") + "】")
        if entries:
            lines.append("经页留白（走过的人写下的）：")
            for e in entries[-12:]:
                lines.append(f"  · {e['line']}（{e.get('time', '?')}）")
        self.exam_cmp_text.setPlainText("\n".join(lines))

    def _scripture_write(self):
        """往空白经页写一句：写入哈希链见证账本，见证区立刻能看见。"""
        line = self.scripture_edit.text().strip()
        if not line:
            return
        actor = "人"
        if hasattr(self, "game") and hasattr(self.game, "me"):
            actor = f"{self.game.me.subject}/{self.game.me.persona}"
        anchor = ex.paper_anchor_hash(self._exam_paper, getattr(self, "_exam_bank", None))
        ref_hash = getattr(self, "_last_exam_receipt_hash", "")
        ex.append_scripture(
            self._save_dir(),
            line,
            actor=actor,
            paper=self._exam_paper,
            anchor_hash=anchor,
            ref_hash=ref_hash,
        )
        self.scripture_edit.clear()
        self._log(f"空白经页写下：{line}")
        self._refresh_exam()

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

    def _build_album_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        head = QHBoxLayout()
        self.album_count_label = QLabel("卡册 · 已遇见 0 张 · 尘 0")
        head.addWidget(self.album_count_label)
        head.addStretch(1)
        self.pack_btn = QPushButton("开包（0 包）")
        self.pack_btn.setObjectName("autoBtn")
        self.pack_btn.clicked.connect(self._open_pack)
        head.addWidget(self.pack_btn)
        self.dust_btn = QPushButton(f"{self._t('buy_pack_dust')}"
                                    f"（{v22mod.PACK_COST_DUST}尘）")
        self.dust_btn.clicked.connect(self._buy_pack_dust)
        head.addWidget(self.dust_btn)
        layout.addLayout(head)
        self.album_bar = QProgressBar()
        self.album_bar.setRange(0, len(gz.CARDS))
        layout.addWidget(self.album_bar)
        self.album_hint = QLabel("还没遇见卡：开一包，路上的人就来了。"
                                 "尘不够就去考场/常驻得尘。")
        self.album_hint.setStyleSheet(f"color: {INK_SOFT};")
        layout.addWidget(self.album_hint)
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
                lab = QLabel(f"？\n未遇见\n{kind}")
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
        return page

    def _build_video_page(self):
        # v34: 两种生成方式分开标注，绝不混名。云端=Cosmos3-Nano
        # text2video 真模型生成（用本机存的 Key）；本地=模板渲染，
        # 与当前加载的问答模型无关。失败不静默降级冒充。
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        mrow = QHBoxLayout()
        mrow.addWidget(QLabel("生成方式："))
        self.video_mode_combo = QComboBox()
        self.video_mode_combo.addItem(
            "云端模型生成 · NVIDIA Cosmos3-Nano（text2video）", "cloud")
        self.video_mode_combo.addItem(
            "本地模板渲染 · 无模型（水墨字幕片）", "local")
        self.video_mode_combo.currentIndexChanged.connect(
            self._video_mode_changed)
        mrow.addWidget(self.video_mode_combo)
        mrow.addStretch(1)
        layout.addLayout(mrow)
        self.video_source_label = QLabel()
        self.video_source_label.setWordWrap(True)
        layout.addWidget(self.video_source_label)
        row = QHBoxLayout()
        row.addWidget(QLabel("提示词："))
        self.video_edit = QLineEdit()
        self.video_edit.setFixedWidth(320)
        row.addWidget(self.video_edit)
        self.video_btn = QPushButton("生成视频")
        self.video_btn.clicked.connect(self._video_generate)
        row.addWidget(self.video_btn)
        self.video_status_label = QLabel()
        self.video_status_label.setWordWrap(True)
        row.addWidget(self.video_status_label, 1)
        layout.addLayout(row)
        erow = QHBoxLayout()
        erow.addWidget(QLabel("示例："))
        self.video_example_btns = []
        for _i in range(5):
            _b = QPushButton()
            _b.clicked.connect(
                lambda _=False, b=_b: self.video_edit.setText(b.text()))
            erow.addWidget(_b)
            self.video_example_btns.append(_b)
        erow.addStretch(1)
        layout.addLayout(erow)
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
        self._video_mode_changed()
        return page

    def _video_mode(self):
        combo = getattr(self, "video_mode_combo", None)
        return combo.currentData() if combo is not None else "local"

    def _video_mode_changed(self, *_):
        if not hasattr(self, "video_source_label"):
            return
        if self._video_mode() == "cloud":
            self.video_source_label.setText(
                "来源：云端模型 NVIDIA Cosmos3-Nano 真生成"
                "（model_mode=text2video，121 帧 ≈5 秒）。"
                "用你在本机存的云端 Key 发请求，Key 不外传；"
                "生成要等一会儿。失败会原样报错，不会偷偷改成本地渲染。")
            examples = cvmod.PROMPT_EXAMPLES + [
                "沙僧在流沙河夜晚打斗，月光下浪花飞溅，水墨风格"]
            self.video_status_label.setText(
                "写清主体+地点+动作+镜头+风格，一句说清。")
        else:
            self.video_source_label.setText(
                "来源：本地模板渲染（认出人物/地点/动作后用水墨字幕"
                "拼成 5 秒片），不是任何模型生成的，"
                "与底部显示的问答模型无关。不用联网、不用 Key。")
            examples = ["孙悟空在花果山练功", "唐僧在取经路赶路",
                        "观音在南海讲经", "猪八戒在高老庄休息",
                        "沙僧在流沙河夜晚打斗"]
            self.video_status_label.setText(
                "写清人物+地点+动作，比如“孙悟空在花果山练功”。")
        for btn, ex in zip(self.video_example_btns, examples):
            btn.setText(ex)

    def _build_lessons_page(self):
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
            return page
            return
        # v22: 不再 import track_viewer（它顶层 import tkinter，打包版
        # 没带就整页报废）。课程清单/进度纯 JSON 本地读写。
        try:
            self.lesson_manifest = json.loads(
                (self.lesson_dir / "lessons.json").read_text(encoding="utf-8"))
            self.lessons = self.lesson_manifest["lessons"]
            self.lesson_progress_path = self.lesson_dir / "progress.json"
            try:
                self.lesson_progress = json.loads(
                    self.lesson_progress_path.read_text(encoding="utf-8"))
            except Exception:
                self.lesson_progress = {"lessons": {}}
        except Exception:
            layout.addWidget(QLabel(
                "课程暂时读不出来。其他玩法不受影响，更新版本后再来。"))
            go = QPushButton("去走一程")
            go.clicked.connect(lambda: self._show_play("ask"))
            layout.addWidget(go)
            return page
        self.lesson_tv = True  # 标记课程可用（旧代码判 None）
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
        return page

    def _build_world_log_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(QLabel("世界记得最近 12 件事。不催你，不记分，"
                                "只是发生过。"))
        self.world_log_text = QPlainTextEdit()
        self.world_log_text.setReadOnly(True)
        layout.addWidget(self.world_log_text, 1)
        go = QPushButton("去走一程，让世界记点什么")
        go.setObjectName("autoBtn")
        go.clicked.connect(lambda: self._show_play("ask"))
        layout.addWidget(go)
        return page


    # ---- 启动 / 状态刷新 ----
    def _startup(self, ckpt):
        """启动后只做第一页：发现自带模型、探测 Ollama、按保存的配置
        预填云端区、预选。--ckpt 给了且存在就预选它；否则预选上次用的。
        都不自动加载，点卡才进；--auto（测试用）才自动进预选的那个。
        启动不主动连云端服务（不经用户同意不动 Key）。"""
        self._refresh_model_list()
        self._refresh_openai_section()
        self._run_bg(op.probe, self._on_ollama_probed)
        preselect = None
        if ckpt is not None and Path(ckpt).is_file():
            preselect = ("npz", str(Path(ckpt)))
        else:
            last = last_selection(self._save_dir())
            if last is not None:
                kind, val = last
                if kind == "npz" and Path(val).is_file():
                    preselect = last
                elif kind == "ollama":
                    preselect = last  # Ollama 卡还没探回来，高亮等探到后再补
                elif kind == "openai":
                    preselect = last  # 云端卡按保存的配置画，高亮等卡画出来再补
        if preselect is not None:
            self._selected_model = preselect
            if preselect[0] == "npz":
                self._mark_model_card(preselect)
        if self._auto_load and preselect is not None and preselect[0] == "npz":
            self._select_model(preselect)
        self._set_status("选一个模型，开始玩吧。")

    def _load_selection(self, sel):
        """加载选中的提供方+模型：自带 .npz 走 Game 老路；Ollama 走 HTTP；
        云端走 OpenAI 兼容接口（地址和 Key 从本机存档目录读，见
        load_openai_config/load_openai_key）。
        正在自动玩就先停掉。加载失败留在第一页 plain 报错，不退出。"""
        if self.auto_running:
            self._kernel_finish()
        kind, val = sel
        self._set_status(f"正在加载模型 {val}…")
        try:
            if kind == "openai":
                cfg = load_openai_config(self._save_dir())
                api_key = load_openai_key(self._save_dir())
                if not api_key:
                    raise RuntimeError(
                        "云端模型的 Key 不在本机：回第一页重新填 Key 再连接。")
                provider = ocp.OpenAICompatProvider(
                    val, base_url=cfg.get("base_url") or ocp.DEFAULT_BASE_URL,
                    api_key=api_key)
                self.game = Game(None, data_dir=self.data_dir, provider=provider)
                display = provider.display_name
            elif kind == "ollama":
                provider = op.OllamaProvider(val)
                self.game = Game(None, data_dir=self.data_dir, provider=provider)
                display = provider.display_name
            else:
                self.game = Game(val, data_dir=self.data_dir)
                display = f"{Path(val).name}（{self.game.step} 步）"
        except Exception as e:
            QMessageBox.critical(self, "加载失败", self._human(e))
            self._set_status("模型加载失败，换一个试试。")
            return
        self._current_model = sel
        self._current_model_display = display
        self.map_widget.set_game(self.game)
        self._set_enabled(True)
        prov = getattr(self.game.model, "provenance", None)
        src = (f" 来源 {prov['source_sha256'][:12]}…"
               if prov and prov.get("source_sha256") else "")
        self._set_status(f"模型 {display}已加载{src}，开始玩吧。")
        if self.game.restored:
            self._log(f"欢迎回来。你在{self.game.state.visitor_location}，"
                      f"第{self.game.state.time_step}步"
                      f"{self.game.state.day_night()}。世界还记得上次的事，"
                      "日志页里能看到。")
        else:
            self._log(f"欢迎来到小世界。你在{self.game.state.visitor_location}，"
                      f"{self.game.state.day_night()}。")
        self._refresh_world()
        if self.game.presence_packs:
            self._log(f"在场就有：这次来了 {self.game.presence_packs} 包卡包，卡册页里能开。")
        self._refresh_video()
        self._v22_state().advance_onboard(2)
        self._show_kinds_page()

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
        if hasattr(self, "inscription_label"):
            self.inscription_label.setText(
                f"{st.visitor_location} · {st.day_night()} · "
                f"{join(st.present_characters())}")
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
    def _buy_pack_dust(self):
        if not self.game:
            self._set_status("先选同行者进世界。")
            return
        ok, msg = v22mod.buy_pack_with_dust(self.game.gacha)
        self._set_status(msg)
        self._log(msg)
        self._refresh_world()

    def _refresh_album(self):
        g = self.game.gacha if self.game else None
        owned = g.cards if g is not None else {}
        for kind in ("人物", "法宝", "地点"):
            cards = [c for c in gz.CARDS if c["kind"] == kind]
            got = sum(1 for c in cards if c["name"] in owned)
            self.album_headers[kind].setText(
                f"{kind} · 已遇见 {got}/{len(cards)} 张"
                + (f" · 还差 {len(cards)-got} 张" if got < len(cards) else " · 集齐了"))
            for c in cards:
                lab = self.album_chips[c["name"]]
                lab.setMinimumHeight(44)
                if c["name"] in owned:
                    col = RARITY_COLOR[c["rarity"]]
                    lab.setText(f"{c['rarity']}\n{c['name']}\n{kind}")
                    lab.setStyleSheet(
                        f"color: {col}; background: {CARD}; font-weight: bold;"
                        f"border: 2px solid {col}; border-radius: 4px; padding: 4px;")
                else:
                    lab.setText(f"？\n未遇见\n{kind}")
                    lab.setStyleSheet(f"color: {DIM}; background: {PAPER_PANEL};"
                                      f"border: 1px dashed {BORDER};"
                                      "border-radius: 4px; padding: 4px;")
        if g is not None:
            self.album_count_label.setText(
                f"卡册 · 已遇见 {g.owned_count()} 张 · 尘 {g.dust}")
            self.pack_btn.setText(f"开包（{g.packs} 包）")
            self.pack_btn.setEnabled(g.packs > 0)
            self.album_bar.setValue(g.owned_count())
            self.album_hint.setVisible(g.owned_count() == 0)
            self.dust_btn.setEnabled(g.dust >= v22mod.PACK_COST_DUST)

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
            self._award(f"boss-{time.strftime('%Y-%m-%d')}-{res['boss_name']}",
                        dust=v22mod.BOSS_DUST, keys=1, note="Boss 胜")
            ex.append_scripture(
                self._save_dir(),
                f"在{res['boss_name']}队面前站住了，没退。")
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
        for name in res["new"]:
            ex.append_scripture(self._save_dir(), f"路上遇见了{name}。")
        self._refresh_world()
        self._set_status(f"开包完成：新卡 {len(res['new'])} 张，"
                         f"卡册已遇见 {g.owned_count()} 张，余 {g.packs} 包。")

    # ---- 交互主干 ----
    def _do(self, label, fn):
        if not self.game or self.busy or self._resident_busy:
            return
        game = self.game
        self.busy = True
        self._set_status(f"{label}…（模型在想）")
        QApplication.processEvents()
        if game.provider is not None:
            # Ollama：一轮 HTTP 可能要几秒，后台跑，界面不卡；
            # 中途服务断了在终端区 plain 报错，仍能回第一页换模型。
            self._run_bg(fn, lambda k, v: self._do_done(game, label, k, v))
            return
        try:
            reply, err, note = fn()
        except Exception as e:
            reply, err, note = self._human(e), 1.0, ""
        self._do_done(game, label, "ok", (reply, err, note))

    def _do_done(self, game, label, kind, val):
        if kind == "ok":
            reply, err, note = val
        else:
            reply, err, note = self._human(val), 1.0, ""
        game.record(label, reply, err, note)
        mark = "✓ 答对" if err == 0.0 else "✗ 答错"
        self._log(f"你：{label}")
        self._log(f"欧米伽：{reply}  [{mark}]" + (f"（{note}）" if note else ""))
        self._set_status("就绪。")
        self._refresh_world()
        self.busy = False
        if not label.startswith("追问"):
            self._last_answer = (label, reply)
            if hasattr(self, "why_btn"):
                self.why_btn.setEnabled(True)

    def _ask_why(self):
        """推理追问轻量版：拿上一答追问依据，一句为限；不另开系统。"""
        if not self.game or not self._last_answer:
            return
        _label, reply = self._last_answer
        q = f"刚才你答「{reply}」。为什么？只说依据，一句。"
        self._do("追问：为啥？", lambda: self.game.ask_free(q))

    # ---- 第一幕页（v30）：关1-6 台词/抉择进 GUI，共用主线存档 ----
    def _act1_state(self):
        if self._act1 is None:
            self._act1 = act1mod.Act1(self._save_dir())
            self._act1_level = min(6, self._act1.st.current_level())
        return self._act1

    def _build_act1_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(8)
        self.act1_progress = QLabel("")
        self.act1_progress.setWordWrap(True)
        self.act1_progress.setStyleSheet(f"color: {INK_SOFT};")
        layout.addWidget(self.act1_progress)
        lv_row = QHBoxLayout()
        self.act1_lv_btns = {}
        for lv in range(1, 7):
            b = QPushButton(f"第{lv}关")
            b.setMinimumWidth(56)
            b.clicked.connect(lambda _c=False, l=lv: self._act1_go(l))
            lv_row.addWidget(b)
            self.act1_lv_btns[lv] = b
        self.act1_day_btn = QPushButton("昼/夜")
        self.act1_day_btn.clicked.connect(self._act1_toggle_day)
        lv_row.addWidget(self.act1_day_btn)
        lv_row.addStretch(1)
        layout.addLayout(lv_row)
        self.act1_scene = QLabel("")
        self.act1_scene.setWordWrap(True)
        self.act1_scene.setStyleSheet("font-size: 12pt; line-height: 1.5;")
        layout.addWidget(self.act1_scene, 1)
        self.act1_result = QLabel("")
        self.act1_result.setWordWrap(True)
        self.act1_result.setStyleSheet(f"color: {VERMILION};")
        layout.addWidget(self.act1_result)
        opt_row = QHBoxLayout()
        self.act1_opt_btns = []
        for idx in (0, 1):
            b = QPushButton("")
            b.setMinimumHeight(44)
            b.clicked.connect(lambda _c=False, i=idx: self._act1_choose(i))
            opt_row.addWidget(b, 1)
            self.act1_opt_btns.append(b)
        layout.addLayout(opt_row)
        cap = QLabel(act1mod.DISCLAIMER)
        cap.setWordWrap(True)
        cap.setStyleSheet(f"color: {INK_SOFT}; font-size: 9pt;")
        layout.addWidget(cap)
        return page

    def _act1_go(self, lv):
        self._act1_level = lv
        self._refresh_act1_page()

    def _act1_toggle_day(self):
        self._act1_state().toggle_day()
        self._refresh_act1_page()

    def _act1_choose(self, idx):
        g = self._act1_state()
        out = g.choose(self._act1_level, idx)
        self.act1_result.setText(out)
        if self._act1_level < 6 and self._act1_level in g.st.cleared:
            self._act1_level += 1
        self._refresh_act1_page(keep_result=True)
        self._refresh_home()

    def _refresh_act1_page(self, keep_result=False):
        if not hasattr(self, "act1_scene"):
            return
        g = self._act1_state()
        lv = self._act1_level
        self.act1_progress.setText(g.progress())
        self.act1_scene.setText(g.scene(lv))
        info = ml.level_info(lv)
        for idx, b in enumerate(self.act1_opt_btns):
            b.setText(f"{idx + 1}. {info['options'][idx]}")
            b.setEnabled(g.st.is_open(lv))
        for l, b in self.act1_lv_btns.items():
            b.setProperty("current", "true" if l == lv else "false")
            b.style().unpolish(b); b.style().polish(b)
        if not keep_result:
            self.act1_result.setText("")

    # ---- 第7关页（v32）：推理对话，先集线索→选推理链→作答 ----
    def _rl_state(self):
        if self._rl is None:
            self._rl = rlmod.ReasoningLevel(self._save_dir())
        return self._rl

    def _build_reasoning_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(8)
        prow = QHBoxLayout()
        self.rl_place_btns = {}
        for p in rlmod.PLACES:
            b = QPushButton(p)
            b.clicked.connect(lambda _c=False, x=p: self._rl_go(x))
            prow.addWidget(b)
            self.rl_place_btns[p] = b
        day = QPushButton("昼/夜")
        day.clicked.connect(self._rl_toggle_day)
        prow.addWidget(day)
        prow.addStretch(1)
        layout.addLayout(prow)
        self.rl_scene = QLabel("")
        self.rl_scene.setWordWrap(True)
        self.rl_scene.setStyleSheet("font-size: 12pt; line-height: 1.5;")
        layout.addWidget(self.rl_scene, 1)
        self.rl_result = QLabel("")
        self.rl_result.setWordWrap(True)
        self.rl_result.setStyleSheet(f"color: {VERMILION};")
        layout.addWidget(self.rl_result)
        crow = QHBoxLayout()
        crow.addWidget(QLabel("集线索："))
        for cid in rlmod.CLUES:
            b = QPushButton(f"查「{cid}」")
            b.clicked.connect(lambda _c=False, x=cid: self._rl_clue(x))
            crow.addWidget(b)
        crow.addStretch(1)
        layout.addLayout(crow)
        layout.addWidget(QLabel("选推理链（线索够了才解锁作答）："))
        self.rl_chain_btns = []
        for idx, (text, _ok, _r) in enumerate(rlmod.CHAINS):
            b = QPushButton(f"{idx + 1}. {text}")
            b.setMinimumHeight(36)
            b.clicked.connect(lambda _c=False, i=idx: self._rl_reason(i))
            layout.addWidget(b)
            self.rl_chain_btns.append(b)
        layout.addWidget(QLabel("作答：谁动的石？"))
        self.rl_ans_btns = []
        for idx, (text, _ok, _r) in enumerate(rlmod.ANSWERS):
            b = QPushButton(f"{idx + 1}. {text}")
            b.setMinimumHeight(36)
            b.clicked.connect(lambda _c=False, i=idx: self._rl_answer(i))
            layout.addWidget(b)
            self.rl_ans_btns.append(b)
        cap = QLabel(rlmod.CAPTION)
        cap.setStyleSheet(f"color: {INK_SOFT}; font-size: 9pt;")
        layout.addWidget(cap)
        return page

    def _rl_go(self, place):
        self._rl_place = place
        self._refresh_reasoning_page()

    def _rl_toggle_day(self):
        self._rl_state().toggle_day()
        self._refresh_reasoning_page()

    def _rl_clue(self, cid):
        self.rl_result.setText(self._rl_state().ask(cid))
        self._refresh_reasoning_page(keep_result=True)

    def _rl_reason(self, idx):
        self.rl_result.setText(self._rl_state().reason(idx))
        self._refresh_reasoning_page(keep_result=True)

    def _rl_answer(self, idx):
        self.rl_result.setText(self._rl_state().answer(idx))
        self._refresh_reasoning_page(keep_result=True)

    def _refresh_reasoning_page(self, keep_result=False):
        if not hasattr(self, "rl_scene"):
            return
        g = self._rl_state()
        self.rl_scene.setText(g.scene(self._rl_place))
        for p, b in self.rl_place_btns.items():
            b.setProperty("current", "true" if p == self._rl_place else "false")
            b.style().unpolish(b); b.style().polish(b)
        if not keep_result:
            self.rl_result.setText("")

    # ---- 第8关页（v33）：推理对话，先集线索→选推理链→作答 ----
    def _l8_state(self):
        if self._l8 is None:
            self._l8 = l8mod.Level8(self._save_dir())
        return self._l8

    def _build_level8_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(8)
        prow = QHBoxLayout()
        self.l8_place_btns = {}
        for p in l8mod.PLACES:
            b = QPushButton(p)
            b.clicked.connect(lambda _c=False, x=p: self._l8_go(x))
            prow.addWidget(b)
            self.l8_place_btns[p] = b
        day = QPushButton("昼/夜")
        day.clicked.connect(self._l8_toggle_day)
        prow.addWidget(day)
        prow.addStretch(1)
        layout.addLayout(prow)
        self.l8_scene = QLabel("")
        self.l8_scene.setWordWrap(True)
        self.l8_scene.setStyleSheet("font-size: 12pt; line-height: 1.5;")
        layout.addWidget(self.l8_scene, 1)
        self.l8_result = QLabel("")
        self.l8_result.setWordWrap(True)
        self.l8_result.setStyleSheet(f"color: {VERMILION};")
        layout.addWidget(self.l8_result)
        crow = QHBoxLayout()
        crow.addWidget(QLabel("集线索："))
        for cid in l8mod.CLUES:
            b = QPushButton(f"查「{cid}」")
            b.clicked.connect(lambda _c=False, x=cid: self._l8_clue(x))
            crow.addWidget(b)
        crow.addStretch(1)
        layout.addLayout(crow)
        layout.addWidget(QLabel("选推理链（线索够了才解锁作答）："))
        self.l8_chain_btns = []
        for idx, (text, _ok, _r) in enumerate(l8mod.CHAINS):
            b = QPushButton(f"{idx + 1}. {text}")
            b.setMinimumHeight(36)
            b.clicked.connect(lambda _c=False, i=idx: self._l8_reason(i))
            layout.addWidget(b)
            self.l8_chain_btns.append(b)
        layout.addWidget(QLabel("作答：见，还是不见？"))
        self.l8_ans_btns = []
        for idx, (text, _ok, _r) in enumerate(l8mod.ANSWERS):
            b = QPushButton(f"{idx + 1}. {text}")
            b.setMinimumHeight(36)
            b.clicked.connect(lambda _c=False, i=idx: self._l8_answer(i))
            layout.addWidget(b)
            self.l8_ans_btns.append(b)
        cap = QLabel(l8mod.CAPTION)
        cap.setStyleSheet(f"color: {INK_SOFT}; font-size: 9pt;")
        layout.addWidget(cap)
        return page

    def _l8_go(self, place):
        self._l8_place = place
        self._refresh_level8_page()

    def _l8_toggle_day(self):
        self._l8_state().toggle_day()
        self._refresh_level8_page()

    def _l8_clue(self, cid):
        self.l8_result.setText(self._l8_state().ask(cid))
        self._refresh_level8_page(keep_result=True)

    def _l8_reason(self, idx):
        self.l8_result.setText(self._l8_state().reason(idx))
        self._refresh_level8_page(keep_result=True)

    def _l8_answer(self, idx):
        self.l8_result.setText(self._l8_state().answer(idx))
        self._refresh_level8_page(keep_result=True)

    def _refresh_level8_page(self, keep_result=False):
        if not hasattr(self, "l8_scene"):
            return
        g = self._l8_state()
        self.l8_scene.setText(g.scene(self._l8_place))
        for p, b in self.l8_place_btns.items():
            b.setProperty("current", "true" if p == self._l8_place else "false")
            b.style().unpolish(b); b.style().polish(b)
        if not keep_result:
            self.l8_result.setText("")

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
        if self.video_busy:
            return
        prompt = self.video_edit.text().strip()
        if not prompt:
            self.video_status_label.setText("先输入一句提示词。")
            return
        mode = self._video_mode()
        if mode == "local" and not self.game:
            self.video_status_label.setText("还没加载模型，等一下再点。")
            return
        self.video_busy = True
        self._video_result = None
        self._video_progress = None
        self.video_btn.setEnabled(False)
        if mode == "cloud":
            self.video_status_label.setText(
                "正在请求云端 Cosmos3-Nano 生成视频…（text2video，"
                "可能要几分钟，别关窗口）")
            self._log(f"你想看“{prompt}”的视频：已发给云端 "
                      "Cosmos3-Nano 生成…")
        else:
            info = vm.parse_prompt(prompt)
            self.video_status_label.setText(
                f"正在本地渲染视频…（{info['note']}）")
            self._log(f"你想看“{prompt}”的视频：本地模板渲染中…")

        def _run():
            try:
                if mode == "cloud":
                    import time as _time
                    out = (vm.video_dir()
                           / f"cosmos_{int(_time.time())}.mp4")
                    path, probe = cvmod.generate(
                        prompt, load_openai_key(self._save_dir()), out)
                    note = (f"云端 Cosmos3-Nano 生成 · "
                            f"{probe.get('width')}x{probe.get('height')} "
                            f"{probe.get('duration', 0):.1f}秒 "
                            f"{probe.get('codec')}")
                    self._video_result = ("ok", (path, {"note": note}))
                else:
                    path, info2 = vm.render_video(
                        prompt,
                        progress=lambda i, n: setattr(
                            self, "_video_progress", (i, n)))
                    info2 = dict(info2)
                    info2["note"] = f"本地模板渲染 · {info2['note']}"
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
                self.video_status_label.setText(
                    f"正在本地渲染视频…（{i}/{n} 帧）")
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
            ex.append_scripture(self._save_dir(),
                                "路上留了一段影像。")
        else:
            # 真实错误原样显示，不吞成一句泛话、不降级冒充
            self.video_status_label.setText(f"视频没生成：{val}")
            self._log(f"视频没生成：{val}")

    def _video_open(self):
        item = self.video_list.currentItem()
        if item is None:
            self.video_status_label.setText("先在列表里选一个视频。")
            return
        try:
            vm.open_video(vm.video_dir() / item.text())
        except Exception as e:
            self.video_status_label.setText(f"打不开视频：{e}")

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
        if len(HERE.parents) > 1:
            cands.append(HERE.parents[1] / "learning-track")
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
            body = "这一课的正文不在包里。其他课照常读，更新版本后再来。"
        self.lesson_text.setPlainText(body)
        note = self.lesson_progress["lessons"][lesson["id"]].get("note", "")
        self.lesson_note_edit.setText(note)

    def _lesson_mark_done(self):
        if self.lesson_tv is None:
            return
        lesson = self.lessons[self.lesson_current]
        self.lesson_progress["lessons"][lesson["id"]] = {
            "done": True, "done_at": time.strftime("%Y-%m-%d %H:%M"),
            "note": self.lesson_note_edit.text()}
        self._save_lesson_progress()
        self._refresh_lessons()
        self._select_lesson(self.lesson_current)

    def _lesson_unmark(self):
        if self.lesson_tv is None:
            return
        lesson = self.lessons[self.lesson_current]
        self.lesson_progress["lessons"][lesson["id"]]["done"] = False
        self._save_lesson_progress()
        self._refresh_lessons()
        self._select_lesson(self.lesson_current)

    def _save_lesson_progress(self):
        try:
            self.lesson_progress_path.write_text(json.dumps(
                self.lesson_progress, ensure_ascii=False, indent=2),
                encoding="utf-8")
        except Exception:
            self._set_status("进度没存上（目录只读？），课照常读。")

    # ---- 内核自动玩 ----
    def _auto_start(self, steps=AUTO_STEPS):
        """内核自动玩：每一步由桥接器里的内核按接地分选动作。

        没有桥接器就明说、不启动——固定轮换已经拿掉，不会悄悄轮换。
        手动查看、移动、拾取和对话不受影响。"""
        if not self.game or self.auto_running or self._resident_busy:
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
            QMessageBox.critical(self, "内核自动玩", self._human(e))
            return
        self.auto_running = True
        self.auto_left = steps
        self._k_step = 1
        self._k_deadline = time.time() + ka.ACTION_TIMEOUT_SECS
        self._run_begin()  # 成绩单：记下起手分，跑完算这一次的增量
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
        # 逐歩判定：执行前先拍步前快照，步后在 _kernel_step_done 里拍。
        self._run_before = at.snapshot_state(self.game.state)
        if self.game.provider is not None:
            # Ollama：内核这一步的生成放后台，界面不卡；回来再走同一套收尾。
            game = self.game
            self._run_bg(lambda: game.run_kernel_action(action),
                         lambda k, v: self._kernel_after_action(k, v, action, raw))
            return
        label, reply, err, note = self.game.run_kernel_action(action)
        self._kernel_step_done(label, reply, err, note, action, raw, step)

    def _kernel_after_action(self, kind, val, action, raw):
        if not self.auto_running:
            return
        if kind != "ok":
            self._log(self._human(val))
            self._set_status(self._human(val))
            self._kernel_finish()
            return
        label, reply, err, note = val
        self._kernel_step_done(label, reply, err, note, action, raw, self._k_step)

    def _kernel_step_done(self, label, reply, err, note, action, raw, step):
        """内核一步的收尾（同步/异步共用）：新状态和接地分交回桥接器，
        记分、记成绩单、写终端、约下一步。"""
        self.game.last_reply = reply
        self.game.last_err = err
        # 先写新状态的观察，再写本步的结果：桥接器下一步读到的永远是新状态。
        self.driver.write_observation(self.game.observation(step))
        self.driver.write_outcome(step, action, reply, err, note)
        self.driver.record_step(step, action, err, reply)
        self.game.record(f"[内核]{label}", reply, err, note)
        self._run_tally(label, err)
        if self._run_before is not None:
            self._run_trace.append(at.build_trace_row(
                step, action, label, err, note, self._run_before,
                at.snapshot_state(self.game.state)))
            self._run_before = None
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
        record = self._run_finish_record()
        if record is not None:
            self._show_scorecard(record)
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
    win = MainWindow(ckpt=args.ckpt, auto_load=args.auto > 0)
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

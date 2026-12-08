#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PySide6 外壳冒烟测试（无界面，QT_QPA_PLATFORM=offscreen）。

运行：QT_QPA_PLATFORM=offscreen python3 tests/qt_smoke_test.py
全部断言通过则打印 ALL QT SMOKE TESTS PASSED。
不加载模型权重：Game 用 agent_runtime.ScriptedLM 替身 + 自造 FakeTok；
Game 一律传临时 data_dir，不碰真存档；视频不真渲染，只验页签控件。
窗口抓图存 /tmp/qt_smoke_window.png，供人工看一眼水墨主题。
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name in ("tests", "tools", "legacy") else _HERE
GUI = ROOT / "omega_v010" / "gui"
sys.path.insert(0, str(GUI))

import agent_runtime as ar
# 先 import Qt 外壳（它经 game_core 先锁定本目录的 world_state），
# 再 import world_loop 打补丁：反过来会让 world_loop 经过 world_anchor
# 把旧镜像的 world_state（没有 events/to_dict）抢进 sys.modules。
import omega_qt_gui as qt
import world_loop as wl


class FakeTok:
    """最小分词器替身：encode/decode 互逆即可，Game 只用这两个。"""

    def encode(self, s, add_bos=False):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


TOK = FakeTok()
FAKE = {"scripts": []}


def _fake_load_world_model(ckpt):
    return ar.ScriptedLM(TOK, list(FAKE["scripts"])), TOK, 5100, "dual"


wl.load_world_model = _fake_load_world_model

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox


def main():
    dialogs = []
    QMessageBox.information = staticmethod(
        lambda *a, **k: dialogs.append(("info", a[2] if len(a) > 2 else "")))
    QMessageBox.critical = staticmethod(
        lambda *a, **k: dialogs.append(("critical", a[2] if len(a) > 2 else "")))
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(qt.INK_QSS)
    assert qt.PAPER in app.styleSheet(), "水墨 QSS 没挂上"
    assert qt.find_cover_image() is not None, "封面视觉锚找不到"

    with tempfile.TemporaryDirectory() as d:
        FAKE["scripts"] = ["你在花果山。"] * 20
        win = qt.MainWindow(ckpt="fake.npz", data_dir=d)
        win.show()
        QTimer.singleShot(1200, app.quit)
        app.exec()
        # ---- 启动后 ----
        assert win.game is not None, "Game 没加载"
        assert win.game.state.visitor_location == "取经路"
        assert "欢迎来到小世界" in win.log.toPlainText(), win.log.toPlainText()
        assert win.game.presence_packs == 5, win.game.presence_packs
        # ---- 7 个页签都在，逐个切过去 ----
        titles = [win.tabs.tabText(i) for i in range(win.tabs.count())]
        assert titles == ["走动 MOVE", "动作 ACTION", "问问题 ASK",
                          "卡册 ALBUM", "视频 VIDEO", "课程 LESSONS",
                          "世界日志 LOG"], titles
        for i in range(win.tabs.count()):
            win.tabs.setCurrentIndex(i)
            app.processEvents()
        assert win.tabs.count() == 7
        # ---- 走动：点花果山，世界真动了并落盘 ----
        assert len(win.move_buttons) == 7
        win.move_buttons["花果山"].click()
        app.processEvents()
        assert win.game.state.visitor_location == "花果山", win.game.state.visitor_location
        assert win.game.state.time_step == 1
        assert (Path(d) / "world_save.json").exists()
        assert "花果山" in win.world_labels["地点"].text()
        assert "第 1 步" in win.world_labels["时间"].text()
        assert "花果山" in win.log.toPlainText()
        # 当前位置按钮高亮（朱砂底）。
        assert win.move_buttons["花果山"].property("current") is True
        assert win.move_buttons["取经路"].property("current") is False
        # ---- 动作页：到了花果山就有拾取蟠桃 ----
        take_labels = [win.take_box.itemAt(i).widget().text()
                       for i in range(win.take_box.count())
                       if win.take_box.itemAt(i).widget() is not None]
        assert any("拾取蟠桃" in t for t in take_labels), take_labels
        # ---- 问问题：点第一问，模型答对（花果山）----
        win.tabs.setCurrentIndex(2)
        win.game.model.scripts = ["你在花果山。"] * 5
        win.ask_buttons[0].click()
        app.processEvents()
        assert win.game.correct == 2 and win.game.total == 2, \
            (win.game.correct, win.game.total)  # 走动答对 + 问答对
        assert "[✓ 答对]" in win.log.toPlainText()
        # ---- 卡册：60 张卡芯片都在，开一包 ----
        assert len(win.album_chips) == 60, len(win.album_chips)
        packs_before = win.game.gacha.packs
        assert packs_before == 7, packs_before  # 起手 1 + 在场 5 + 新地点 1
        win.pack_btn.click()
        app.processEvents()
        assert win.game.gacha.packs == packs_before - 1
        assert "开包" in win.log.toPlainText()
        # ---- 视频页签控件在 ----
        assert win.video_edit is not None and win.video_list is not None
        win._refresh_video()
        # ---- 世界日志：移动已记进事件 ----
        win.tabs.setCurrentIndex(6)
        assert "第一步你来到花果山" in win.world_log_text.toPlainText(), \
            win.world_log_text.toPlainText()
        # ---- 自动玩：没桥接器就明说，不启动 ----
        win._auto_start()
        app.processEvents()
        assert win.auto_running is False
        assert any("没有找到桥接器" in t for _, t in dialogs), dialogs
        assert "自动玩未启动" in win.statusBar().currentMessage()
        # ---- 地图画得出来（离屏抓图）----
        win.map_widget.update()
        app.processEvents()
        shot = win.grab()
        assert not shot.isNull()
        shot_path = os.path.join(tempfile.gettempdir(), "qt_smoke_window.png")
        shot.save(shot_path)
        print("window shot ->", shot_path,
              shot.width(), "x", shot.height())
        win.close()
    print("ALL QT SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PySide6 外壳冒烟测试（无界面，QT_QPA_PLATFORM=offscreen）。

运行：QT_QPA_PLATFORM=offscreen ~/workspace/qt-venv/bin/python \
         tests/qt_smoke_test.py
全部断言通过则打印 ALL QT SMOKE TESTS PASSED。
不加载模型权重：Game 用 agent_runtime.ScriptedLM 替身 + 自造 FakeTok；
Game 一律传临时 data_dir，不碰真存档；视频不真渲染，只验控件；
Ollama 不真装——本机 11434 没服务，验“未检测到”那支；假服务那支
在 tests/ollama_fake_server_test.py。
窗口抓图存 /tmp/qt_smoke_window.png，供人工看一眼水墨主题。
"""
import json
import os
import sys
import tempfile
import time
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
import benchmark as bm
import exam as ex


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

from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton


def _pump_until(app, cond, timeout=10.0, step=0.05):
    """转事件循环直到 cond() 为真（QTimer 轮询、后台线程都靠它推进）。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if cond():
            return True
        time.sleep(step)
    app.processEvents()
    return cond()


def _find_button(widget, text):
    for b in widget.findChildren(QPushButton):
        if b.text() == text:
            return b
    return None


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
    # 题库是仓库里的真文件：24 道、每种 6 道，答案与状态对得上。
    bank = ex.load_bank()
    assert len(bank) == 24, len(bank)
    counts = {t: sum(1 for q in bank if q["type"] == t) for t in ex.TYPES}
    assert counts == {t: 6 for t in ex.TYPES}, counts

    with tempfile.TemporaryDirectory() as d:
        fake_npz = Path(d) / "generalist2_s5100.npz"
        fake_npz.write_bytes(b"fake-npz")
        FAKE["scripts"] = ["你在花果山。"] * 20
        win = qt.MainWindow(ckpt=str(fake_npz), data_dir=d)
        win.show()
        # ---- 启动后在首页三门；经页门不用选模型就能进 ----
        assert win.stack.currentWidget() is win.page_home
        win._door_scripture()
        app.processEvents()
        assert win.play_stack.currentWidget() is win.play_pages["scripture"]
        win.scripture_page_edit.setText("到此一游。")
        win._scripture_page_write()
        assert "到此一游" in win.scripture_page_text.toPlainText()
        win._show_model_page()
        assert win.stack.currentWidget() is win.page_model
        ok = _pump_until(
            app, lambda: "未检测到" in win.ollama_status_label.text(),
            timeout=8.0)
        assert ok, win.ollama_status_label.text()
        assert not win.ollama_cards, "没服务就不该有 Ollama 卡"
        # ---- 第一页模型卡片：注入一张假卡（不依赖仓库里真有 .npz）----
        win._refresh_model_list([{"path": str(fake_npz),
                                  "name": "generalist2_s5100.npz",
                                  "step": 5100, "size_mb": 0.0}])
        app.processEvents()
        assert len(win.model_cards) == 1, win.model_cards
        card = list(win.model_cards.values())[0]
        assert "generalist2_s5100.npz" in card.text(), card.text()
        assert "5100 步" in card.text(), card.text()
        # ---- 点卡进第二页 ----
        card.click()
        app.processEvents()
        assert win.game is not None, "Game 没加载"
        assert win.stack.currentWidget() is win.page_kinds, "点卡没进第二页"
        assert "generalist2_s5100.npz" in win.kinds_model_label.text()
        assert win.game.state.visitor_location == "取经路"
        assert "欢迎来到小世界" in win.log.toPlainText(), win.log.toPlainText()
        assert win.game.presence_packs == 5, win.game.presence_packs
        assert (Path(d) / "last_model.json").exists(), "上次选的模型没记住"
        assert set(win.kind_buttons) == {"ask", "video", "album", "exam",
                                         "lessons", "log", "bench",
                                         "resident"}, \
            set(win.kind_buttons)
        # ---- 考场页：进得去，人机对照两边都还是空 ----
        win.kind_buttons["exam"].click()
        app.processEvents()
        assert win.stack.currentWidget() is win.page_play
        assert win.play_stack.currentWidget() is win.play_pages["exam"]
        assert "同行见证" in win.exam_cmp_text.toPlainText()
        assert "还没考过这张卷子" in win.exam_cmp_text.toPlainText()
        assert "人还没考过" in win.exam_cmp_text.toPlainText()
        # ---- 返回按钮回第二页 ----
        back = _find_button(win.play_pages["exam"], "← 返回")
        assert back is not None
        back.click()
        app.processEvents()
        assert win.stack.currentWidget() is win.page_kinds
        # ---- 问一问页：第一次进触发自动玩，没桥接器就明说，不启动 ----
        win.kind_buttons["ask"].click()
        app.processEvents()
        assert win.play_stack.currentWidget() is win.play_pages["ask"]
        assert "自动玩未启动" in win.statusBar().currentMessage(), \
            win.statusBar().currentMessage()
        # ---- 走动：点花果山，世界真动了并落盘 ----
        assert len(win.move_buttons) == 7
        win.move_buttons["花果山"].click()
        app.processEvents()
        assert win.game.state.visitor_location == "花果山", \
            win.game.state.visitor_location
        assert win.game.state.time_step == 1
        assert (Path(d) / "world_save.json").exists()
        assert "花果山" in win.world_labels["地点"].text()
        assert "第 1 步" in win.world_labels["时间"].text()
        assert "花果山" in win.log.toPlainText()
        assert win.move_buttons["花果山"].property("current") is True
        assert win.move_buttons["取经路"].property("current") is False
        # ---- 动作行：到了花果山就有拾取蟠桃 ----
        take_labels = [win.take_box.itemAt(i).widget().text()
                       for i in range(win.take_box.count())
                       if win.take_box.itemAt(i).widget() is not None]
        assert any("拾取蟠桃" in t for t in take_labels), take_labels
        # ---- 问问题：点第一问，模型答对（花果山）----
        win.game.model.scripts = ["你在花果山。"] * 5
        win.ask_buttons[0].click()
        app.processEvents()
        assert win.game.correct == 2 and win.game.total == 2, \
            (win.game.correct, win.game.total)  # 走动答对 + 问答对
        assert "[✓ 答对]" in win.log.toPlainText()
        # ---- 卡册：60 张卡芯片都在，开一包 ----
        win.kind_buttons["album"].click()
        app.processEvents()
        assert len(win.album_chips) == 60, len(win.album_chips)
        packs_before = win.game.gacha.packs
        assert packs_before == 7, packs_before  # 起手 1 + 在场 5 + 新地点 1
        win.pack_btn.click()
        app.processEvents()
        assert win.game.gacha.packs == packs_before - 1
        assert "开包" in win.log.toPlainText()
        # ---- 视频页控件在 ----
        win.kind_buttons["video"].click()
        app.processEvents()
        assert win.video_edit is not None and win.video_list is not None
        win._refresh_video()
        # ---- 世界日志：移动已记进事件 ----
        win.kind_buttons["log"].click()
        app.processEvents()
        assert "第一步你来到花果山" in win.world_log_text.toPlainText(), \
            win.world_log_text.toPlainText()
        # ---- 自动玩：没桥接器就明说，不启动 ----
        win._auto_start()
        app.processEvents()
        assert win.auto_running is False
        assert any("没有找到桥接器" in t for _, t in dialogs), dialogs
        assert "自动玩未启动" in win.statusBar().currentMessage()
        # ---- 成绩单：假跑一次 3 步（2 对 1 错），写出记录、弹出本次成绩 ----
        win._run_begin()
        win._run_tally("[observe] 你在什么地方。", 0.0)
        win._run_tally("[observe] 在场人物有谁。", 0.0)
        win._run_tally("[observe] 随身物品有什么。", 1.0)
        win.game.correct += 2
        win.game.total += 3
        win._kernel_finish()
        app.processEvents()
        results_path = Path(d) / bm.RESULTS_FILE
        assert results_path.exists(), "自动跑完没写成绩记录"
        runs = bm.load_results(results_path)["runs"]
        assert len(runs) == 1, runs
        rec = runs[0]
        assert rec["kind"] == "auto" and rec["correct"] == 2
        assert rec["steps"] == 3 and rec["q"] == {"0": [1, 1], "1": [1, 1],
                                                  "2": [0, 1], "3": [0, 0]}, rec
        assert any("本次成绩" in t for _, t in dialogs), dialogs
        # 成绩单页只列自动跑的记录。
        win.kind_buttons["bench"].click()
        app.processEvents()
        assert "循环 2/3" in win.bench_text.toPlainText()
        # ---- 考场：替身提供方先跑一遍纯逻辑（2 道故意答错）----
        wrong = {"v1-q02": "你在天宫。", "v1-q13": "在场人物孙悟空。"}
        prompt_map = {}
        for q in bank:
            prompt_map[ex.prompt_of(q)] = q["answer"]
            var = ex.apply_variant(q)
            prompt_map[ex.prompt_of(var)] = var["answer"]

        def _stub(prompt, max_new):
            for qid, bad in wrong.items():
                q = next(x for x in bank if x["id"] == qid)
                if prompt == ex.prompt_of(q):
                    return bad
            return prompt_map[prompt]

        res = ex.run_paper(_stub, bank)
        assert res["correct"] == 22 and res["invalid"] == 0, res
        # 故意答错的两道是 v1-q02（Q0）和 v1-q13（Q2）。
        assert res["q"] == {"0": [5, 6], "1": [6, 6],
                            "2": [5, 6], "3": [6, 6]}, res["q"]
        # ---- 考场：界面上让模型跑完整张卷子（ScriptedLM 按顺序吐答案）----
        seq = []
        for q in bank:
            if q["id"] in wrong:
                seq.append(wrong[q["id"]])
                continue
            seq.append(q["answer"])
            seq.append(ex.apply_variant(q)["answer"])
        assert len(seq) == 46, len(seq)  # 24 原题 + 22 变体
        win.game.model.scripts = list(seq)
        win.kind_buttons["exam"].click()
        app.processEvents()
        win.exam_model_btn.click()
        ok = _pump_until(app, lambda: not win._exam_busy, timeout=15.0)
        assert ok, "模型考卷子没跑完"
        assert "完美通关" in win.exam_result.text(), win.exam_result.text()
        runs = bm.load_results(results_path)["runs"]
        exam_runs = [r for r in runs if r.get("kind") == "exam"]
        assert len(exam_runs) == 1, runs
        assert exam_runs[0]["correct"] == 22
        assert exam_runs[0]["paper"] == ex.PAPER_ID
        assert exam_runs[0]["provider"] == "npz"
        # 成绩单页还是只列自动跑的（卷子不混进去）。
        win.kind_buttons["bench"].click()
        app.processEvents()
        assert "22/24" not in win.bench_text.toPlainText()
        assert "循环 2/3" in win.bench_text.toPlainText()
        # ---- 考场：人点选跑完 24 道（每道点对，原题对了点变体也点对）----
        win.kind_buttons["exam"].click()
        app.processEvents()
        win.exam_human_btn.click()
        app.processEvents()
        clicks = 0
        while win._exam_busy and clicks < 60:
            cur = win._exam_current
            assert cur is not None
            btn = next((b for b in win._exam_option_buttons
                        if b.text() == cur["answer"]), None)
            assert btn is not None, (cur["id"], [b.text() for b in
                                                 win._exam_option_buttons])
            btn.click()
            app.processEvents()
            clicks += 1
        assert not win._exam_busy, "人考卷子没跑完"
        assert "完美通关" in win.exam_result.text(), win.exam_result.text()
        runs = bm.load_results(results_path)["runs"]
        human_runs = [r for r in runs if r.get("provider") == "human"]
        assert len(human_runs) == 1, runs
        assert human_runs[0]["correct"] == 24 and human_runs[0]["invalid"] == 0
        # ---- 人机对照：两边都有数，并排 ----
        cmp_text = win.exam_cmp_text.toPlainText()
        assert "模型" in cmp_text and "人" in cmp_text, cmp_text
        assert cmp_text.count("完美通关") >= 2, cmp_text
        assert "神秘" in cmp_text, cmp_text
        # ---- 考场 v2：切卷子，人点选跑完 30 道，记录带每题明细 ----
        win.exam_paper_combo.setCurrentIndex(1)
        app.processEvents()
        assert win._exam_paper == ex.PAPER_V2_ID
        assert "paper-v2" in win.exam_cmp_text.toPlainText()
        win.exam_human_btn.click()
        app.processEvents()
        clicks = 0
        while win._exam_busy and clicks < 70:
            cur = win._exam_current
            btn = next((b for b in win._exam_option_buttons
                        if b.text() == cur["answer"]), None)
            assert btn is not None, (cur["id"], [b.text() for b in
                                                 win._exam_option_buttons])
            btn.click()
            app.processEvents()
            clicks += 1
        assert not win._exam_busy, "人考 v2 卷子没跑完"
        assert "完美通关" in win.exam_result.text(), win.exam_result.text()
        runs = bm.load_results(results_path)["runs"]
        v2_runs = [r for r in runs if r.get("paper") == ex.PAPER_V2_ID]
        assert len(v2_runs) == 1 and v2_runs[0]["correct"] == 30, v2_runs
        assert v2_runs[0]["q"]["6"] == [6, 6], v2_runs[0]["q"]
        assert len(v2_runs[0]["details"]) == 30
        assert all(d["orig_ok"] and d["var_ok"]
                   for d in v2_runs[0]["details"])
        # 旧格式记录（无 details、只有 Q0-Q3）混进来，对照页不崩。
        bm.append_run(results_path,
                      {"kind": "exam", "paper": ex.PAPER_V2_ID,
                       "provider": "npz", "model": "旧模型",
                       "time": "2026-12-10 00:00", "steps": 24,
                       "correct": 14, "invalid": 3,
                       "q": {"0": [6, 6], "1": [6, 6],
                             "2": [2, 6], "3": [0, 6]}})
        win._refresh_exam()
        assert "旧模型" in win.exam_cmp_text.toPlainText()
        # 切回 v1，v1 对照还在。
        win.exam_paper_combo.setCurrentIndex(0)
        app.processEvents()
        assert win._exam_paper == ex.PAPER_ID
        assert "完美通关" in win.exam_cmp_text.toPlainText()
        # ---- 换模型回第一页 ----
        back = _find_button(win.play_pages["exam"], "← 返回")
        back.click()
        app.processEvents()
        change = _find_button(win.page_kinds, "换模型")
        assert change is not None
        change.click()
        app.processEvents()
        assert win.stack.currentWidget() is win.page_model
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

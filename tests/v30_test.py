# v30: 第一幕进GUI + 「为啥」推理追问 + 窗口适配防截断。
import os, sys, tempfile
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
GUI = Path(__file__).resolve().parent.parent / "omega_v010" / "gui"
sys.path.insert(0, str(GUI))
src = (GUI / "omega_qt_gui.py").read_text(encoding="utf-8")
assert 'VERSION = "v34"' in src
for needle in ("import act1 as act1mod", "_build_act1_page", "_ask_why",
               "为啥？", "setMinimumSize(640, 560)", "QScrollArea"):
    assert needle in src, needle
from PySide6.QtWidgets import QApplication
import omega_qt_gui as qt
app = QApplication.instance() or QApplication([])
with tempfile.TemporaryDirectory() as d:
    w = qt.MainWindow(data_dir=d)
    assert "act1" in w.play_pages and "act1" in w.kind_buttons
    assert w.minimumWidth() == 640 and w.minimumHeight() == 560
    assert not w.why_btn.isEnabled()  # 没答过不追问
    w._show_play("act1")
    assert "第一幕" in w.act1_scene.text()
    w._act1_choose(0)
    assert "1/6" in w.act1_progress.text() or w._act1_level == 2
    w._act1_toggle_day()
    assert "夜" in w.act1_progress.text()
    # 为啥追问：截获 _do 验 prompt 带上一答+依据
    got = {}
    w.game = object(); w._last_answer = ("问：你在什么地方。", "你在花果山。")
    w._do = lambda label, fn: got.update(label=label)
    w._ask_why()
    assert got["label"].startswith("追问")
    w.close()
print("v30 act1-gui + why + window test OK")

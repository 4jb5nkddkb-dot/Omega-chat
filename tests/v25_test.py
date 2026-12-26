#!/usr/bin/env python3
"""v25 暗夜星图测试：亮度随进度单调、星图组件可画、版本串。"""
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                       / "omega_v010" / "gui"))
from PySide6.QtWidgets import QApplication
import omega_qt_gui as qt


def test_starchart_brightness():
    app = QApplication.instance() or QApplication([])
    w = qt.StarChartWidget(height=200)
    w.resize(900, 200)
    vals = []
    for cleared in (0, 27, 54, 81):
        w.set_progress(cleared, cleared + 1 if cleared < 81 else 81)
        vals.append(w._ziwei_brightness())
        pix = w.grab()  # 真画一遍，不崩且非空
        assert not pix.isNull() and pix.width() == 900
    assert vals == sorted(vals) and vals[0] < 0.3 and vals[-1] == 1.0
    w.set_progress(999, 999, "en")  # 越界钳制
    assert w._cleared == 81 and w._current == 81 and w.lang == "en"
    assert len(qt.StarChartWidget.BEIDOU) == 7
    assert qt.VERSION == "v28"


if __name__ == "__main__":
    test_starchart_brightness()
    print("v25_test OK")

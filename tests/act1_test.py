#!/usr/bin/env python3
import tempfile, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "omega_v010" / "gui"))
from act1 import Act1, CAPTION, DISCLAIMER

with tempfile.TemporaryDirectory() as d:
    g = Act1(d); g.st.set_player_name("试玩者")
    day1 = g.scene(1); assert "晨雾" in day1 and CAPTION in day1
    g.toggle_day(); night1 = g.scene(1); assert "夜里花果山" in night1 and day1 != night1  # 昼夜差异
    g.toggle_day()
    assert g.scene(3) != g.scene(1)  # 地点差异(水帘洞vs花果山)
    first3 = g.scene(3)
    for lv in range(1, 7):
        out = g.choose(lv, lv % 2); assert out
    assert g.progress().startswith("第一幕进度 6/6")
    again3 = g.scene(3); assert "碑还在" in again3 and first3 != again3  # 进度差异
    assert "半句话" in g.scene(6)
    # 退出重进: 新实例读同一存档
    g2 = Act1(d); assert g2.progress().startswith("第一幕进度 6/6")
    assert g2.st.display_name() == "试玩者 · 封号紫薇"
    assert "虚构" in DISCLAIMER
print("ACT1 SMOKE PASS: 1-6关走完, 地点/昼夜/进度台词差异触发, 重进存档保留")

#!/usr/bin/env python3
# v32: 第7关「风起石落」推理对话进正式版 GUI。
# 先集线索(>=2)->选对推理链->才能作答;答错不推进;台词随地点/昼夜/进度变。
import sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUI = ROOT / "omega_v010" / "gui"
sys.path.insert(0, str(GUI))
from reasoning_level import ReasoningLevel, PLACES

src = (GUI / "omega_qt_gui.py").read_text(encoding="utf-8")
assert 'VERSION = "v32"' in src
assert "reasoning_level" in src and "_build_reasoning_page" in src
assert "第7关 · 风起石落" in src
spec = (ROOT / "omega_v010" / "packaging" / "omega_world.spec").read_text(encoding="utf-8")
assert '"reasoning_level"' in spec, "打包须带 reasoning_level"

with tempfile.TemporaryDirectory() as d:
    g = ReasoningLevel(d)
    scenes = {g.scene(p) for p in PLACES}
    assert len(scenes) == 3, "地点台词应不同"
    g.toggle_day(); assert g.scene("山岭") not in scenes; g.toggle_day()
    assert "线索不够" in g.reason(2)
    assert "不能作答" in g.answer(0)
    g.ask("痕"); assert "线索不够" in g.reason(2)
    g.ask("风")
    g.reason(0); assert not g.st["reasoned"]
    assert "不能作答" in g.answer(0)
    g.reason(2); assert g.st["reasoned"]
    g.answer(1); assert not g.st["cleared"]
    out = g.answer(0); assert g.st["cleared"] and "第7关过" in out
    assert "又回到" in g.scene("山岭")
    g2 = ReasoningLevel(d)
    assert g2.st["cleared"] and len(g2.st["clues"]) == 2
print("v32 reasoning level7 test OK")

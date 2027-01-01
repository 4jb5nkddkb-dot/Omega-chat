#!/usr/bin/env python3
# v33: 第8关「山下有人」推理对话进正式版 GUI + 包内 ffmpeg 优先探活。
import sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
GUI = ROOT / "omega_v010" / "gui"
sys.path.insert(0, str(GUI))
from level8 import Level8, PLACES
src = (GUI / "omega_qt_gui.py").read_text(encoding="utf-8")
assert 'VERSION = "v34"' in src
assert "level8" in src and "_build_level8_page" in src
assert "第8关 · 山下有人" in src
spec = (ROOT / "omega_v010" / "packaging" / "omega_world.spec").read_text(encoding="utf-8")
assert '"level8"' in spec, "打包须带 level8"
vm = (GUI / "video_maker.py").read_text(encoding="utf-8")
assert "_ffmpeg_works" in vm, "ffmpeg 候选须探活"
with tempfile.TemporaryDirectory() as d:
    g = Level8(d)
    scenes = {g.scene(p) for p in PLACES}
    assert len(scenes) == 3
    g.toggle_day(); assert g.scene("山脚") not in scenes; g.toggle_day()
    assert "线索不够" in g.reason(1)
    assert "不能作答" in g.answer(0)
    g.ask("灰"); g.ask("碗")
    g.reason(0); assert not g.st["reasoned"]
    g.reason(1); assert g.st["reasoned"]
    g.answer(1); assert not g.st["cleared"]
    out = g.answer(0); assert g.st["cleared"] and "第8关过" in out
    assert Level8(d).st["cleared"]
print("v33 level8 test OK")

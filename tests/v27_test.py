#!/usr/bin/env python3
# v27: 炼丹炉进第3关——选料/火候/后台炼丹/曲线数据/收丹导出。
import os, sys, tempfile
from pathlib import Path
GUI = Path(__file__).resolve().parents[1] / "omega_v010" / "gui"
sys.path.insert(0, str(GUI))
import liandanlu as ldl

# 内置样例料在
sample = GUI / "assets" / "sample_liao.txt"
assert sample.is_file() and sample.stat().st_size > 100000
raw = sample.read_text(encoding="utf-8")[:30000]

# 小步实测炼一炉：progress 回调、丹+丹方、试吃
pts = []
with tempfile.TemporaryDirectory() as td:
    r = ldl.train_furnace(raw, fire="small", out_dir=td,
                          source="test", steps=30,
                          progress=lambda *a: pts.append(a))
    assert len(pts) >= 10 and pts[-1][0] == 30, pts
    assert r["loss_curve"][-1]["val"] < r["val_loss_before"], r
    for name in ("dan.npz", "danfang.md", "danfang.json"):
        assert (Path(td) / name).is_file(), name
    model, vocab, stoi, cfg = ldl.load_dan(r["dan_path"])
    out = model.generate(vocab, stoi, "子曰", n=40, seed=7)
    assert out.startswith("子曰") and len(out) > 20, out

# 料太少拒绝；熄火抛 FurnaceStopped 不出丹
try:
    ldl.train_furnace("太少", fire="small", out_dir="/tmp/x")
    raise AssertionError("should reject")
except ValueError:
    pass
with tempfile.TemporaryDirectory() as td:
    try:
        ldl.train_furnace(raw, fire="small", out_dir=td, steps=100,
                          should_stop=lambda: True)
        raise AssertionError("should stop")
    except ldl.FurnaceStopped:
        assert not (Path(td) / "dan.npz").exists()

# GUI 接线：第3关入口、炉子页、曲线、后台线程、VERSION
src = (GUI / "omega_qt_gui.py").read_text(encoding="utf-8")
for needle in ('VERSION = "v27"', '"furnace"', "_build_furnace_page",
               "LossCurveWidget", "开炉炼丹 · 第3关",
               "threading.Thread(target=_run, daemon=True)",
               "_furnace_export", "liandanlu.py"):
    assert needle in src, needle
print("v27 furnace test OK")

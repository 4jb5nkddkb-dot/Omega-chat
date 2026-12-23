#!/usr/bin/env python3
"""冒烟测试：核心训练 + 三样本可读 + 分享图生成（需 Qt offscreen）。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import liandanlu_core as core

def main():
    assert core.VERSION == "1.0.0"
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for fn in ("sample_lunyu.txt", "sample_tangshi.txt", "sample_pepys.txt"):
        text = open(os.path.join(base, "samples", fn), encoding="utf-8").read()
        assert len(text) > 5000, fn
        print(fn, len(text), "chars")
    raw = open(os.path.join(base, "samples", "sample_tangshi.txt"), encoding="utf-8").read()
    model, vocab, stoi, recipe = core.train_text(raw, "small", steps=60, prompt="床前明月光", source="test")
    assert recipe["loss_curve"][-1]["val"] < recipe["val_loss_before"]
    print("val", recipe["val_loss_before"], "->", recipe["loss_curve"][-1]["val"])
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv[:1])
    import liandanlu_app
    out = "/tmp/liandanlu-smoke-share.png"
    liandanlu_app.make_share_png(recipe, out)
    assert os.path.getsize(out) > 10000
    win = liandanlu_app.MainWindow()
    win.load_sample(*liandanlu_app.SAMPLES[0])
    assert len(win.text_edit.toPlainText()) > 5000
    print("SMOKE OK")

if __name__ == "__main__":
    main()

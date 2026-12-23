#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
炼丹炉 v1.0 · 基线产品
普通人训练模型太专业？咱们给你造了个炉子。
把文字拖进来（或选内置样本），选火候，点火。几分钟后出丹。
只需自己电脑 CPU，不联网，文字不出你的电脑。
"""
import os, sys, json, math, argparse

os.environ.setdefault("QT_QPA_PLATFORM", "")  # 尊重外部设置（offscreen 测试用）

from PySide6.QtCore import Qt, QThread, Signal, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QFont, QImage, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QTextEdit, QLineEdit, QRadioButton, QButtonGroup, QProgressBar,
    QFileDialog, QMessageBox, QGroupBox, QSplitter, QFrame,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import liandanlu_core as core

VERSION = core.VERSION
APP_NAME = "炼丹炉 Liandanlu"

def resource_path(*parts):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, *parts)

SAMPLES = [
    ("论语", "sample_lunyu.txt", "子曰"),
    ("唐诗三百首", "sample_tangshi.txt", "床前明月光"),
    ("英文日记 Pepys", "sample_pepys.txt", "January"),
]

# ---------- loss 曲线 ----------
class LossCurve(QWidget):
    def __init__(self):
        super().__init__()
        self.points = []  # (step, train, val)
        self.setMinimumHeight(150)

    def clear(self):
        self.points = []
        self.update()

    def add(self, step, train, val):
        self.points.append((step, train, val))
        self.update()

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#171310"))
        p.setPen(QColor("#8a7a63"))
        p.setFont(QFont("Noto Sans CJK SC", 9))
        if len(self.points) < 2:
            p.drawText(12, 22, "loss 曲线（点火后出现：橙=训练，青=验证）")
            return
        vals = [v for _, t, v in self.points for v in (t, v) if math.isfinite(v)]
        lo, hi = min(vals), max(vals)
        if hi - lo < 0.1:
            hi = lo + 0.1
        max_step = max(s for s, _, _ in self.points)
        L, R, T, B = 44, 12, 14, 24
        def xy(step, v):
            x = L + (w - L - R) * step / max(max_step, 1)
            y = T + (h - T - B) * (1 - (v - lo) / (hi - lo))
            return QPointF(x, y)
        p.setPen(QPen(QColor("#3a3128"), 1))
        for frac in (0, 0.5, 1.0):
            y = T + (h - T - B) * frac
            p.drawLine(L, int(y), w - R, int(y))
            p.setPen(QColor("#8a7a63"))
            p.drawText(2, int(y) + 4, f"{hi - frac*(hi-lo):.1f}")
            p.setPen(QPen(QColor("#3a3128"), 1))
        for idx, color in ((1, "#e08a3c"), (2, "#4fb3a9")):
            p.setPen(QPen(QColor(color), 2))
            prev = None
            for pt in self.points:
                cur = xy(pt[0], pt[idx])
                if prev:
                    p.drawLine(prev, cur)
                prev = cur
        p.setPen(QColor("#c9b896"))
        p.drawText(L, h - 6, f"步数 0 → {max_step}    橙=训练 loss  青=验证 loss（越低越学会）")

# ---------- 训练线程 ----------
class TrainWorker(QThread):
    progress = Signal(int, int, float, float)
    done = Signal(object, object, object, object)  # model, vocab, stoi, recipe
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, raw, fire, prompt, source):
        super().__init__()
        self.raw, self.fire, self.prompt, self.source = raw, fire, prompt, source
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            model, vocab, stoi, recipe = core.train_text(
                self.raw, self.fire, prompt=self.prompt, source=self.source,
                progress_cb=lambda s, t, tr, va: self.progress.emit(s, t, tr, va),
                should_stop=lambda: self._stop)
            self.done.emit(model, vocab, stoi, recipe)
        except core.TrainStopped:
            self.stopped.emit()
        except Exception as e:  # noqa: BLE001 - 界面要把错误说人话
            self.failed.emit(str(e))

# ---------- 分享图 ----------
def make_share_png(recipe, path):
    W, H = 1200, 630
    img = QImage(W, H, QImage.Format_RGB32)
    img.fill(QColor("#171310"))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QColor("#e8dcc3"))
    p.setFont(QFont("Noto Sans CJK SC", 44, QFont.Bold))
    p.drawText(56, 92, "炼丹炉 · 出丹")
    p.setFont(QFont("Noto Sans CJK SC", 21))
    p.setPen(QColor("#c9b896"))
    last = recipe["loss_curve"][-1]["val"] if recipe["loss_curve"] else float("nan")
    lines = [
        f"料：{recipe['source']}（{recipe['raw_chars']:,} 字） · {recipe['cfg']['label']}",
        f"验证 loss {recipe['val_loss_before']:.3f} → {last:.3f} · 用时 {recipe['duration_sec']:.0f} 秒 · 自己电脑 CPU 炼的",
    ]
    y = 150
    for ln in lines:
        p.drawText(56, y, ln); y += 38
    # 曲线
    pts = recipe["loss_curve"]
    if len(pts) >= 2:
        vals = [pt[k] for pt in pts for k in ("train", "val")]
        lo, hi = min(vals), max(vals)
        if hi - lo < 0.1: hi = lo + 0.1
        L, R, T, B = 56, 1144, 230, 400
        p.setPen(QPen(QColor("#3a3128"), 1))
        p.drawRect(L, T, R - L, B - T)
        for key, color in (("train", "#e08a3c"), ("val", "#4fb3a9")):
            p.setPen(QPen(QColor(color), 3))
            prev = None
            for pt in pts:
                x = L + (R - L) * pt["step"] / max(pts[-1]["step"], 1)
                yy = T + (B - T) * (1 - (pt[key] - lo) / (hi - lo))
                cur = QPointF(x, yy)
                if prev: p.drawLine(prev, cur)
                prev = cur
    p.setPen(QColor("#e8dcc3"))
    p.setFont(QFont("Noto Sans CJK SC", 20))
    sample = recipe["sample"].replace("\n", " ")[:110]
    # 手工折行
    wrapped, cur = [], ""
    for ch in sample:
        cur += ch
        if p.fontMetrics().horizontalAdvance(cur) > W - 112:
            wrapped.append(cur); cur = ""
    if cur: wrapped.append(cur)
    y = 452
    for ln in wrapped[:3]:
        p.drawText(56, y, ln); y += 32
    p.setPen(QColor("#8a7a63"))
    p.setFont(QFont("Noto Sans CJK SC", 18))
    p.drawText(56, H - 34, "普通人训练模型太专业？咱们给你造了个炉子。免费 · 不联网 · Omega World 第 3 关的真家伙")
    p.end()
    img.save(path, "PNG")
    return path

# ---------- 主窗口 ----------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{VERSION}")
        self.resize(980, 760)
        self.setAcceptDrops(True)
        self.worker = None
        self.model = self.vocab = self.stoi = self.recipe = None
        self.source_name = "粘贴文本"

        root = QWidget()
        lay = QVBoxLayout(root)
        title = QLabel("炼丹炉")
        title.setFont(QFont("Noto Sans CJK SC", 30, QFont.Bold))
        sub = QLabel("普通人训练模型太专业？咱们给你造了个炉子。把文字拖进来，选火候，点火——几分钟后，你有一颗只属于你的丹。")
        sub.setWordWrap(True)
        lay.addWidget(title); lay.addWidget(sub)

        # 料
        box = QGroupBox("① 备料：拖文件进来 / 粘贴文字 / 选内置样本")
        bl = QVBoxLayout(box)
        srow = QHBoxLayout()
        for name, fn, prompt in SAMPLES:
            b = QPushButton(f"样本：{name}")
            b.clicked.connect(lambda _=False, n=name, f=fn, pr=prompt: self.load_sample(n, f, pr))
            srow.addWidget(b)
        open_btn = QPushButton("打开文本文件…")
        open_btn.clicked.connect(self.open_file)
        srow.addWidget(open_btn); srow.addStretch(1)
        self.char_label = QLabel("还没放料")
        srow.addWidget(self.char_label)
        bl.addLayout(srow)
        self.text_edit = QTextEdit()
        self.text_edit.setPlaceholderText("把日记、小说、歌词、聊天记录、古籍……粘贴到这里，或把 .txt 文件拖进窗口。料越集中、越干净，味道越像。至少几千字。")
        self.text_edit.textChanged.connect(self._update_chars)
        bl.addWidget(self.text_edit)
        lay.addWidget(box, 3)

        # 火候 + 点火
        fbox = QGroupBox("② 选火候，点火")
        fl = QHBoxLayout(fbox)
        self.fire_group = QButtonGroup(self)
        for i, (key, cfg) in enumerate(core.FIRES.items()):
            rb = QRadioButton(cfg["label"])
            rb.setProperty("fire", key)
            if i == 0: rb.setChecked(True)
            self.fire_group.addButton(rb)
            fl.addWidget(rb)
        fl.addWidget(QLabel("样例开头："))
        self.prompt_edit = QLineEdit()
        self.prompt_edit.setPlaceholderText("可空，如：子曰")
        self.prompt_edit.setMaximumWidth(160)
        fl.addWidget(self.prompt_edit)
        self.fire_btn = QPushButton("🔥 点火开炉")
        self.fire_btn.setMinimumHeight(40)
        self.fire_btn.clicked.connect(self.start_train)
        self.stop_btn = QPushButton("停火")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_train)
        fl.addWidget(self.fire_btn); fl.addWidget(self.stop_btn)
        lay.addWidget(fbox)

        self.progress = QProgressBar()
        self.progress.setFormat("还没点火")
        lay.addWidget(self.progress)
        self.curve = LossCurve()
        lay.addWidget(self.curve)

        # 出丹
        obox = QGroupBox("③ 出丹样例（开炉前 → 出丹后）与试吃")
        ol = QVBoxLayout(obox)
        self.out_edit = QTextEdit()
        self.out_edit.setReadOnly(True)
        self.out_edit.setPlaceholderText("出丹后这里显示样例对照。老实话：它学的是味道，不是知识；语义会胡说，格式和腔调是真的像。")
        ol.addWidget(self.out_edit)
        trow = QHBoxLayout()
        trow.addWidget(QLabel("试吃开头："))
        self.taste_edit = QLineEdit()
        self.taste_edit.setPlaceholderText("给个开头，看它接着说")
        trow.addWidget(self.taste_edit)
        taste_btn = QPushButton("尝一口")
        taste_btn.clicked.connect(self.taste)
        trow.addWidget(taste_btn)
        lay.addWidget(obox, 2)
        lay.addLayout(trow)

        # 导出
        erow = QHBoxLayout()
        self.export_btn = QPushButton("导出丹 + 丹方…")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export_dan)
        self.share_btn = QPushButton("导出分享图 PNG…")
        self.share_btn.setEnabled(False)
        self.share_btn.clicked.connect(self.export_share)
        erow.addWidget(self.export_btn); erow.addWidget(self.share_btn); erow.addStretch(1)
        erow.addWidget(QLabel(f"v{VERSION} · 不联网 · 文字不出你的电脑"))
        lay.addLayout(erow)
        self.setCentralWidget(root)
        self.setStyleSheet("""
            QMainWindow, QWidget { background:#1e1913; color:#e8dcc3; font-family:'Noto Sans CJK SC'; }
            QGroupBox { border:1px solid #4a3d2c; border-radius:8px; margin-top:10px; padding-top:8px; }
            QGroupBox::title { color:#e08a3c; }
            QTextEdit, QLineEdit { background:#171310; border:1px solid #4a3d2c; border-radius:6px; padding:6px; }
            QPushButton { background:#3a2c1c; border:1px solid #6b543a; border-radius:6px; padding:7px 14px; }
            QPushButton:hover { background:#4a3823; }
            QPushButton:disabled { color:#7a6c55; }
            QProgressBar { border:1px solid #4a3d2c; border-radius:6px; text-align:center; height:22px; }
            QProgressBar::chunk { background:#e08a3c; border-radius:5px; }
        """)

    # ---- 料 ----
    def _update_chars(self):
        n = len(self.text_edit.toPlainText())
        self.char_label.setText(f"已放料 {n:,} 字" if n else "还没放料")

    def load_sample(self, name, fn, prompt):
        path = resource_path("samples", fn)
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except OSError as e:
            QMessageBox.warning(self, "样本没找到", str(e)); return
        self.text_edit.setPlainText(text)
        self.source_name = f"内置样本·{name}"
        if not self.prompt_edit.text():
            self.prompt_edit.setText(prompt)
        self.taste_edit.setText(prompt)

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开文本文件", "", "文本 (*.txt *.md);;全部 (*)")
        if path:
            self.load_path(path)

    def load_path(self, path):
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError as e:
            QMessageBox.warning(self, "打不开", str(e)); return
        self.text_edit.setPlainText(text)
        self.source_name = os.path.basename(path)

    def dragEnterEvent(self, ev: QDragEnterEvent):
        if ev.mimeData().hasUrls() or ev.mimeData().hasText():
            ev.acceptProposedAction()

    def dropEvent(self, ev: QDropEvent):
        md = ev.mimeData()
        if md.hasUrls():
            for url in md.urls():
                if url.isLocalFile():
                    self.load_path(url.toLocalFile())
                    break
        elif md.hasText():
            self.text_edit.setPlainText(md.text())
            self.source_name = "拖入文本"

    # ---- 训练 ----
    def start_train(self):
        raw = self.text_edit.toPlainText()
        if len(raw.strip()) < 500:
            QMessageBox.information(self, "料不够", "至少给几千字。没材料就先点一个内置样本试试。")
            return
        fire = self.fire_group.checkedButton().property("fire")
        self.curve.clear()
        self.out_edit.clear()
        self.fire_btn.setEnabled(False); self.stop_btn.setEnabled(True)
        self.export_btn.setEnabled(False); self.share_btn.setEnabled(False)
        self.progress.setValue(0); self.progress.setFormat("备料中…")
        self.worker = TrainWorker(raw, fire, self.prompt_edit.text().strip(), self.source_name)
        self.worker.progress.connect(self.on_progress)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.stopped.connect(self.on_stopped)
        self.worker.start()

    def stop_train(self):
        if self.worker:
            self.worker.stop()
            self.progress.setFormat("停火中…（这炉不算出丹）")

    def on_progress(self, step, total, train, val):
        self.progress.setMaximum(total); self.progress.setValue(step)
        self.progress.setFormat(f"第 {step}/{total} 步 · 训练 loss {train:.3f} · 验证 loss {val:.3f}")
        self.curve.add(step, train, val)

    def _finish_ui(self):
        self.fire_btn.setEnabled(True); self.stop_btn.setEnabled(False)

    def on_done(self, model, vocab, stoi, recipe):
        self.model, self.vocab, self.stoi, self.recipe = model, vocab, stoi, recipe
        self._finish_ui()
        self.export_btn.setEnabled(True); self.share_btn.setEnabled(True)
        last = recipe["loss_curve"][-1]["val"]
        self.progress.setFormat(f"出丹！用时 {recipe['duration_sec']:.0f} 秒 · 验证 loss {recipe['val_loss_before']:.3f} → {last:.3f}")
        self.out_edit.setPlainText(
            f"【开炉前】{recipe['sample_before']}\n\n【出丹后】{recipe['sample']}\n\n"
            f"料 {recipe['raw_chars']:,} 字 · 字表 {recipe['vocab_size']:,} · 模型 {recipe['n_params']:,} 参数 · "
            f"验证集没参与训练。学的是味道不是知识。")

    def on_failed(self, msg):
        self._finish_ui()
        self.progress.setFormat("没炼成")
        QMessageBox.warning(self, "没炼成", msg)

    def on_stopped(self):
        self._finish_ui()
        self.progress.setFormat("已停火，这炉不算出丹")

    # ---- 试吃 / 导出 ----
    def taste(self):
        if not self.model:
            QMessageBox.information(self, "还没丹", "先点火炼一炉，出丹后再尝。")
            return
        prompt = self.taste_edit.text().strip() or self.recipe["sample_prompt"]
        text = self.model.generate(self.vocab, self.stoi, prompt, n=160, temp=0.8)
        self.out_edit.append(f"\n【试吃「{prompt}」】{text}")

    def export_dan(self):
        if not self.recipe:
            return
        out = QFileDialog.getExistingDirectory(self, "选导出目录（丹+丹方放这里）")
        if not out:
            return
        dan_path = os.path.join(out, "dan.npz")
        core.save_dan(self.model, self.vocab, self.recipe["cfg"], dan_path)
        core.write_danfang(self.recipe, out, dan_path)
        QMessageBox.information(self, "导出好了", f"丹：{dan_path}\n丹方：{os.path.join(out, 'danfang.md')}")

    def export_share(self):
        if not self.recipe:
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存分享图", "liandanlu-share.png", "PNG (*.png)")
        if path:
            make_share_png(self.recipe, path)
            QMessageBox.information(self, "分享图好了", path)

# ---------- 自测（打包后实测用） ----------
def selftest(steps=120):
    path = resource_path("samples", "sample_tangshi.txt")
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    model, vocab, stoi, recipe = core.train_text(
        raw, "small", steps=steps, prompt="床前明月光", source="内置样本·唐诗三百首",
        progress_cb=lambda s, t, tr, va: print(f"  step {s}/{t} train {tr:.3f} val {va:.3f}"))
    out = os.path.join(os.path.expanduser("~"), "liandanlu-selftest-out")
    os.makedirs(out, exist_ok=True)
    dan = os.path.join(out, "dan.npz")
    core.save_dan(model, vocab, recipe["cfg"], dan)
    core.write_danfang(recipe, out, dan)
    share = make_share_png(recipe, os.path.join(out, "share.png"))
    print(f"val {recipe['val_loss_before']:.3f} -> {recipe['loss_curve'][-1]['val']:.3f}")
    print("sample:", recipe["sample"][:80].replace("\n", " "))
    print("exported:", dan, share)
    print("SELFTEST OK v" + VERSION)
    return 0

def main():
    ap = argparse.ArgumentParser(description=f"{APP_NAME} v{VERSION}")
    ap.add_argument("--selftest", action="store_true", help="无界面炼一小炉并导出，验证打包完整")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--screenshot", help="打开窗口截图后退出（测试用）")
    args = ap.parse_args()
    app = QApplication(sys.argv[:1])
    if args.selftest:
        return selftest(args.steps)
    win = MainWindow()
    win.show()
    if args.screenshot:
        win.load_sample(*SAMPLES[1])
        for s, tr, va in [(1, 6.5, 6.6), (100, 5.2, 5.4), (300, 4.6, 4.9), (800, 4.1, 4.5)]:
            win.curve.add(s, tr, va)
        win.progress.setMaximum(800); win.progress.setValue(800)
        win.progress.setFormat("出丹！（截图演示数据）")
        app.processEvents()
        win.grab().save(args.screenshot)
        print("screenshot:", args.screenshot)
        return 0
    return app.exec()

if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""学习轨道查看器：列出课程、点开一课、打勾完成，进度存在 progress.json 里。

用法：python3 track_viewer.py
进度逻辑（load/save/mark_done/unmark）是纯函数，tests/test_track.py
直接测它们；界面只负责显示和点按。
"""
import json
from datetime import datetime
from pathlib import Path

try:  # v22: tkinter 只给独立查看器用；打包版没带也不许拖垮纯函数
    import tkinter as tk
    from tkinter import messagebox
except Exception:  # noqa: BLE001
    tk = None
    messagebox = None

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "lessons.json"
PROGRESS = HERE / "progress.json"


def load_manifest(path=MANIFEST):
    """读 lessons.json：课的顺序、标题、文件、难度、预计时间。"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fresh_progress(lesson_ids):
    return {"lessons": {i: {"done": False, "done_at": None, "note": ""}
                        for i in lesson_ids}}


def load_progress(path=PROGRESS, lesson_ids=None):
    """读 progress.json；文件没有或坏了就从一张白纸开始，不崩。"""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data.get("lessons"), dict):
            raise ValueError("progress.json 格式不对")
        return data
    except (FileNotFoundError, ValueError, json.JSONDecodeError):
        return fresh_progress(lesson_ids or [])


def save_progress(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def mark_done(data, lesson_id, note=""):
    """一课完成：打勾、记时间、存一句观察。"""
    data.setdefault("lessons", {}).setdefault(lesson_id, {})
    data["lessons"][lesson_id].update({
        "done": True,
        "done_at": datetime.now().isoformat(timespec="seconds"),
        "note": (note or "").strip(),
    })
    return data


def unmark(data, lesson_id):
    """取消完成：勾去掉，时间清掉，观察留着。"""
    data.setdefault("lessons", {}).setdefault(lesson_id, {})
    data["lessons"][lesson_id].update({"done": False, "done_at": None})
    return data


class App(tk.Tk if tk is not None else object):
    def __init__(self, manifest_path=MANIFEST, progress_path=PROGRESS):
        super().__init__()
        self.title("学习轨道 · 用 AI 做产品")
        self.geometry("900x600")
        self.manifest_path = Path(manifest_path)
        self.progress_path = Path(progress_path)
        self.root = self.manifest_path.parent
        self.manifest = load_manifest(self.manifest_path)
        self.lessons = self.manifest["lessons"]
        self.progress = load_progress(
            self.progress_path, [l["id"] for l in self.lessons])
        for l in self.lessons:
            self.progress.setdefault("lessons", {}).setdefault(
                l["id"], {"done": False, "done_at": None, "note": ""})
        self.current = 0
        self._build()
        self.refresh_list()
        self.select(0)

    def _build(self):
        top = tk.Frame(self)
        top.pack(fill="x", padx=10, pady=8)
        self.status_var = tk.StringVar()
        tk.Label(top, textvariable=self.status_var,
                 font=("", 13, "bold")).pack(side="left")
        tk.Label(top, text="每课做完能验证，不是读完就完。",
                 fg="gray").pack(side="left", padx=10)

        main = tk.Frame(self)
        main.pack(fill="both", expand=True, padx=10)
        self.listbox = tk.Listbox(main, width=38)
        self.listbox.pack(side="left", fill="y")
        self.listbox.bind("<<ListboxSelect>>", self._on_select)
        self.text = tk.Text(main, wrap="word", state="disabled")
        self.text.pack(side="left", fill="both", expand=True, padx=(8, 0))

        bottom = tk.Frame(self)
        bottom.pack(fill="x", padx=10, pady=8)
        tk.Label(bottom, text="你的观察（一句）：").pack(side="left")
        self.note_var = tk.StringVar()
        tk.Entry(bottom, textvariable=self.note_var).pack(
            side="left", fill="x", expand=True, padx=6)
        tk.Button(bottom, text="标记完成",
                  command=self.on_mark_done).pack(side="left")
        tk.Button(bottom, text="取消完成",
                  command=self.on_unmark).pack(side="left", padx=6)

    def _on_select(self, _event=None):
        sel = self.listbox.curselection()
        if sel:
            self.select(sel[0])

    def select(self, index):
        self.current = index
        lesson = self.lessons[index]
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(index)
        path = self.root / lesson["file"]
        try:
            body = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            body = f"课文件找不到了：{path}"
        self.text.config(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", body)
        self.text.config(state="disabled")
        note = self.progress["lessons"][lesson["id"]].get("note", "")
        self.note_var.set(note)

    def refresh_list(self):
        self.listbox.delete(0, "end")
        done = 0
        for l in self.lessons:
            st = self.progress["lessons"][l["id"]]
            mark = "✓" if st["done"] else "○"
            done += bool(st["done"])
            self.listbox.insert(
                "end", f"{mark} 第 {l['id']} 课 {l['title']}（{l['level']}）")
        self.status_var.set(f"已完成 {done}/{len(self.lessons)}")

    def on_mark_done(self):
        lesson = self.lessons[self.current]
        mark_done(self.progress, lesson["id"], self.note_var.get())
        save_progress(self.progress_path, self.progress)
        self.refresh_list()
        self.select(self.current)

    def on_unmark(self):
        lesson = self.lessons[self.current]
        unmark(self.progress, lesson["id"])
        save_progress(self.progress_path, self.progress)
        self.refresh_list()
        self.select(self.current)


def main():
    if tk is None:
        raise SystemExit("tkinter 不可用：请在游戏里打开课程页。")
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()

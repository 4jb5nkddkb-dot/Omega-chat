#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""学习轨道基线测试：清单、课文件、进度、查看器、前三课的实测产物、
第 4 课的诊断核对。

跑法（要带显示，查看器是真窗口）：xvfb-run -a python3 tests/test_track.py
只用标准库，不依赖 pytest。退出码 0 = 全过。
第 4 组（6 项实测产物）只在本机跑得满：产物是做课时在本地跑出来的
示例，不进仓库；仓库里产物缺失时跳过并注明原因，不算失败（2026-12-01
用户决定：跳过那 6 项，注明原因）。
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import track_viewer as tv

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name +
          (f" — {detail}" if detail else ""))


def skip(name, reason):
    """本机产物缺失：跳过并注明原因，不算失败。"""
    RESULTS.append((name, "skip"))
    print(f"SKIP {name} — {reason}")


def probe_duration(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True)
    return float(r.stdout.strip()) if r.returncode == 0 else None


def main():
    # 1. 清单与课文件
    m = tv.load_manifest()
    check("清单有 4 课", len(m["lessons"]) == 4,
          str([l["id"] for l in m["lessons"]]))
    key_cmd = {"01": "video_maker.py", "02": "causal_probe.py",
               "03": "short_video.py", "04": "04-verify.py"}
    for l in m["lessons"]:
        p = HERE / l["file"]
        check(f"课文件存在 {l['id']}", p.is_file(), str(p))
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8")
        check(f"课 {l['id']} 写了关键命令", key_cmd[l["id"]] in text)
        check(f"课 {l['id']} 写了检查", "## 检查" in text)
        check(f"课 {l['id']} 写了常见坑", "## 常见坑" in text)
        check(f"课 {l['id']} 写了观察", "## 你的观察" in text)

    # 2. 进度 round-trip（临时文件，不动真的 progress.json）
    with tempfile.TemporaryDirectory() as td:
        pp = Path(td) / "progress.json"
        data = tv.load_progress(pp, ["01", "02", "03", "04"])
        check("进度缺省全未完成",
              all(not v["done"] for v in data["lessons"].values()))
        tv.mark_done(data, "01", "第一段视频出来了")
        tv.save_progress(pp, data)
        data2 = tv.load_progress(pp)
        check("进度保存后读回还在", data2["lessons"]["01"]["done"] is True)
        check("观察笔记跟着进度走",
              data2["lessons"]["01"]["note"] == "第一段视频出来了")
        check("完成时间记上了", bool(data2["lessons"]["01"]["done_at"]))
        tv.unmark(data2, "01")
        check("取消完成能改回去", data2["lessons"]["01"]["done"] is False)

    # 3. 查看器实测：Xvfb 下真开窗口，点选、打勾、重启
    with tempfile.TemporaryDirectory() as td:
        pp = Path(td) / "progress.json"
        app = tv.App(progress_path=pp)
        app.update_idletasks()
        app.update()
        check("查看器列出 4 课", app.listbox.size() == 4)
        app.select(0)
        app.update()
        check("点开第 1 课能读到正文",
              "第 1 课" in app.text.get("1.0", "end"))
        app.note_var.set("第一段视频出来了")
        app.on_mark_done()
        saved = tv.load_progress(pp)
        check("界面打勾写进进度", saved["lessons"]["01"]["done"] is True)
        check("界面笔记写进进度",
              saved["lessons"]["01"]["note"] == "第一段视频出来了")
        app.destroy()
        app2 = tv.App(progress_path=pp)
        app2.update_idletasks()
        app2.update()
        check("重启后进度还在",
              app2.status_var.get().startswith("已完成 1/4"),
              app2.status_var.get())
        check("重启后列表打勾", app2.listbox.get(0).startswith("✓"))
        app2.destroy()

    # 4. 前三课的实测产物在（按课里的步骤真跑出来的）。
    # 产物缺失时跳过并注明原因，不算失败（见文件头）。
    SKIP_WHY = "本机产物不在仓库里（做课时跑出来的示例，见 README“你的作品放在哪”）"
    vids = sorted((HERE / "my-videos").glob("*.mp4"))
    if not vids:
        skip("第 1 课视频在", SKIP_WHY)
        skip("第 1 课视频 5.0 秒", SKIP_WHY)
    else:
        check("第 1 课视频在",
              vids[0].stat().st_size > 0, vids[0].name)
        check("第 1 课视频 5.0 秒",
              probe_duration(vids[0]) == 5.0,
              str(probe_duration(vids[0])))
    rows = (Path.home() / "workspace/dual_sft/omega_v010/"
            "run_lesson2_q0/causal_probe.jsonl")
    if not rows.is_file():
        skip("第 2 课探针结果 12 行", "探针结果只在开发工作台上有，不进仓库")
    else:
        n_rows = sum(1 for _ in open(rows, encoding="utf-8"))
        check("第 2 课探针结果 12 行", n_rows == 12, f"{n_rows} 行")
    svids = sorted((HERE / "my-shop/videos").glob("*.mp4"))
    if not svids:
        skip("第 3 课视频在", SKIP_WHY)
        skip("第 3 课视频 8.0 秒", SKIP_WHY)
    else:
        check("第 3 课视频在",
              svids[0].stat().st_size > 0, svids[0].name)
        check("第 3 课视频 8.0 秒",
              probe_duration(svids[0]) == 8.0,
              str(probe_duration(svids[0])))
    photos = sorted((HERE / "my-shop/photos").glob("*.jpg"))
    if not photos:
        skip("第 3 课修图两张在", SKIP_WHY)
    else:
        check("第 3 课修图两张在", len(photos) >= 2,
              ", ".join(p.name for p in photos))

    # 5. 第 4 课的诊断核对：课里的核对脚本真跑、真过。
    v = subprocess.run(
        [sys.executable, str(HERE / "lessons/04-verify.py")],
        capture_output=True, text=True)
    check("第 4 课核对脚本跑过", v.returncode == 0, v.stdout.strip().splitlines()[-1] if v.stdout.strip() else v.stderr.strip()[-200:])
    check("第 4 课核对脚本打出三句话结论",
          "记忆是环里地点、随身失败的触发器" in v.stdout
          and "Q3 是权重问题" in v.stdout
          and "门分流假设已证伪" in v.stdout)
    check("第 4 课核对脚本确认 25 条记录",
          "25 条带记忆前缀的记录" in v.stdout)

    failed = [n for n, ok in RESULTS if ok is False]
    skipped = [n for n, ok in RESULTS if ok == "skip"]
    passed = len(RESULTS) - len(failed) - len(skipped)
    print(f"\n{passed}/{len(RESULTS)} 通过，{len(skipped)} 项跳过"
          f"（本机产物不在仓库里，见 tests/test_track.py 第 4 组）")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()

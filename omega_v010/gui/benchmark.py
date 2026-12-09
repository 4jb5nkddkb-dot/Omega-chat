#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型成绩单：每次内核自动跑完记一条（benchmark_results.json）。

只记游戏里实测到的数：提供方+模型、时间、跑到的步数、答对数、
各题型 Q0-Q3 的答对/问到数。不编造，不搬训练侧的探针/因果分。
文件和 player_progress.json 同目录，离线保存，不上传。
"""
import json
from pathlib import Path

RESULTS_FILE = "benchmark_results.json"


def load_results(path):
    """读成绩文件；没有、坏了、格式不对都当空表，不报错。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {"version": 1, "runs": []}
    if not isinstance(data, dict) or not isinstance(data.get("runs"), list):
        return {"version": 1, "runs": []}
    return {"version": 1, "runs": data["runs"]}


def save_results(path, data):
    """原子写（tmp + 换名），不留半截文件。"""
    path = Path(path)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2))
    Path(tmp).replace(path)


def append_run(path, record):
    """追加一条，返回追加后的全部记录。"""
    data = load_results(path)
    data["runs"].append(record)
    save_results(path, data)
    return data["runs"]


def best_by_model(runs):
    """每模型最好的一条：答对数最多；相同取最晚的一条。"""
    best = {}
    for r in runs:
        key = r.get("model", "?")
        cur = best.get(key)
        if cur is None or (r.get("correct", 0), r.get("time", "")) >= (
                cur.get("correct", 0), cur.get("time", "")):
            best[key] = r
    return best


def auto_runs(runs):
    """自动跑（12 步循环）的记录：考场卷子（kind exam）不算进来，
    两张表尺度不同（X/12 和 X/24），不混在一张成绩单里。"""
    return [r for r in runs if r.get("kind", "auto") == "auto"]


def exam_runs(runs):
    """考场卷子的记录（模型考 + 人考都在里面，provider 区分）。"""
    return [r for r in runs if r.get("kind") == "exam"]


def _q_part(record, qi):
    q = record.get("q") or {}
    v = q.get(str(qi)) or q.get(qi) or [0, 0]
    try:
        correct, asked = int(v[0]), int(v[1])
    except Exception:
        correct, asked = 0, 0
    return f"Q{qi} {correct}/{asked}" if asked else f"Q{qi} —"


def format_record_line(record):
    """一行写一条跑分：模型 · 时间 · 循环 X/Y · Q0-Q3。"""
    qs = "、".join(_q_part(record, i) for i in range(4))
    return (f"{record.get('model', '?')} · {record.get('time', '?')} · "
            f"循环 {record.get('correct', 0)}/{record.get('steps', 0)} · {qs}")

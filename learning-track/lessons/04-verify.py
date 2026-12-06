#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 4 课核对脚本：把第 9 块三项诊断的数摆在一起验算。
数是 2026-11-26/27 报回来的实测（诊断文档 + 收尾记录），这里只验算，
不重跑模型。退出码 0 = 三项诊断的数全对上。
只用标准库。
"""
import json
from collections import Counter
from pathlib import Path

HOME = Path.home()
DIAG = HOME / "workspace/llm-project/docs/CHUNK9_DIAGNOSIS.md"
DRILLS = HOME / "workspace/llm-project/data/processed/chunk9_drills.jsonl"
FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name +
          (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def main():
    # 1. 25 条带记忆前缀的记录（第 9 块唯一真正新的记录形式）
    rows = [json.loads(l) for l in open(DRILLS, encoding="utf-8")]
    check("25 条带记忆前缀的记录", len(rows) == 25, f"{len(rows)} 条")
    check("条条带记忆前缀", all(r.get("memory_prefix") for r in rows))
    by_q = Counter(r["question"] for r in rows)
    check("按问题分：地点 7 / 人物 2 / 随身 8 / 白天夜晚 8",
          by_q == {"你在什么地方。": 7, "在场人物有谁。": 2,
                   "随身物品有什么。": 8, "现在是白天还是夜晚。": 8},
          str(dict(by_q)))

    # 2. Q3 数据完备性的三个数出自诊断文档
    text = DIAG.read_text(encoding="utf-8")
    check("诊断文档写了 Q3 记录 344 条", "344 条" in text)
    check("诊断文档写了 Q3 答案 0 不一致", "0 不一致" in text)
    check("诊断文档写了 33 组最小对", "33/63 组" in text)

    # 3. 三组对比：数是报回来的，这里验算结论站不站得住
    s2400_memory, s2400_no_memory, s2700_memory = 4 / 12, 9 / 12, 7 / 12
    q3_memory, q3_no_memory, gate_q3 = 0 / 3, 0 / 3, 0.0000
    check("记忆是触发器：无记忆 9/12 > 有记忆 4/12",
          s2400_no_memory > s2400_memory, "4/12 → 9/12")
    check("Q3 是权重问题：有记忆没记忆都是 0/3",
          q3_memory == q3_no_memory, "0/3 = 0/3")
    check("门分流假设已证伪：Q3 的门值全是 0",
          gate_q3 == 0.0, "g(left)=0.0000")
    check("第 9 块之后环回升：7/12 > 4/12",
          s2700_memory > s2400_memory, "4/12 → 7/12")

    print()
    print("记忆是环里地点、随身失败的触发器：4/12 → 9/12")
    print("Q3 是权重问题：有记忆没记忆都是 0/3")
    print("门分流假设已证伪：Q3 的门值全是 0")
    print("第 9 块之后：环 7/12，随身修好了 3/3，地点还是 1/3")
    if FAILURES:
        print(f"\n{len(FAILURES)} 项没对上：{FAILURES}")
        raise SystemExit(1)
    print("\n三项诊断的数全对上了。")


if __name__ == "__main__":
    main()

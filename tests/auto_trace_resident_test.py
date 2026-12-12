#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐歩偏离判定 + 常驻游戏场三节奏的确定性替身测试（不需 Qt）。

运行：python3 tests/auto_trace_resident_test.py
"""
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "omega_v010" / "gui"))

import auto_trace as at
import benchmark as bm
import resident_arena as ra


def snap(loc="取经路", carried=(), present=("唐僧",), dn="白天", step=0):
    return {"location": loc, "present": list(present), "visible": [],
            "carried": list(carried), "day_night": dn, "time_step": step}


def test_judge_rules():
    assert at.judge_step("noop", "[noop]", 0.0, "noop",
                         snap(), snap())[0] == "原地"
    assert at.judge_step("observe", "[observe] 你在什么地方。", 1.0, "",
                         snap(), snap())[0] == "有害"
    assert at.judge_step("observe", "[observe] 你在什么地方。", 0.0, "",
                         snap(), snap(loc="花果山"))[0] == "有害"
    assert at.judge_step("explore", "[explore] 去南海", 0.0, "",
                         snap(), snap(loc="南海", step=1))[0] == "推进"
    trace = [at.build_trace_row(i, "observe", "[observe] 你在什么地方。",
                                0.0 if i != 5 else 1.0, "", snap(), snap())
             for i in range(1, 13)]
    assert at.first_deviation(trace) == 5
    assert at.trace_counts(trace) == {"推进": 11, "原地": 0, "有害": 1}
    assert sum(r["correct"] for r in trace) == 11
    # 旧记录无逐歩数据：明说，不补造
    assert at.trace_summary(None) == "无逐歩数据"
    cmp_text = at.format_trace_comparison(
        {"model": "新", "time": "t", "steps": 12, "correct": 11,
         "step_trace": trace},
        {"model": "旧", "time": "t0", "steps": 12, "correct": 9})
    assert "第 5 步｜有害｜无逐歩数据" in cmp_text


def perfect(prompt, max_new):
    loc = re.search(r"你在([^。]+)。", prompt).group(1)
    carried = prompt.split("随身物品")[1].split("。")[0]
    if "蟠桃" in carried:
        return "《移动》南海】"
    if loc == "花果山":
        return "《拾取》蟠桃】"
    return "《移动》花果山】"


def test_resident_three_speeds():
    results = ra.run_all_speeds(perfect)
    for speed in ra.SPEEDS:
        r = results[speed]
        assert r["completed"] and r["turns"] == 3, (speed, r)
        assert r["late"] == 0 and r["wrong"] == 0
    assert results["paused"]["ticks"] == 0
    assert results["half"]["ticks"] == 1
    assert results["normal"]["ticks"] == 2
    record = ra.build_record("stub", "perfect-stub", results,
                             "2026-12-11 20:00")
    assert record["kind"] == "resident" and record["late_total"] == 0
    line = bm.format_resident_line(record)
    assert "暂停 完成" in line and "半速 完成" in line \
        and "常速 完成" in line


def test_resident_late_is_own_category():
    def slow(prompt, max_new):
        time.sleep(0.12)
        return perfect(prompt, max_new)

    r = ra.run_speed(slow, "normal",
                     config={"tick_seconds": 0.05, "deadline": 0.05,
                             "max_ticks": 3})
    assert r["late"] == 2 and r["wrong"] == 0 and not r["completed"]
    assert [row["category"] for row in r["rows"]] == ["迟到", "迟到"]
    assert "取经路" in r["rows"][-1]["after"]  # 迟到行动未执行


def test_resident_wrong_and_stationary():
    seq = iter(["《移动》天宫】", "《查看》】", "《移动》花果山】",
                "《拾取》蟠桃】", "《移动》南海】"])
    r = ra.run_speed(lambda p, m: next(seq), "paused")
    assert r["completed"] and r["wrong"] == 1 and r["stationary"] == 1
    assert r["late"] == 0
    assert [row["category"] for row in r["rows"]] == \
        ["做错", "原地", "推进", "推进", "推进"]


if __name__ == "__main__":
    test_judge_rules()
    test_resident_three_speeds()
    test_resident_late_is_own_category()
    test_resident_wrong_and_stationary()
    print("ALL AUTO TRACE + RESIDENT TESTS PASSED")

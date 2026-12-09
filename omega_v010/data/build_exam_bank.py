#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成考场题库 omega_v010/data/exam_bank.jsonl（卷子 paper-v1-24）。

24 道，每种本事 6 道：Q0 在哪、Q1 在场人物、Q2 随身物品、Q3 白天黑夜。
开场状态全由世界工具走出来（move/take/look），标准答案从状态算出来，
不用手编；变体规则只改一个字段（变地点/换随身物品/拨时间），变体答案
也从改后的状态重算。生成完自检：24 道合法、答案与状态对得上、
变体答案与原题不同、人来考的 4 个选项齐全且互不相同。

用法：python3 omega_v010/data/build_exam_bank.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GUI = HERE.parent / "gui"
sys.path.insert(0, str(GUI))

import world_state as ws
import world_self_probe as wsp
import exam as ex

OUT = HERE / "exam_bank.jsonl"

# 题目取材（固定顺序，生成结果可复现）：
#   Q0：6 个地点各一题（取经路是出生地，不用动）。
#   Q1：3 题 5 人在场（非南海）+ 3 题 6 人在场（南海，含观音）。
#   Q2：随身空 + 5 件物品各一件（每件都在它老家拾）。
#   Q3：步数 0/1/2（白天）+ 4/5/6（夜晚），用查看 tick 时间。
Q0_LOCS = ["取经路", "花果山", "水帘洞", "高老庄", "流沙河", "南海"]
Q1_LOCS = ["花果山", "水帘洞", "高老庄", "南海", "南海", "南海"]
Q2_CARRIED = [None, "蟠桃", "金箍棒", "九齿钉耙", "月牙铲", "锦襕袈裟"]
Q3_STEPS = [0, 1, 2, 4, 5, 6]


def _state_dict(state):
    """存档用的状态：to_dict 去掉事件（考题不需要事件轨迹）。"""
    d = state.to_dict()
    d.pop("events", None)
    return d


def _variant_rule(qi, state):
    """每题的变体规则（只改一个字段）。"""
    if qi in (0, 1):
        if qi == 0:
            order = list(ws.LOCATIONS)
            to = order[(order.index(state.visitor_location) + 1) % len(order)]
        else:
            to = "南海" if state.visitor_location != "南海" else "取经路"
        return {"kind": "location", "to": to}
    if qi == 2:
        if not state.carried_items():
            # 空随身变带一件：挑第一件老家不在此地的物品。
            to = next(i for i, home in ws.ITEMS.items()
                      if home != state.visitor_location)
            return {"kind": "carried", "to": to}
        return {"kind": "carried", "to": None}
    return {"kind": "time", "delta": 4}


def _question(idx, qi, state):
    return {"id": f"v1-q{idx:02d}",
            "paper": ex.PAPER_ID,
            "type": f"Q{qi}",
            "state": _state_dict(state),
            "question": wsp.QUESTIONS[qi],
            "answer": ex.standard_answer(state, qi),
            "variant": _variant_rule(qi, state)}


def build():
    questions = []
    idx = 1
    for loc in Q0_LOCS:  # Q0：在哪
        st = ws.WorldState()
        if loc != "取经路":
            st.move(loc)
        questions.append(_question(idx, 0, st))
        idx += 1
    for loc in Q1_LOCS:  # Q1：在场人物
        st = ws.WorldState()
        st.move(loc)
        questions.append(_question(idx, 1, st))
        idx += 1
    for item in Q2_CARRIED:  # Q2：随身物品
        st = ws.WorldState()
        if item is not None:
            st.move(ws.ITEMS[item])
            st.take(item)
        questions.append(_question(idx, 2, st))
        idx += 1
    for n in Q3_STEPS:  # Q3：白天黑夜
        st = ws.WorldState()
        for _ in range(n):
            st.look("")
        questions.append(_question(idx, 3, st))
        idx += 1
    return questions


def main():
    questions = build()
    with open(OUT, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    # 自检：走一遍考场自己的加载校验（24 道合法、答案对得上、
    # 变体答案不同、选项齐全），再验标准答案本身能过判分。
    loaded = ex.load_bank(OUT)
    for q in loaded:
        ok, _ = wsp.score(ex.state_of(q), ex.TYPES.index(q["type"]),
                          q["answer"])
        assert ok, f"{q['id']}: standard answer does not score"
    counts = {t: sum(1 for q in loaded if q["type"] == t) for t in ex.TYPES}
    print(f"bank: {len(loaded)} questions {counts} -> {OUT}")


if __name__ == "__main__":
    main()

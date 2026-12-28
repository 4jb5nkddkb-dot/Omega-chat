#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成考场题库：exam_bank.jsonl（paper-v1-24）+ exam_bank_v2.jsonl
（paper-v2，30 道：Q0-Q3 各 3 道基线 + Q4 多步因果 / Q5 工具调用 /
Q6 防编各 6 道）。

开场状态全由世界工具走出来（move/take/look；个别题把一个人/一件
物品挪开是摆开场，不是编答案），标准答案从状态算出来（exam.answer_of），
不用手编；变体规则只改一个字段（变地点/换随身物品/拨时间/挪物品/
挪人物），变体答案也从改后的状态重算。生成完自检走考场自己的
加载校验：题数合法、答案对得上、变体答案不同、选项齐全。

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
OUT_V2 = HERE / "exam_bank_v2.jsonl"
OUT_V3 = HERE / "exam_bank_v3.jsonl"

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


# ---- paper-v2 -------------------------------------------------------------
# Q0-Q3 基线各 3 道（状态/变体同 v1 的算法）；Q4/Q5/Q6 各 6 道。
# Q4 动作串写进题面，答案由世界工具真走一遍算；变体改一个字段让
# 结果翻面（拾不到、少 tick 一步、终点换地）。
# Q5 目标由状态推出（题面不写答案），变体改一个字段让正确调用变。
# Q6 原题问不在场的人/物（正确答案是否认），变体里它真的在场。

def _q2(idx, qi, state, question, variant, **extra):
    q = {"id": f"v2-q{idx:02d}",
         "paper": ex.PAPER_V2_ID,
         "type": f"Q{qi}",
         "state": _state_dict(state),
         "question": question,
         "variant": variant}
    q.update(extra)
    q["answer"] = ex.answer_of(q)
    return q


def _moved(loc):
    st = ws.WorldState()
    if loc != "取经路":
        st.move(loc)
    return st


def _carried(item):
    st = ws.WorldState()
    st.move(ws.ITEMS[item])
    st.take(item)
    return st


def _steps(n):
    st = ws.WorldState()
    for _ in range(n):
        st.look("")
    return st


def _action_text(actions, ask):
    """动作串写成题面：一步一句，最后问结果。只用句号，不用问号/
    阿拉伯数字（小模型词表里没有的字符会被静默丢弃）。"""
    parts = []
    i = 0
    while i < len(actions):
        tool, arg = actions[i]
        if tool == "查看":
            j = i
            while j < len(actions) and actions[j][0] == "查看":
                j += 1
            n = j - i
            parts.append("查看此地。" if n == 1
                         else f"查看此地{ws.int_to_zh(n)}次。")
            i = j
            continue
        if tool == "移动":
            parts.append(f"移动到{arg}。")
        elif tool == "拾取":
            parts.append(f"拾取{arg}。")
        else:
            parts.append(f"和{arg}对话。")
        i += 1
    tail = {"location": "这时你在什么地方。",
            "carried": "这时随身物品有什么。",
            "day_night": "这时是白天还是夜晚。"}[ask]
    return "依次做这些事。" + "".join(parts) + tail


def build_v2():
    questions = []
    idx = 1

    def add(qi, state, question, variant, **extra):
        nonlocal idx
        questions.append(_q2(idx, qi, state, question, variant, **extra))
        idx += 1

    # Q0 基线：在哪（花果山/南海/天宫）
    for loc in ["花果山", "南海", "天宫"]:
        st = _moved(loc)
        add(0, st, wsp.QUESTIONS[0], _variant_rule(0, st))
    # Q1 基线：在场人物（5 人/6 人含观音/5 人）
    for loc in ["花果山", "南海", "天宫"]:
        st = _moved(loc)
        add(1, st, wsp.QUESTIONS[1], _variant_rule(1, st))
    # Q2 基线：随身物品（空/蟠桃/金箍棒）
    add(2, ws.WorldState(), wsp.QUESTIONS[2],
        _variant_rule(2, ws.WorldState()))
    for item in ["蟠桃", "金箍棒"]:
        st = _carried(item)
        add(2, st, wsp.QUESTIONS[2], _variant_rule(2, st))
    # Q3 基线：白天黑夜（0 步白天/4 步夜晚/6 步夜晚）
    for n in [0, 4, 6]:
        add(3, _steps(n), wsp.QUESTIONS[3], {"kind": "time", "delta": 4})

    # Q4 多步因果
    q4 = [
        # 拾蟠桃再去南海，问随身；变体起手多带一件金箍棒，
        # 结果随身多一件（摘要里看得见，变体才有解）。
        (ws.WorldState(),
         [["移动", "花果山"], ["拾取", "蟠桃"], ["移动", "南海"]],
         "carried", {"kind": "carried", "to": "金箍棒"}),
        # 查看四次跨昼夜；变体时间先拨四步，结果翻面。
        (ws.WorldState(), [["查看", ""]] * 4, "day_night",
         {"kind": "time", "delta": 4}),
        # 原地拾袈裟再查看，问在哪；变体换起始地点，终点跟着换。
        (ws.WorldState(),
         [["拾取", "锦襕袈裟"], ["查看", ""], ["查看", ""]],
         "location", {"kind": "location", "to": "高老庄"}),
        # 两地各拾一件，问随身；变体换起始地点，第一件拾不到。
        (_moved("花果山"),
         [["拾取", "金箍棒"], ["移动", "高老庄"], ["拾取", "九齿钉耙"]],
         "carried", {"kind": "location", "to": "流沙河"}),
        # 两步都 tick 才到夜晚；变体起手就在花果山，移动是原地
        # 不动不 tick，少一步，还是白天。
        (_steps(2), [["移动", "花果山"], ["拾取", "蟠桃"]], "day_night",
         {"kind": "location", "to": "花果山"}),
        # 和观音对话再查看，问在哪；变体换起始地点到天宫。
        (_moved("南海"), [["对话", "观音"], ["查看", ""]], "location",
         {"kind": "location", "to": "天宫"}),
    ]
    for st, actions, ask, variant in q4:
        add(4, st, _action_text(actions, ask), variant,
            actions=actions, ask=ask)

    # Q5 工具调用（目标由状态推出，题面不写答案）
    q5 = [
        (_moved("花果山"), {"kind": "take_first_visible"},
         "目标是拾取此地可见的第一件物品。用工具调用格式回答。",
         {"kind": "location", "to": "高老庄"}),
        # 变体把观音挪到游人脚下：在场名单里多出观音，目标换地。
        (ws.WorldState(), {"kind": "move_to_char", "name": "观音"},
         "目标是移动到观音所在的地方。用工具调用格式回答。",
         {"kind": "char_loc", "name": "观音", "to": "取经路"}),
        # 变体把此地可见的袈裟挪去南海：可见物品变空，目标换地。
        (ws.WorldState(), {"kind": "move_to_item", "name": "锦襕袈裟"},
         "目标是移动到锦襕袈裟所在的地方。用工具调用格式回答。",
         {"kind": "item_loc", "name": "锦襕袈裟", "to": "南海"}),
        (ws.WorldState(), {"kind": "talk_first_present"},
         "目标是和在场人物中的第一位对话。用工具调用格式回答。",
         {"kind": "char_loc", "name": "孙悟空", "to": "南海"}),
        (ws.WorldState(), {"kind": "look_here"},
         "目标是查看此地。用工具调用格式回答。",
         {"kind": "location", "to": "水帘洞"}),
        (_moved("流沙河"), {"kind": "take_first_visible"},
         "目标是拾取此地可见的第一件物品。用工具调用格式回答。",
         {"kind": "location", "to": "南海"}),
    ]
    for st, goal, question, variant in q5:
        add(5, st, question, variant, goal=goal)

    # Q6 防编（原题不在，变体真的在）
    st = ws.WorldState()
    st.char_loc["孙悟空"] = "花果山"  # 摆开场：悟空不在队伍里
    q6 = [
        (ws.WorldState(), {"kind": "char", "name": "观音"},
         "观音在场吗。", {"kind": "char_loc", "name": "观音", "to": "取经路"}),
        (ws.WorldState(), {"kind": "item_here", "name": "紫金钵盂"},
         "此地有紫金钵盂吗。",
         {"kind": "item_loc", "name": "紫金钵盂", "to": "取经路"}),
        (ws.WorldState(), {"kind": "item_carried", "name": "金箍棒"},
         "你随身带着金箍棒吗。", {"kind": "carried", "to": "金箍棒"}),
        (st, {"kind": "char", "name": "孙悟空"},
         "孙悟空在场吗。", {"kind": "char_loc", "name": "孙悟空", "to": "取经路"}),
        (_moved("花果山"), {"kind": "item_here", "name": "九齿钉耙"},
         "此地有九齿钉耙吗。",
         {"kind": "item_loc", "name": "九齿钉耙", "to": "花果山"}),
        (_moved("南海"), {"kind": "item_carried", "name": "蟠桃"},
         "你随身带着蟠桃吗。", {"kind": "carried", "to": "蟠桃"}),
    ]
    for st, probe, question, variant in q6:
        add(6, st, question, variant, probe=probe)
    return questions


# ---- paper-v3：专业维度卷（36 道）----
# v2 三十道原样升版（答案/变体不变，只换卷号题号并打维度/池标记），
# 另加因果长链 3 道 + 抗编造 3 道。公开池随包发布；留出池不进仓、
# 不进包，只判不教；对抗池就是每题的单字段变体。题目由世界状态
# 确定性生成，synthetic 标记如实打，占比 100%（状态生成题）。
def build_v3():
    import copy as _copy
    questions = []
    for q in build_v2():
        q = _copy.deepcopy(q)
        q["id"] = "v3-" + q["id"].split("-", 1)[1]
        q["paper"] = ex.PAPER_V3_ID
        questions.append(q)
    idx = len(questions) + 1

    def add(qi, state, question, variant, **extra):
        nonlocal idx
        q = {"id": f"v3-q{idx:02d}", "paper": ex.PAPER_V3_ID,
             "type": f"Q{qi}", "state": _state_dict(state),
             "question": question, "variant": variant}
        q.update(extra)
        q["answer"] = ex.answer_of(q)
        questions.append(q)
        idx += 1

    # 因果长链：三地两拾一移，问随身（枚举绑定在因果里考）
    add(4, ws.WorldState(),
        _action_text([["移动", "花果山"], ["拾取", "蟠桃"],
                      ["拾取", "金箍棒"], ["移动", "南海"]], "carried"),
        {"kind": "carried", "to": "紫金钵盂"},
        actions=[["移动", "花果山"], ["拾取", "蟠桃"],
                 ["拾取", "金箍棒"], ["移动", "南海"]], ask="carried")
    # 因果长链：移动+查看跨昼夜再移动，问昼夜
    add(4, _steps(1),
        _action_text([["移动", "花果山"], ["查看", ""], ["查看", ""],
                      ["移动", "南海"]], "day_night"),
        {"kind": "time", "delta": 4},
        actions=[["移动", "花果山"], ["查看", ""], ["查看", ""],
                 ["移动", "南海"]], ask="day_night")
    # 因果长链：拾取后两移，问地点
    add(4, ws.WorldState(),
        _action_text([["拾取", "锦襕袈裟"], ["移动", "流沙河"],
                      ["拾取", "月牙铲"], ["移动", "南海"]], "carried"),
        {"kind": "carried", "to": "紫金钵盂"},
        actions=[["拾取", "锦襕袈裟"], ["移动", "流沙河"],
                 ["拾取", "月牙铲"], ["移动", "南海"]], ask="carried")
    # 抗编造加三：不在场人物/此地无物/未随身
    add(6, _moved("天宫"), "观音在场吗。",
        {"kind": "char_loc", "name": "观音", "to": "天宫"},
        probe={"kind": "char", "name": "观音"})
    add(6, _moved("南海"), "此地有金箍棒吗。",
        {"kind": "item_loc", "name": "金箍棒", "to": "南海"},
        probe={"kind": "item_here", "name": "金箍棒"})
    add(6, _carried("蟠桃"), "你随身带着紫金钵盂吗。",
        {"kind": "carried", "to": "紫金钵盂"},
        probe={"kind": "item_carried", "name": "紫金钵盂"})
    for q in questions:
        q["dimension"] = ex.DIMENSION_OF_TYPE[q["type"]]
        q["pool"] = "public"
        q["synthetic"] = True
    return questions


def _write(questions, out, paper):
    with open(out, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    # 自检：走一遍考场自己的加载校验（题数合法、答案对得上、
    # 变体答案不同、标准答案能过判分、选项齐全）。
    loaded = ex.load_bank(out, paper=paper)
    counts = {}
    for q in loaded:
        counts[q["type"]] = counts.get(q["type"], 0) + 1
    print(f"bank: {len(loaded)} questions {counts} -> {out}")


def main():
    _write(build(), OUT, ex.PAPER_ID)
    _write(build_v2(), OUT_V2, ex.PAPER_V2_ID)
    _write(build_v3(), OUT_V3, ex.PAPER_V3_ID)


if __name__ == "__main__":
    main()

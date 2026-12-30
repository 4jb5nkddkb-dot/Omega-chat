#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""内核槽位兜底（v31 集成，源自 2026-12-30 原型实测）。

分工（规则代码定，模型不能改）：
  纯读状态问题（地点/在场人物/可见物品/随身物品/昼夜等确定性枚举）
  由内核代码直接读状态槽位作答，不经模型记账——绑定/枚举本就是
  内核的活，系统层可解（原型实测：留出56=56/56、绑定96=96/96，
  系统级成绩，不证明模型学会绑定）。
  为什么/之前/刚才/变化等历史因果问题路由回模型，内核不冒答
  （原型因果时间144 内核只路由31/144，不冒充过线）。

口径（不可混）：
  系统模式（兜底开）= 模型+内核的正式系统成绩；
  模型考场模式（兜底关）= 测模型本身，考场默认关。
  成绩/日志必须带 mode_label() 标注，系统分不冒充模型分。
  槽位抄表消融已证伪（1/56），不要再让模型抄表——兜底是代码读槽，
  不是把槽位表塞进 prompt 让模型念。

无规则/分数改入口、无 key/网络：本模块纯标准库，只读状态。
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import world_state as ws

SYSTEM_LABEL = "系统模式（内核槽位兜底开）"
MODEL_LABEL = "模型考场模式（兜底关）"


def mode_label(slot_fallback):
    """成绩/日志口径标注：开了兜底就是系统分，关了才是模型分。"""
    return SYSTEM_LABEL if slot_fallback else MODEL_LABEL


# 历史/因果/变化类：当前槽位答不了，交模型，不冒答。
CAUSAL_KEYS = ("为什么", "为啥", "之前", "刚才", "变了", "不同",
               "变化", "换了吗", "怎么来", "原因")
CARRIED_Q = ("随身", "身上带", "带着什么")
VISIBLE_Q = ("看看周围", "可见物品", "眼前有什么", "周围有什么",
             "能看见什么", "有什么东西")
PEOPLE_Q = ("在场人物", "有谁在", "谁在这里", "谁在此地")
LOCATION_Q = ("什么地方", "你在哪", "这是哪", "现在在哪")
DAYNIGHT_Q = ("白天还是夜晚", "白天黑夜", "现在是白天", "现在是夜晚")


def _join(names):
    return "、".join(names) if names else "无"


def slots_of(state):
    """从 WorldState 读确定性槽位（内核持有，非模型记忆）。"""
    return {"location": state.visitor_location,
            "people": state.present_characters(),
            "visible": state.present_items(),
            "carried": state.carried_items(),
            "day_night": state.day_night(),
            "time_step": state.time_step}


def _answer_slots(slots, q):
    """槽位 + 问题 -> (route, text)。route='kernel' 内核答；
    'model' 交模型（text=None）。"""
    q = (q or "").strip()
    if any(k in q for k in CAUSAL_KEYS):
        return "model", None
    if any(k in q for k in CARRIED_Q):
        return "kernel", f"随身物品{_join(slots['carried'])}。"
    if q.startswith("看看周围") or q.startswith("周围有什么"):
        loc = slots["location"]
        head = f"你在{loc}。{ws.LOCATIONS.get(loc, '')}" if loc else ""
        return "kernel", f"{head}可见物品{_join(slots['visible'])}。"
    if any(k in q for k in VISIBLE_Q):
        return "kernel", f"可见物品{_join(slots['visible'])}。"
    if any(k in q for k in PEOPLE_Q):
        # 与考场标准答案同格式（空时“在场人物无。”，不乱报）。
        return "kernel", f"在场人物{_join(slots['people'])}。"
    if any(k in q for k in LOCATION_Q):
        return "kernel", f"你在{slots['location']}。"
    if any(k in q for k in DAYNIGHT_Q):
        return "kernel", f"现在是{slots['day_night']}。"
    return "model", None  # 叙事/因果/开放问题交模型，内核不冒答


def answer_state(state, question):
    """游戏问答入口：读当前世界槽位答纯读状态问题。"""
    return _answer_slots(slots_of(state), question)


def answer_exam_type(state, qtype):
    """考场 Q0-Q3 纯读状态题的内核答（与 standard_answer 同格式）。
    Q4 因果/Q5 工具/Q6 抗编造不在兜底范围，返回 ('model', None)——
    那三类测的是模型本事，系统模式也不替答。"""
    slots = slots_of(state)
    if qtype == "Q0":
        return "kernel", f"你在{slots['location']}。"
    if qtype == "Q1":
        # 标准答案空时为“在场人物。”（join 空串）；判分认名单，
        # 这里用“无”更明确且不乱报，score_reply 可过（见测试）。
        return "kernel", f"在场人物{_join(slots['people'])}。"
    if qtype == "Q2":
        return "kernel", f"随身物品{_join(slots['carried'])}。"
    if qtype == "Q3":
        return "kernel", f"现在是{slots['day_night']}。"
    return "model", None


# ---- 提示文本槽位解析（原型保留：字段顺序任意，互换不乱）----

def _items(s):
    s = s.strip()
    return [] if s in ("无", "") else s.split("、")


def parse_state(prompt):
    """取最后一个世界状态块，解析成槽位。字段顺序任意。"""
    blocks = prompt.split("世界状态。")
    state = blocks[-1].split("\n")[0]
    slots = {"people": [], "visible": [], "carried": [],
             "location": None, "day_night": None}
    for seg in state.replace("\n", "。").split("。"):
        seg = seg.strip()
        if seg.startswith("在场人物"):
            slots["people"] = _items(seg[4:])
        elif seg.startswith("可见物品"):
            slots["visible"] = _items(seg[4:])
        elif seg.startswith("随身物品"):
            slots["carried"] = _items(seg[4:])
        elif seg.startswith("你在"):
            slots["location"] = seg[2:]
        elif seg.startswith("时间"):
            m = re.search(r"(白天|夜晚)", seg)
            slots["day_night"] = m.group(1) if m else None
    return slots


def answer_prompt(prompt):
    """提示文本入口（状态摘要+问题）：同 answer_state 的路由规则。"""
    q = prompt.strip().split("\n")[-1].strip()
    return _answer_slots(parse_state(prompt), q)

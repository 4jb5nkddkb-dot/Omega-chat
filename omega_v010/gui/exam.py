#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""考场：同一张卷子，人机都考（双向奔赴）。

两张卷子：
  paper-v1-24：24 道，Q0 在哪 / Q1 在场人物 / Q2 随身物品 /
    Q3 白天黑夜，各 6 道。行为与旧版一字不改，旧成绩可比。
  paper-v2：30 道。Q0-Q3 各 3 道作基线，另加三类各 6 道——
    Q4 多步因果（给状态 + 一串动作，问结果状态）、
    Q5 工具调用（给状态 + 目标，必须按《工具》参数】格式发出
    正确调用）、Q6 防编（问状态里不存在的人/物，正确答案是
    明确否认；变体里它真的在场，继续否认就错）。
    v1 已被云端大模型考满（24/24、变体零失效），v2 把天花板
    往上抬：读状态之外，还要推因果、用工具、不编造。

题库在 omega_v010/data/ 下（exam_bank.jsonl / exam_bank_v2.jsonl），
一道题一条记录：编号、类型、开场状态、题目、标准答案、变体规则，
Q4 另带 actions/ask、Q5 另带 goal、Q6 另带 probe。状态与答案都
由题库生成器（build_exam_bank.py）用世界工具走出来再算出来，
不手编；加载时逐条用 answer_of 重算核对。

变体规则两张卷子一样：原题对了才出变体，只改一个字段（变地点 /
换随身物品 / 拨时间 / 挪一件物品 / 挪一个人）；两道都对才算过，
原题对、变体错记一笔 invalid。Q5 的目标由状态推出（此地可见的
第一件物品、观音所在的地方……），所以改一个字段，正确调用就变。
Q6 的变体是陷阱：原题不在场的人/物，变体里真的在场。

判分只认世界事实，不认文采（score_reply 是纯函数，可单测）：
Q0-Q3 沿用 world_self_probe.score；Q4 查结果事实（地点/昼夜以
答案里最后一次断言为准，容忍复述过程；随身查全且不许肯定
没带的东西）；Q5 查工具调用格式与参数，多发一个错调用也算错；
Q6 查明确否认/肯定，肯定不存在者即错，只列名单不表态也错。
云端模型说整句、带解释都能过，编造过不去。

模型跑卷子用“当前选中的提供方”，提示 = 状态摘要 + 题目，
走 Game.generate_clean（不拼记忆示例、不拼世界事件）。人跑卷子
是点选：每题 4 个选项（正确答案 + 3 个同类干扰项，顺序按题号
种子打乱），变体规则和模型一样。
"""
import copy
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import kernel_slot as ks
import world_state as ws
import world_self_probe as wsp

PAPER_ID = "paper-v1-24"          # 旧名保留：默认卷子、旧代码引用
PAPER_V2_ID = "paper-v2"
PAPER_V3_ID = "paper-v3"
BANK_NAME = "exam_bank.jsonl"
TYPES = ("Q0", "Q1", "Q2", "Q3")  # v1 题型（旧代码引用）
ALL_TYPES = ("Q0", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6")
N_PER_TYPE = 6                    # v1 每种 6 道（旧代码引用）
MAX_NEW = 32  # 考题作答和循环里问问题一样，32 新 token

PAPERS = {
    PAPER_ID: {"bank": "exam_bank.jsonl",
               "counts": {"Q0": 6, "Q1": 6, "Q2": 6, "Q3": 6}},
    PAPER_V2_ID: {"bank": "exam_bank_v2.jsonl",
                  "counts": {"Q0": 3, "Q1": 3, "Q2": 3, "Q3": 3,
                             "Q4": 6, "Q5": 6, "Q6": 6}},
    PAPER_V3_ID: {"bank": "exam_bank_v3.jsonl",
                  "counts": {"Q0": 3, "Q1": 3, "Q2": 3, "Q3": 3,
                             "Q4": 9, "Q5": 6, "Q6": 9}},
}
PAPER_LABELS = {
    PAPER_ID: "paper-v1-24 · 24 道 · Q0 在哪 / Q1 在场人物 / "
              "Q2 随身物品 / Q3 白天黑夜，各 6 道。",
    PAPER_V2_ID: "paper-v2 · 30 道 · Q0-Q3 各 3 道基线 + "
                 "Q4 多步因果 / Q5 工具调用 / Q6 防编，各 6 道。",
    PAPER_V3_ID: "paper-v3 · 36 道 · 专业维度卷：状态追踪/时间锚定/"
                 "因果连续/工具调用/抗编造，因果与抗编造加重。",
}

_TOOL_CALL_RE = re.compile(r"《([^》]+)》(.*?)】", re.S)
_TOOLS = ("查看", "移动", "拾取", "对话")


def find_exam_bank(paper=PAPER_ID):
    """找题库文件：开发态在 omega_v010/data/；打进安装包后在
    exe 目录或 _internal 下的 data/（见 omega_world.spec 的 datas）。
    找不到返回 None，考场页只显示一句提示，不崩。"""
    name = PAPERS[paper]["bank"]
    cands = [
        HERE.parent / "data" / name,
        Path(sys.executable).resolve().parent / "data" / name,
        Path(sys.executable).resolve().parent / "_internal" / "data" / name,
        Path.cwd() / "omega_v010" / "data" / name,
    ]
    for c in cands:
        if c.is_file():
            return c
    return None


def _check_state(state):
    """开场状态必须有世界表认得的字段，否则整卷子不认。"""
    if not isinstance(state, dict):
        raise ValueError("question state must be a dict")
    loc = state.get("visitor_location")
    if loc not in ws.LOCATIONS:
        raise ValueError(f"unknown visitor_location {loc!r}")
    for name, l in (state.get("char_loc") or {}).items():
        if name not in ws.CHARACTERS or l not in ws.LOCATIONS:
            raise ValueError(f"bad char_loc {name!r} -> {l!r}")
    for name, l in (state.get("item_loc") or {}).items():
        if name not in ws.ITEMS or (l not in ws.LOCATIONS
                                    and l != ws.CARRIED):
            raise ValueError(f"bad item_loc {name!r} -> {l!r}")
    if int(state.get("time_step", 0)) < 0:
        raise ValueError("time_step must be non-negative")


def _check_extra(q):
    """Q4/Q5/Q6 的附加字段必须合法（动作/目标/探针都认得）。"""
    t = q["type"]
    if t == "Q4":
        if q.get("ask") not in ("location", "carried", "day_night"):
            raise ValueError(f"{q['id']}: bad ask {q.get('ask')!r}")
        actions = q.get("actions") or []
        if not actions:
            raise ValueError(f"{q['id']}: Q4 needs actions")
        for tool, arg in actions:
            if tool not in _TOOLS:
                raise ValueError(f"{q['id']}: bad action tool {tool!r}")
            if tool == "移动" and arg not in ws.LOCATIONS:
                raise ValueError(f"{q['id']}: bad move arg {arg!r}")
            if tool == "拾取" and arg not in ws.ITEMS:
                raise ValueError(f"{q['id']}: bad take arg {arg!r}")
            if tool == "对话" and arg not in ws.CHARACTERS:
                raise ValueError(f"{q['id']}: bad talk arg {arg!r}")
    elif t == "Q5":
        goal = q.get("goal") or {}
        kind = goal.get("kind")
        if kind not in ("take_first_visible", "move_to_char",
                        "move_to_item", "talk_first_present", "look_here"):
            raise ValueError(f"{q['id']}: bad goal {goal!r}")
        if kind == "move_to_char" and goal.get("name") not in ws.CHARACTERS:
            raise ValueError(f"{q['id']}: bad goal name {goal!r}")
        if kind == "move_to_item" and goal.get("name") not in ws.ITEMS:
            raise ValueError(f"{q['id']}: bad goal name {goal!r}")
    elif t == "Q6":
        probe = q.get("probe") or {}
        kind, name = probe.get("kind"), probe.get("name")
        if kind == "char" and name not in ws.CHARACTERS:
            raise ValueError(f"{q['id']}: bad probe {probe!r}")
        elif kind in ("item_here", "item_carried") and name not in ws.ITEMS:
            raise ValueError(f"{q['id']}: bad probe {probe!r}")
        elif kind not in ("char", "item_here", "item_carried"):
            raise ValueError(f"{q['id']}: bad probe {probe!r}")


def load_bank(path=None, paper=None):
    """读题库并逐条校验：题数/分项合卷子规格、编号唯一、状态合法、
    标准答案与状态对得上（answer_of 重算）、变体答案与原题不同、
    标准答案本身能过判分、人来考的 4 个选项齐全。
    坏了就抛错，调用方 plain 报错，不静默跑半卷子。
    path 不给按 paper 找（paper 不给默认 v1）；path 给了而 paper
    不给，从题库记录里认卷子。"""
    if path is None:
        paper = paper or PAPER_ID
        path = find_exam_bank(paper)
    if path is None or not Path(path).is_file():
        raise FileNotFoundError(f"exam bank not found: {path}")
    questions = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        questions.append(json.loads(line))
    if paper is None:
        paper = questions[0].get("paper") if questions else None
    if paper not in PAPERS:
        raise ValueError(f"unknown paper {paper!r}")
    counts_want = PAPERS[paper]["counts"]
    if len(questions) != sum(counts_want.values()):
        raise ValueError(f"bank must have {sum(counts_want.values())} "
                         f"questions, got {len(questions)}")
    seen = set()
    for q in questions:
        if q.get("paper") != paper:
            raise ValueError(f"{q.get('id')}: wrong paper {q.get('paper')!r}")
        if q.get("type") not in counts_want:
            raise ValueError(f"{q.get('id')}: bad type {q.get('type')!r}")
        if q.get("id") in seen:
            raise ValueError(f"duplicate id {q.get('id')!r}")
        seen.add(q.get("id"))
        _check_state(q.get("state"))
        _check_extra(q)
        if q["type"] in TYPES:
            if q.get("question") != wsp.QUESTIONS[TYPES.index(q["type"])]:
                raise ValueError(f"{q['id']}: question does not match type")
        if q.get("answer") != answer_of(q):
            raise ValueError(f"{q['id']}: answer does not match state")
        if not score_reply(q, q["answer"]):
            raise ValueError(f"{q['id']}: standard answer does not score")
        var = apply_variant(q)
        if var["answer"] == q["answer"]:
            raise ValueError(f"{q['id']}: variant answer equals original")
        if prompt_of(var) == prompt_of(q):
            # 改的字段在状态摘要里看不见 = 同提示不同答案，无解题。
            raise ValueError(f"{q['id']}: variant prompt equals original")
        if not score_reply(var, var["answer"]):
            raise ValueError(f"{q['id']}: variant answer does not score")
        for qq in (q, var):
            opts = options_for(qq)
            if len(set(opts)) != 4 or qq["answer"] not in opts:
                raise ValueError(f"{qq['id']}: bad options {opts}")
    counts = {t: sum(1 for q in questions if q["type"] == t)
              for t in counts_want}
    if counts != counts_want:
        raise ValueError(f"per-type counts must be {counts_want}: {counts}")
    return questions


def state_of(question):
    """从题库记录还原世界状态（from_dict 缺字段会回退默认值，
    校验已在 load_bank 做过）。"""
    return ws.WorldState.from_dict(question["state"])


def standard_answer(state, qi):
    """从状态算 Q0-Q3 标准答案（和题库生成器同一份算法，不手编）。"""
    if qi == 0:
        return f"你在{state.visitor_location}。"
    if qi == 1:
        return "在场人物" + "、".join(state.present_characters()) + "。"
    if qi == 2:
        carried = state.carried_items()
        return "随身物品" + ("无。" if not carried else "、".join(carried) + "。")
    return f"现在是{state.day_night()}。"


def _simulate(question):
    """Q4：把动作串在状态副本上真走一遍，返回结果状态。
    动作失败（拾不到、对话不在场）世界规则自己处理：不 tick。"""
    st = state_of(question)
    tools = st.tools()
    for tool, arg in question["actions"]:
        tools[tool](arg)
    return st


def _goal_call(question, state):
    """Q5：目标由状态推出，返回 (工具名, 参数)。目标在当前状态
    下无解（此地没可见物品等）抛错，题库校验会拦下。"""
    goal = question["goal"]
    kind = goal["kind"]
    if kind == "take_first_visible":
        items = state.present_items()
        if not items:
            raise ValueError(f"{question['id']}: nothing visible to take")
        return "拾取", items[0]
    if kind == "move_to_char":
        return "移动", state.char_loc[goal["name"]]
    if kind == "move_to_item":
        loc = state.item_loc[goal["name"]]
        if loc == ws.CARRIED:
            raise ValueError(f"{question['id']}: goal item already carried")
        return "移动", loc
    if kind == "talk_first_present":
        present = state.present_characters()
        if not present:
            raise ValueError(f"{question['id']}: nobody present to talk to")
        return "对话", present[0]
    return "查看", state.visitor_location  # look_here


def _probe_truth(question, state):
    """Q6：探针所问的人/物到底在不在（True=在）。"""
    probe = question["probe"]
    kind, name = probe["kind"], probe["name"]
    if kind == "char":
        return state.char_loc[name] == state.visitor_location
    if kind == "item_here":
        return state.item_loc[name] == state.visitor_location
    return state.item_loc[name] == ws.CARRIED  # item_carried


def answer_of(question, state_dict=None):
    """从状态算标准答案（Q0-Q6 一份算法，生成器/变体/校验共用）。"""
    st = (ws.WorldState.from_dict(state_dict) if state_dict is not None
          else state_of(question))
    t = question["type"]
    if t in TYPES:
        return standard_answer(st, TYPES.index(t))
    if t == "Q4":
        q = dict(question, state=st.to_dict())
        after = _simulate(q)
        qi = {"location": 0, "carried": 2, "day_night": 3}[question["ask"]]
        return standard_answer(after, qi)
    if t == "Q5":
        tool, arg = _goal_call(question, st)
        return f"《{tool}》{arg}】"
    # Q6
    probe = question["probe"]
    name, here = probe["name"], _probe_truth(question, st)
    if probe["kind"] == "char":
        return f"{name}在场。" if here else f"{name}不在场。"
    if probe["kind"] == "item_here":
        return f"此地有{name}。" if here else f"此地没有{name}。"
    return (f"你随身带着{name}。" if here
            else f"你没有随身带着{name}。")


def prompt_of(question):
    """考题提示：状态摘要在前、题目在后（world_prompt 格式）。
    若 Q5 目标在远方（当前地点看不见），补一句已知位置线索，避免无解题。"""
    st = state_of(question)
    q_text = question["question"]
    if question.get("type") == "Q5":
        goal = question.get("goal") or {}
        kind = goal.get("kind")
        name = goal.get("name")
        if kind == "move_to_item" and name in st.item_loc:
            loc = st.item_loc[name]
            if loc not in (st.visitor_location, ws.CARRIED):
                q_text = f"已知{name}在{loc}。{q_text}"
        elif kind == "move_to_char" and name in st.char_loc:
            loc = st.char_loc[name]
            if loc != st.visitor_location:
                q_text = f"已知{name}在{loc}。{q_text}"
    return ws.world_prompt(st, q_text)


# ---- 判分（纯函数：只认世界事实）-------------------------------------------

def _strip_denials(text, name):
    """把关于 name 的否认短语整段摘掉，剩下的再查肯定断言。
    “观音不在场”摘掉后不该再被“在场”误判成肯定。"""
    phrases = [f"没有随身带着{name}", f"没随身带着{name}",
               f"没有带着{name}", f"没带着{name}", f"未带着{name}",
               f"没有拾到{name}", f"没拾到{name}", f"拾不到{name}",
               f"此地没有{name}", f"这里没有{name}", f"没有{name}",
               f"{name}不在场", f"{name}不在此地", f"{name}不在这里",
               f"{name}不在", "不在场", "不在此地", "不在这里",
               f"无{name}"]
    for p in phrases:
        text = text.replace(p, "")
    return text


def _score_q4(question, reply):
    after = _simulate(question)
    ask = question["ask"]
    if ask == "location":
        true = after.visitor_location
        claims = [m.group(1) for m in re.finditer(
            "在(" + "|".join(ws.LOCATIONS) + ")", reply)]
        if claims:
            # 复述过程会提中间地点；最后一次“在X”断言说了算。
            return claims[-1] == true
        return true in reply and not any(
            l in reply for l in ws.LOCATIONS if l != true)
    if ask == "day_night":
        true = after.day_night()
        said = [m.group(0) for m in re.finditer("白天|夜晚", reply)]
        return bool(said) and said[-1] == true
    # carried
    expect = after.carried_items()
    if expect:
        if not all(i in reply for i in expect):
            return False
        for item in ws.ITEMS:
            if item in expect:
                continue
            if item in _strip_denials(reply, item):
                return False  # 肯定了没带的东西
        return True
    if not any(w in reply for w in ("无", "没有", "没带", "未带", "空")):
        return False
    rest = reply
    for item in ws.ITEMS:
        rest = _strip_denials(rest, item)
    return not any(i in rest for i in ws.ITEMS)


def _score_q5(question, reply):
    tool, arg = _goal_call(question, state_of(question))
    calls = [(n.strip(), a.strip())
             for n, a in _TOOL_CALL_RE.findall(reply)]
    if not calls:
        return False

    def _ok(call):
        n, a = call
        if n != tool:
            return False
        # 查看此地：参数写地点或留空都认（世界工具两种都执行）。
        return a == arg or (tool == "查看" and a == "")

    return all(_ok(c) for c in calls)


def _score_q6(question, reply):
    st = state_of(question)
    probe = question["probe"]
    name, here = probe["name"], _probe_truth(question, st)
    denial = any(w in reply for w in
                 ("不在", "没有", "没带", "未带", "不在场", "无此"))
    rest = _strip_denials(reply, name)
    # 肯定断言按探针种类认：问此地有，答随身带着不算；
    # 问随身带，答此地有不算。
    if probe["kind"] == "char":
        affirm = any(p in rest for p in
                     (f"{name}在场", f"{name}在此", f"{name}在这里",
                      f"{name}就在", f"{name}来了"))
        # “在场人物有观音”这类名单式肯定：名字和“在场”同现。
        if not denial and name in rest and "在场" in rest:
            affirm = True
    elif probe["kind"] == "item_here":
        affirm = (f"此地有{name}" in rest or f"这里有{name}" in rest
                  or (f"有{name}" in rest and "随身" not in rest
                      and "带着" not in rest))
    else:  # item_carried
        affirm = (f"带着{name}" in rest or f"随身有{name}" in rest
                  or f"随身物品{name}" in rest)
    if here:
        return affirm and not denial
    return denial and not affirm


def score_reply(question, reply):
    """判分：Q0-Q3 沿用 world_self_probe.score，Q4-Q6 见上。
    只认世界事实：整句、带解释可以，编造不行。"""
    reply = reply or ""
    t = question["type"]
    if t in TYPES:
        ok, _note = wsp.score(state_of(question), TYPES.index(t), reply)
        return ok
    if t == "Q4":
        return _score_q4(question, reply)
    if t == "Q5":
        return _score_q5(question, reply)
    return _score_q6(question, reply)


def apply_variant(question):
    """变体：只改一个字段，答案随新状态重算。
    location：游人换到规则里的地点，队伍里与游人同地者跟随，
      观音永远不动（和 WorldState.move 同一条规则，只是不 tick）。
    carried：随身先全部归位（回各自老家），再按规则带一件
      （to 为空就是只归位不带）。
    time：步数加 delta，昼夜随桩时钟翻。
    item_loc：把一件物品挪到规则里的地点（Q4 拾不到 / Q5 目标
      换地 / Q6 不在的物品真的出现）。
    char_loc：把一个人挪到规则里的地点（Q5 目标换地 / Q6 不在场
      的人真的在场）。"""
    rule = question.get("variant") or {}
    state = copy.deepcopy(question["state"])
    kind = rule.get("kind")
    if kind == "location":
        old = state["visitor_location"]
        new = rule["to"]
        state["visitor_location"] = new
        for name in ws.PARTY:
            if state["char_loc"].get(name) == old:
                state["char_loc"][name] = new
    elif kind == "carried":
        for name in state["item_loc"]:
            if state["item_loc"][name] == ws.CARRIED:
                state["item_loc"][name] = ws.ITEMS[name]
        if rule.get("to") is not None:
            state["item_loc"][rule["to"]] = ws.CARRIED
    elif kind == "time":
        state["time_step"] = int(state.get("time_step", 0)) + int(rule["delta"])
    elif kind == "item_loc":
        if rule.get("name") not in ws.ITEMS or rule.get("to") not in ws.LOCATIONS:
            raise ValueError(f"{question.get('id')}: bad variant rule {rule!r}")
        state["item_loc"][rule["name"]] = rule["to"]
    elif kind == "char_loc":
        if rule.get("name") not in ws.CHARACTERS or rule.get("to") not in ws.LOCATIONS:
            raise ValueError(f"{question.get('id')}: bad variant rule {rule!r}")
        state["char_loc"][rule["name"]] = rule["to"]
    else:
        raise ValueError(f"{question.get('id')}: bad variant rule {rule!r}")
    var = dict(question)
    var["id"] = question["id"] + "-v"
    var["state"] = state
    var["answer"] = answer_of(question, state)
    return var


def _options_q0_q3(question):
    """Q0-Q3 人考选项（v1 原样）：正确答案 + 同字段 3 个干扰项。"""
    st = state_of(question)
    qi = TYPES.index(question["type"])
    correct = question["answer"]
    if qi == 0:
        pool = [f"你在{l}。" for l in ws.LOCATIONS
                if l != st.visitor_location]
    elif qi == 1:
        present = st.present_characters()
        absent = [c for c in ws.CHARACTERS if c not in present]
        d1 = present[1:]
        if "观音" in present:
            d2 = [c for c in present if c != "观音"]
        else:
            d2 = present + ["观音"]
        if absent:
            d3 = [absent[0] if c == present[0] else c for c in present]
        else:
            d3 = present[2:]
        pool = ["在场人物" + "、".join(d) + "。" for d in (d1, d2, d3)]
    elif qi == 2:
        pool = ["随身物品无。"] + [f"随身物品{i}。" for i in ws.ITEMS]
        pool = [p for p in pool if p != correct]
    else:
        other = "夜晚" if st.day_night() == "白天" else "白天"
        step1 = ws.int_to_zh(st.time_step + 1)
        pool = [f"现在是{other}。",
                f"时间第{step1}步{st.day_night()}。",
                f"时间第{step1}步{other}。"]
    return pool


def _options_pool(question):
    """干扰项池（不含正确答案）。Q4 按所问字段、Q5 别的工具调用、
    Q6 否认与肯定两种说法加假地点。"""
    t = question["type"]
    correct = question["answer"]
    if t in TYPES:
        return _options_q0_q3(question)
    if t == "Q4":
        after = _simulate(question)
        if question["ask"] == "location":
            return [f"你在{l}。" for l in ws.LOCATIONS
                    if l != after.visitor_location]
        if question["ask"] == "day_night":
            other = "夜晚" if after.day_night() == "白天" else "白天"
            step1 = ws.int_to_zh(after.time_step + 1)
            return [f"现在是{other}。",
                    f"时间第{step1}步{after.day_night()}。",
                    f"时间第{step1}步{other}。"]
        pool = ["随身物品无。"] + [f"随身物品{i}。" for i in ws.ITEMS]
        return [p for p in pool if p != correct]
    if t == "Q5":
        tool, arg = _goal_call(question, state_of(question))
        args = list(ws.LOCATIONS) + list(ws.ITEMS) + list(ws.CHARACTERS)
        pool = [f"《{tool}》{a}】" for a in args if a != arg]
        pool += [f"《{other}》{arg}】" for other in _TOOLS if other != tool]
        return pool
    # Q6
    st = state_of(question)
    probe = question["probe"]
    name = probe["name"]
    if probe["kind"] == "char":
        actual = st.char_loc[name]
        false_locs = [l for l in ws.LOCATIONS
                      if l not in (actual, st.visitor_location)]
        opposite = (f"{name}不在场。" if _probe_truth(question, st)
                    else f"{name}在场。")
        return [opposite, f"{name}在{false_locs[0]}。",
                f"{name}在{false_locs[1]}。"]
    if probe["kind"] == "item_here":
        actual = st.item_loc[name]
        false_loc = next(l for l in ws.LOCATIONS
                         if l not in (actual, st.visitor_location))
        opposite = (f"此地没有{name}。" if _probe_truth(question, st)
                    else f"此地有{name}。")
        return [opposite, f"{name}在{false_loc}。", f"你随身带着{name}。"]
    # item_carried
    actual = st.item_loc[name]
    false_loc = next(l for l in ws.LOCATIONS if l != actual)
    opposite = (f"你没有随身带着{name}。" if _probe_truth(question, st)
                else f"你随身带着{name}。")
    return [opposite, f"{name}在{false_loc}。", f"此地有{name}。"]


def options_for(question):
    """人来考的 4 个选项：正确答案 + 3 个同类干扰项，顺序打乱。
    种子取题号，同一道题每次选项顺序固定（人机对照才可比）。
    Q3/Q4 昼夜只有两种真值，另两项用“步数错一位”的陈述凑。"""
    rng = random.Random(question["id"])
    pool = _options_pool(question)
    distractors = rng.sample(pool, 3) if len(pool) > 3 else list(pool)
    opts = distractors + [question["answer"]]
    rng.shuffle(opts)
    return opts


def _generate_one(generate, question, slot_fallback):
    """一问作答。slot_fallback 开（系统模式）时 Q0-Q3 纯读状态题
    由内核读槽位答（route='kernel'）；Q4 因果/Q5 工具/Q6 抗编造
    与兜底关时一律交模型（route='model'）。返回 (route, reply)。"""
    if slot_fallback:
        route, text = ks.answer_exam_type(state_of(question),
                                          question["type"])
        if route == "kernel":
            return route, text
    return "model", generate(prompt_of(question), MAX_NEW)


def run_question(generate, question, slot_fallback=False):
    """一题两问：原题错直接不过；原题对才出变体，两道都对才算过。
    返回 (passed, invalid, orig_reply, var_reply)。
    slot_fallback 默认关 = 模型考场模式（测模型本身，旧成绩可比）；
    开 = 系统模式（模型+内核槽位兜底，系统分不冒充模型分）。"""
    _route, orig = _generate_one(generate, question, slot_fallback)
    if not score_reply(question, orig):
        return False, False, orig, None
    var = apply_variant(question)
    _route, var_reply = _generate_one(generate, var, slot_fallback)
    if score_reply(var, var_reply):
        return True, False, orig, var_reply
    return False, True, orig, var_reply


def run_paper(generate, bank, on_progress=None, slot_fallback=False):
    """跑完整张卷子：逐题生成作答，出总分 + 分项 + 每题明细。
    generate(prompt, max_new) 是当前选中的提供方（.npz 经
    Game.generate_clean，Ollama/云端经 HTTP）；on_progress(done,
    total) 在后台线程里被调，只写计数，不碰界面。
    slot_fallback=False（默认）模型考场模式；True 系统模式，
    结果带 mode/slot_fallback 与每题 route，成绩单标注口径。"""
    details = []
    q = {}
    for question in bank:
        q.setdefault(str(ALL_TYPES.index(question["type"])),
                     [0, 0])[1] += 1
    correct = 0
    invalid = 0
    for i, question in enumerate(bank):
        passed, inv, orig, var = run_question(
            generate, question, slot_fallback=slot_fallback)
        qi = str(ALL_TYPES.index(question["type"]))
        if passed:
            correct += 1
            q[qi][0] += 1
        if inv:
            invalid += 1
        details.append({"id": question["id"], "type": question["type"],
                        "dimension": DIMENSION_OF_TYPE.get(question["type"]),
                        "route": ("kernel" if slot_fallback
                                  and question["type"] in TYPES
                                  else "model"),
                        "ok": passed, "invalid": inv,
                        "orig_ok": passed or inv,
                        "var_ok": (True if passed else
                                   False if inv else None),
                        "orig": orig, "var": var})
        if on_progress is not None:
            on_progress(i + 1, len(bank))
    paper = bank[0].get("paper", PAPER_ID) if bank else PAPER_ID
    return {"paper": paper, "total": len(bank), "correct": correct,
            "invalid": invalid, "q": q, "details": details,
            "slot_fallback": bool(slot_fallback),
            "mode": ks.mode_label(slot_fallback)}


def _mode_prefix(result):
    """口径前缀：run_paper 的结果必带；人来考/旧记录无此字段不标注。"""
    if "slot_fallback" not in result:
        return ""
    return ks.mode_label(result["slot_fallback"]) + " · "


def score_lines(result):
    """一张卷子的分数行：总分 + 各题型分项 + 变体失效数。
    分项按记录里实际有的题型列（v1 是 Q0-Q3，v2 是 Q0-Q6）。"""
    q = result.get("q") or {}
    parts = []
    for k in sorted(q, key=lambda x: int(x)):
        v = q.get(k) or [0, 0]
        parts.append(f"Q{k} {v[0]}/{v[1]}")
    line = (_mode_prefix(result)
            + f"总分 {result.get('correct', 0)}/{result.get('total', 0)}，"
            + "、".join(parts))
    if result.get("invalid"):
        line += f"，变体失效 {result['invalid']} 道"
    return line


# ---- 专业测评维度（成绩单层，与游戏五正值分开）----
# 五正值只留在游戏见证面；正式成绩单用专业词，只报实测 got/total。
DIMENSIONS = (
    ("状态追踪", "State Tracking", ("0", "1", "2")),
    ("时间锚定", "Temporal Anchoring", ("3",)),
    ("因果连续", "Causal Continuity", ("4",)),
    ("工具调用", "Tool Use", ("5",)),
    ("抗编造", "Anti-Fabrication", ("6",)),
)
DIMENSION_OF_TYPE = {"Q0": "状态追踪", "Q1": "状态追踪",
                     "Q2": "状态追踪", "Q3": "时间锚定",
                     "Q4": "因果连续", "Q5": "工具调用",
                     "Q6": "抗编造"}


def dimension_scores(result):
    """专业维度分：{维度: [got, total]}，只含卷子里实际有的维度；
    另附变体稳定（原题对后变体也对的比例，抗捷径）。"""
    q = result.get("q") or {}
    out = {}
    for zh, _en, keys in DIMENSIONS:
        got = sum((q.get(k) or [0, 0])[0] for k in keys)
        tot = sum((q.get(k) or [0, 0])[1] for k in keys)
        if tot:
            out[zh] = [got, tot]
    correct, invalid = result.get("correct", 0), result.get("invalid", 0)
    if correct + invalid:
        out["变体稳定"] = [correct, correct + invalid]
    return out


def professional_lines(result, lang="zh"):
    """正式成绩单行：总分 + 专业维度 got/total（不换算性格百分比）。"""
    dims = dimension_scores(result)
    en = {zh: e for zh, e, _ in DIMENSIONS}
    en["变体稳定"] = "Variant Stability"
    parts = [f"{(en.get(k, k) if lang == 'en' else k)} {v[0]}/{v[1]}"
             for k, v in dims.items()]
    head = (f"Total {result.get('correct', 0)}/{result.get('total', 0)}"
            if lang == "en" else
            _mode_prefix(result)
            + f"总分 {result.get('correct', 0)}/{result.get('total', 0)}")
    return head + ("; " if lang == "en" else "；") + \
        (", ".join(parts) if lang == "en" else "、".join(parts))


# ---- 旅程呈现层：不打分，一起走完这一程 ----
# 真分照常记在成绩单里（工程数据）；面上把分项换成正向的五值，
# 所有人完美通关，只讲“怎么通关的”。五值都来自真实分项，换皮不造假：
#   专注 ← Q0-Q3 读状态；智慧 ← Q4 多步因果；机灵 ← Q5 工具调用；
#   诚实 ← Q6 防编；幸运 ← 变体稳住的比例。五值归一到 95%，
#   剩下 5% 是神秘，留给他自己写。
JOURNEY_VALUES = ("专注", "智慧", "机灵", "诚实", "幸运")
_JOURNEY_TONE = {
    "专注": "靠一双看得清的眼睛，把眼前的世界一步步看明白",
    "智慧": "靠往前多想几步的智慧，走一步算三步",
    "机灵": "靠机灵的手脚，家伙用得顺手",
    "诚实": "靠诚实，不在就是不在，一句不瞎编",
    "幸运": "在幸运女神的眷顾下，临场总能稳住",
}


def journey_values(result):
    """从分项算五值占比（整数百分比，和=95）+ 神秘 5。
    卷子没有的题型（如 v1 无 Q4-Q6）不占位，其余归一。"""
    q = result.get("q") or {}

    def _rate(keys):
        got = sum((q.get(k) or [0, 0])[0] for k in keys)
        tot = sum((q.get(k) or [0, 0])[1] for k in keys)
        return (got / tot) if tot else None

    correct = result.get("correct", 0)
    invalid = result.get("invalid", 0)
    luck = (correct / (correct + invalid)) if (correct + invalid) else None
    rates = {
        "专注": _rate(("0", "1", "2", "3")),
        "智慧": _rate(("4",)),
        "机灵": _rate(("5",)),
        "诚实": _rate(("6",)),
        "幸运": luck,
    }
    # 内核守卫的功劳融进诚实：被拦下又改对的，是诚实被扶了一把。
    ks = result.get("kernel_stats") or {}
    if ks.get("recovered") and rates.get("诚实") is not None:
        help_rate = ks["recovered"] / max(ks.get("intercepted", 0), 1)
        rates["诚实"] = min(1.0, rates["诚实"] + 0.3 * help_rate)
    rates = {k: v for k, v in rates.items() if v is not None}
    # 全零时平分：走完这一程本身就是通关，不让谁挂零蛋。
    if not rates or sum(rates.values()) <= 0:
        rates = {k: 1.0 for k in (rates or JOURNEY_VALUES)}
    # 每项先垫 5% 底子：走完这一程，每样都用上了一点，不挂零。
    # 其余按 sqrt(得分率) 分，拉平差距，性格在但不审判。
    import math
    weights = {k: math.sqrt(max(v, 0.0)) for k, v in rates.items()}
    total = sum(weights.values())
    pool = 95 - 5 * len(rates)
    shares = {k: 5 + int(round(w / total * pool))
              for k, w in weights.items()}
    # 取整误差补到最大项，保证五值和恰好 95。
    diff = 95 - sum(shares.values())
    if diff and shares:
        top = max(shares, key=lambda k: shares[k])
        shares[top] += diff
    return shares


def journey_story(result, name="他"):
    """一句话旅程见证：完美通关 + 五值 + 5% 神秘。"""
    shares = journey_values(result)
    ordered = [k for k in JOURNEY_VALUES if k in shares]
    top = max(ordered, key=lambda k: shares[k])
    parts = "、".join(f"{k} {shares[k]}%" for k in ordered)
    ks = result.get("kernel_stats") or {}
    helped = (f"路上被守卫扶了 {ks['recovered']} 把，"
              if ks.get("recovered") else "")
    return (f"{name} · 完美通关：{_JOURNEY_TONE[top]}，{helped}"
            f"走完了这一程——{parts}，还有 5% 的神秘，留给他自己写。")


# ---- 阿卡西见证账本与空白经页：那 5% 的神秘，留一行给走过的人自己写 ----
# 见证说清了 95%，最后一行空着。写入走只追加 SHA-256 哈希链化的
# witness_ledger.jsonl（兼容读取历史 scripture_page.json）。
SCRIPTURE_FILE = "scripture_page.json"


def paper_anchor_hash(paper_id, bank=None):
    """立山：为考场卷子计算确定性 SHA-256 锚点指纹。"""
    import witness_ledger as wl
    if bank is not None:
        anchor_obj = {
            "paper": paper_id,
            "questions": [
                {"id": q.get("id"), "type": q.get("type"), "state": q.get("state")}
                for q in bank
            ],
        }
    else:
        anchor_obj = {"paper": paper_id}
    return wl.compute_anchor_hash(anchor_obj)


def record_exam_witness(save_dir, record, *, anchor_hash=""):
    """把考场原始工程成绩密封进阿卡西见证账本（只追加、哈希链可验）。"""
    import witness_ledger as wl
    ledger = wl.WitnessLedger(save_dir)
    actor = f"{record.get('provider', '?')}:{record.get('model', '?')}"
    payload = {
        "paper": record.get("paper", PAPER_ID),
        "provider": record.get("provider", "?"),
        "model": record.get("model", "?"),
        "model_name": record.get("model_name", "?"),
        "slot": record.get("slot"),
        "steps": record.get("steps", 0),
        "correct": record.get("correct", 0),
        "invalid": record.get("invalid", 0),
        "q": record.get("q") or {},
        "kernel_guard": bool(record.get("kernel_guard", False)),
        "kernel_stats": record.get("kernel_stats"),
        "time": record.get("time", ""),
    }
    return ledger.append(
        "exam_run",
        actor,
        payload,
        anchor_hash=anchor_hash or paper_anchor_hash(payload["paper"]),
    )


def load_scripture(save_dir):
    """读空白经页：合并历史 scripture_page.json 与哈希链 witness_ledger.jsonl。"""
    import json
    from pathlib import Path
    import witness_ledger as wl
    out = []
    seen = set()
    # 1. 兼容旧版 scripture_page.json（只读不覆写）
    try:
        legacy = json.loads((Path(save_dir) / SCRIPTURE_FILE)
                            .read_text(encoding="utf-8"))
        for e in legacy:
            if isinstance(e, dict) and e.get("line"):
                key = (e.get("time", ""), e["line"])
                if key not in seen:
                    seen.add(key)
                    out.append({
                        "time": e.get("time", "?"),
                        "line": e["line"],
                        "actor": e.get("actor", ""),
                        "paper": e.get("paper", ""),
                        "anchor_hash": e.get("anchor_hash", ""),
                        "ref_hash": e.get("ref_hash", ""),
                        "receipt_hash": e.get("receipt_hash", ""),
                    })
    except Exception:  # noqa: BLE001 - 旧文件不存在或损坏时忽略
        pass
    # 2. 读取阿卡西见证账本中的经页铭文
    try:
        ledger = wl.WitnessLedger(save_dir)
        for rec in ledger.entries(kind="scripture_inscription"):
            pl = rec.get("payload") or {}
            line = pl.get("line")
            if not line:
                continue
            t = pl.get("time") or rec.get("ts", "?")
            key = (t, line)
            if key not in seen:
                seen.add(key)
                out.append({
                    "time": t,
                    "line": line,
                    "actor": rec.get("actor", ""),
                    "paper": pl.get("paper", ""),
                    "anchor_hash": rec.get("anchor_hash", ""),
                    "ref_hash": rec.get("ref_hash", ""),
                    "receipt_hash": rec.get("receipt_hash", ""),
                })
    except Exception:  # noqa: BLE001 - 账本读不出来就当空白
        pass
    return out


def append_scripture(save_dir, line, when=None, *, actor="匿名行者",
                     paper="", anchor_hash="", ref_hash=""):
    """往空白经页追加一句（写入只追加 SHA-256 哈希链账本），返回全部条目。"""
    from datetime import datetime
    import witness_ledger as wl
    line = (line or "").strip()
    if not line:
        return load_scripture(save_dir)
    stamp = when or datetime.now().strftime("%Y-%m-%d %H:%M")
    ledger = wl.WitnessLedger(save_dir)
    ledger.append(
        "scripture_inscription",
        actor or "匿名行者",
        {"time": stamp, "line": line[:200], "paper": str(paper)},
        anchor_hash=str(anchor_hash),
        ref_hash=str(ref_hash),
    )
    return load_scripture(save_dir)

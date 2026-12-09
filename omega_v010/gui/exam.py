#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""考场 v1：同一张卷子，人机都考（双向奔赴）。

卷子 paper-v1-24：24 道，每种本事 6 道——Q0 在哪、Q1 在场人物、
Q2 随身物品、Q3 白天黑夜。题库在 omega_v010/data/exam_bank.jsonl，
一道题一条记录：编号、类型、开场状态、题目、标准答案、判分规则。
状态与答案都由题库生成器（build_exam_bank.py）用世界工具走出来
再算出来，不手编。

判分沿用游戏现有的答对判定（world_self_probe.score）：续文含真值
且无他值算对。变体沿用训练侧 evaluation/adversarial.py 的思路，
轻量镜像一份：原题对了才出变体，只改一个字段（变地点/换随身物品/
拨时间）；两道都对才算过，原题对、变体错记一笔 invalid。

模型跑卷子用“当前选中的提供方”，提示 = 状态摘要 + 题目，
走 Game.generate_clean（不拼记忆示例、不拼世界事件，考的是模型
读当前状态的本事，不是它背下来的对话）。人跑卷子是点选：每题
4 个选项（正确答案 + 同字段 3 个干扰项，顺序打乱），变体规则
和模型一样——原题点对了才出变体，两道都对才算过。
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import world_state as ws
import world_self_probe as wsp

PAPER_ID = "paper-v1-24"
BANK_NAME = "exam_bank.jsonl"
TYPES = ("Q0", "Q1", "Q2", "Q3")
N_PER_TYPE = 6
MAX_NEW = 32  # 考题作答和循环里问问题一样，32 新 token


def find_exam_bank():
    """找题库文件：开发态在 omega_v010/data/；打进安装包后在
    exe 目录或 _internal 下的 data/（见 omega_world.spec 的 datas）。
    找不到返回 None，考场页只显示一句提示，不崩。"""
    cands = [
        HERE.parent / "data" / BANK_NAME,
        Path(sys.executable).resolve().parent / "data" / BANK_NAME,
        Path(sys.executable).resolve().parent / "_internal" / "data" / BANK_NAME,
        Path.cwd() / "omega_v010" / "data" / BANK_NAME,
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


def load_bank(path=None):
    """读题库并逐条校验：24 道、每种 6 道、编号唯一、状态合法、
    标准答案与状态对得上（用 world_self_probe.score 验）。
    坏了就抛错，调用方 plain 报错，不静默跑半卷子。"""
    path = Path(path) if path is not None else find_exam_bank()
    if path is None or not Path(path).is_file():
        raise FileNotFoundError(f"exam bank not found: {path}")
    questions = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        questions.append(json.loads(line))
    if len(questions) != len(TYPES) * N_PER_TYPE:
        raise ValueError(f"bank must have {len(TYPES) * N_PER_TYPE} "
                         f"questions, got {len(questions)}")
    seen = set()
    for q in questions:
        if q.get("paper") != PAPER_ID:
            raise ValueError(f"{q.get('id')}: wrong paper {q.get('paper')!r}")
        if q.get("type") not in TYPES:
            raise ValueError(f"{q.get('id')}: bad type {q.get('type')!r}")
        if q.get("id") in seen:
            raise ValueError(f"duplicate id {q.get('id')!r}")
        seen.add(q.get("id"))
        _check_state(q.get("state"))
        if q.get("question") != wsp.QUESTIONS[TYPES.index(q["type"])]:
            raise ValueError(f"{q['id']}: question does not match type")
        st = state_of(q)
        if q.get("answer") != standard_answer(st, TYPES.index(q["type"])):
            raise ValueError(f"{q['id']}: answer does not match state")
        var = apply_variant(q)
        if var["answer"] == q["answer"]:
            raise ValueError(f"{q['id']}: variant answer equals original")
        opts = options_for(q)
        if len(set(opts)) != 4 or q["answer"] not in opts:
            raise ValueError(f"{q['id']}: bad options {opts}")
    counts = {t: sum(1 for q in questions if q["type"] == t) for t in TYPES}
    if any(v != N_PER_TYPE for v in counts.values()):
        raise ValueError(f"per-type counts must be {N_PER_TYPE}: {counts}")
    return questions


def state_of(question):
    """从题库记录还原世界状态（from_dict 缺字段会回退默认值，
    校验已在 load_bank 做过）。"""
    return ws.WorldState.from_dict(question["state"])


def standard_answer(state, qi):
    """从状态算标准答案（和题库生成器同一份算法，不手编）。"""
    if qi == 0:
        return f"你在{state.visitor_location}。"
    if qi == 1:
        return "在场人物" + "、".join(state.present_characters()) + "。"
    if qi == 2:
        carried = state.carried_items()
        return "随身物品" + ("无。" if not carried else "、".join(carried) + "。")
    return f"现在是{state.day_night()}。"


def prompt_of(question):
    """考题提示：状态摘要在前、题目在后（world_prompt 格式）。"""
    return ws.world_prompt(state_of(question), question["question"])


def score_reply(question, reply):
    """判分：沿用游戏现有的答对判定（world_self_probe.score）。"""
    qi = TYPES.index(question["type"])
    ok, _note = wsp.score(state_of(question), qi, reply or "")
    return ok


def apply_variant(question):
    """变体：只改一个字段，答案随新状态重算。
    location：游人换到规则里的地点，队伍里与游人同地者跟随，
      观音永远不动（和 WorldState.move 同一条规则，只是不 tick 时间）。
    carried：随身先全部归位（回各自老家），再按规则带一件
      （to 为空就是只归位不带）。
    time：步数加 delta，昼夜随桩时钟翻。"""
    import copy
    rule = question.get("variant") or {}
    state = copy.deepcopy(question["state"])
    qi = TYPES.index(question["type"])
    if rule.get("kind") == "location":
        old = state["visitor_location"]
        new = rule["to"]
        state["visitor_location"] = new
        for name in ws.PARTY:
            if state["char_loc"].get(name) == old:
                state["char_loc"][name] = new
    elif rule.get("kind") == "carried":
        for name in state["item_loc"]:
            if state["item_loc"][name] == ws.CARRIED:
                state["item_loc"][name] = ws.ITEMS[name]
        if rule.get("to") is not None:
            state["item_loc"][rule["to"]] = ws.CARRIED
    elif rule.get("kind") == "time":
        state["time_step"] = int(state.get("time_step", 0)) + int(rule["delta"])
    else:
        raise ValueError(f"{question.get('id')}: bad variant rule {rule!r}")
    var = dict(question)
    var["id"] = question["id"] + "-v"
    var["state"] = state
    var["answer"] = standard_answer(ws.WorldState.from_dict(state), qi)
    return var


def options_for(question):
    """人来考的 4 个选项：正确答案 + 同字段 3 个干扰项，顺序打乱。
    种子取题号，同一道题每次选项顺序固定（人机对照才可比）。
    Q3 只有白天/夜晚两种真值，另两项用“步数错一位”的时间陈述凑。"""
    st = state_of(question)
    qi = TYPES.index(question["type"])
    correct = question["answer"]
    if qi == 0:
        others = [f"你在{l}。" for l in ws.LOCATIONS
                  if l != st.visitor_location]
        pool = others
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
    rng = random.Random(question["id"])
    distractors = rng.sample(pool, 3)
    opts = distractors + [correct]
    rng.shuffle(opts)
    return opts


def run_question(generate, question):
    """一题两问：原题错直接不过；原题对才出变体，两道都对才算过。
    返回 (passed, invalid, orig_reply, var_reply)。"""
    orig = generate(prompt_of(question), MAX_NEW)
    if not score_reply(question, orig):
        return False, False, orig, None
    var = apply_variant(question)
    var_reply = generate(prompt_of(var), MAX_NEW)
    if score_reply(var, var_reply):
        return True, False, orig, var_reply
    return False, True, orig, var_reply


def run_paper(generate, bank, on_progress=None):
    """跑完整张卷子：逐题生成作答，出总分 + 分项。
    generate(prompt, max_new) 是当前选中的提供方（.npz 经
    Game.generate_clean，Ollama 经 HTTP）；on_progress(done, total)
    在后台线程里被调，只写计数，不碰界面。"""
    details = []
    q = {str(i): [0, N_PER_TYPE] for i in range(4)}
    correct = 0
    invalid = 0
    for i, question in enumerate(bank):
        passed, inv, orig, var = run_question(generate, question)
        qi = TYPES.index(question["type"])
        if passed:
            correct += 1
            q[str(qi)][0] += 1
        if inv:
            invalid += 1
        details.append({"id": question["id"], "type": question["type"],
                        "ok": passed, "invalid": inv,
                        "orig": orig, "var": var})
        if on_progress is not None:
            on_progress(i + 1, len(bank))
    return {"paper": PAPER_ID, "total": len(bank), "correct": correct,
            "invalid": invalid, "q": q, "details": details}


def score_lines(result):
    """一张卷子的分数行：总分 + 四种本事分项 + 变体失效数。"""
    q = result.get("q") or {}
    parts = []
    for i in range(4):
        v = q.get(str(i)) or q.get(i) or [0, 0]
        parts.append(f"Q{i} {v[0]}/{v[1]}")
    line = (f"总分 {result.get('correct', 0)}/{result.get('total', 0)}，"
            + "、".join(parts))
    if result.get("invalid"):
        line += f"，变体失效 {result['invalid']} 道"
    return line

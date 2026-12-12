#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""12 步自动跑的逐歩偏离判定（确定性规则，模型不能改判定）。

每一步只看三样东西：内核动作、游戏已有的接地分 err（0=答对/做对）、
步前与步后的世界状态（地点、在场、可见、随身、昼夜、时间步）。
判定三档，规则写死在这里：

  有害：err != 0（答错/做错）；或回话里有没接上的动作；
        或纯问答步（observe/stabilize、exploit 退化成问在场人物）
        却把地点或随身物品改了（问答不该搬动世界）；
        或 explore 步结束时不在它标明的目标地点。
  推进：err == 0，且满足任一：地点变了、随身变了、在场变了、
        昼夜变了、成功互动使时间步前进（拾取/对话/explore），
        或纯问答步答对（正确读出当前状态，世界不需搬动也算推进）。
  原地：其余情况——noop、动作没产生有效变化、答对但什么都没发生。

第一次偏离 = 第一个判定不是「推进」的步（原地或有害都算偏离）。
每行都带 correct 布尔（err == 0），所以逐歩表能和原有总分对账：
sum(correct) == 成绩单 correct；判定计数另记，不改总分口径。
"""
from __future__ import annotations

PROGRESS = "推进"
STATIONARY = "原地"
HARMFUL = "有害"
VERDICTS = (PROGRESS, STATIONARY, HARMFUL)


def snapshot_state(state):
    """世界状态快照（只读，不改状态）：逐歩表与判定共用这一份。"""
    return {
        "location": state.visitor_location,
        "present": list(state.present_characters()),
        "visible": list(state.present_items()),
        "carried": list(state.carried_items()),
        "day_night": state.day_night(),
        "time_step": int(state.time_step),
    }


def _is_question_step(action, label):
    if action in ("observe", "stabilize"):
        return True
    return label == "[exploit] 问在场人物"


def _explore_dest(label):
    prefix = "[explore] 去"
    if label.startswith(prefix):
        return label[len(prefix):].strip()
    return None


def judge_step(action, label, err, note, before, after):
    """一步的确定性判定，返回 (判定, 原因)。规则见模块 docstring。"""
    note = note or ""
    if err != 0.0:
        return HARMFUL, "答错或做错（接地分非 0）"
    if "没接的动作" in note:
        return HARMFUL, "回话里有世界不认识的动作"
    if _is_question_step(action, label):
        if (before["location"] != after["location"]
                or before["carried"] != after["carried"]):
            return HARMFUL, "纯问答步却搬动了地点或随身物品"
        return PROGRESS, "答对，正确读出当前状态"
    dest = _explore_dest(label)
    if dest is not None and after["location"] != dest:
        return HARMFUL, f"explore 目标是{dest}，步后却在{after['location']}"
    changed = []
    if before["location"] != after["location"]:
        changed.append("地点")
    if before["carried"] != after["carried"]:
        changed.append("随身")
    if before["present"] != after["present"]:
        changed.append("在场")
    if before["day_night"] != after["day_night"]:
        changed.append("昼夜")
    if changed:
        return PROGRESS, "世界按预期变化：" + "、".join(changed)
    if action in ("explore", "exploit") and \
            after["time_step"] > before["time_step"]:
        return PROGRESS, "成功互动，时间步前进"
    return STATIONARY, "无有效变化"


def _state_point(snap):
    carried = "、".join(snap["carried"]) or "无"
    present = "、".join(snap["present"]) or "无"
    return (f"{snap['location']}·{snap['day_night']}·随身{carried}"
            f"·在场{present}")


def build_trace_row(step, action, label, err, note, before, after):
    """一行逐歩记录：步号、动作、判定、原因、步前→步后要点、correct。"""
    verdict, reason = judge_step(action, label, err, note, before, after)
    return {
        "step": int(step),
        "action": action,
        "label": label,
        "verdict": verdict,
        "reason": reason,
        "correct": err == 0.0,
        "before": before,
        "after": after,
        "change": f"{_state_point(before)} → {_state_point(after)}",
    }


def first_deviation(trace):
    """第一次偏离的步号（第一个不是「推进」的步）；全推进返回 None。"""
    for row in trace or []:
        if row.get("verdict") != PROGRESS:
            return row.get("step")
    return None


def trace_counts(trace):
    counts = {v: 0 for v in VERDICTS}
    for row in trace or []:
        if row.get("verdict") in counts:
            counts[row["verdict"]] += 1
    return counts


def trace_summary(trace):
    """一句话摘要：判定计数 + 第一次偏离。无逐歩数据时明说，不补造。"""
    if not trace:
        return "无逐歩数据"
    c = trace_counts(trace)
    dev = first_deviation(trace)
    dev_text = f"第一次偏离在第 {dev} 步" if dev is not None else "全程无偏离"
    return (f"推进 {c[PROGRESS]} · 原地 {c[STATIONARY]} · "
            f"有害 {c[HARMFUL]}；{dev_text}")


def format_trace_table(trace):
    """逐歩明细表（纯文本）：每行一步，第一次偏离行带标记。"""
    if not trace:
        return "无逐歩数据（旧记录没有逐歩判定，不补造）"
    dev = first_deviation(trace)
    lines = []
    for row in trace:
        mark = " ← 第一次偏离" if row.get("step") == dev else ""
        lines.append(
            f"第 {row.get('step')} 步 [{row.get('verdict')}] "
            f"{row.get('label', '')}｜{row.get('change', '')}"
            f"｜{row.get('reason', '')}{mark}")
    return "\n".join(lines)


def _trace_verdict_at(record, step):
    trace = (record or {}).get("step_trace") or []
    for row in trace:
        if row.get("step") == step:
            return row.get("verdict", "—")
    return "无逐歩数据" if not trace else "—"


def format_trace_comparison(record_a, record_b):
    """两次自动跑的逐歩判定并排对照（纯文本）。

    任一侧没有逐歩数据（旧记录）就整列标「无逐歩数据」，不补造。
    record_b 可以是 None（只有一次跑分时），右侧标「暂无第二次」。
    """
    def head(record):
        if record is None:
            return "暂无第二次"
        return (f"{record.get('model', '?')} · {record.get('time', '?')} · "
                f"循环 {record.get('correct', 0)}/{record.get('steps', 0)} · "
                f"{trace_summary(record.get('step_trace'))}")

    lines = [f"左：{head(record_a)}", f"右：{head(record_b)}",
             "步号｜左判定｜右判定"]
    max_step = 0
    for record in (record_a, record_b):
        for row in (record or {}).get("step_trace") or []:
            max_step = max(max_step, int(row.get("step") or 0))
        max_step = max(max_step, int((record or {}).get("steps") or 0))
    for step in range(1, max_step + 1):
        left = _trace_verdict_at(record_a, step)
        right = ("暂无第二次" if record_b is None
                 else _trace_verdict_at(record_b, step))
        lines.append(f"第 {step} 步｜{left}｜{right}")
    return "\n".join(lines)

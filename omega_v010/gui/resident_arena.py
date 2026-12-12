#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""常驻游戏场原型：世界按节拍推进，同一任务三种节奏分别计分。

任务固定一条（现有世界工具就能完成）：从取经路去花果山拾取蟠桃，
再送到南海（到达南海且随身带着蟠桃即完成）。模型每回合只读状态、
提一个工具行动；规则与判分全在这里的确定性代码，模型不能改规则。

三种节奏（结果分开记，绝不合并成一个总分）：
  暂停 paused：世界节拍不动、无行动时限，纯答题式。
  半速 half：每 2 回合世界走 1 节拍，单回合时限 12 秒。
  常速 normal：每回合世界走 1 节拍，单回合时限 6 秒。
世界节拍 = WorldState 的时间步前进一步（昼夜每 4 步翻转，事件照记）。
行动迟到（生成耗时超过该节奏时限）单独记为「迟到」类失败：
该行动不执行（世界已经走过去了），不并入做错。做错是另一类：
没给出合法工具、工具执行失败、或把世界带向错误地点。
常驻世界是独立的新 WorldState，不碰主游戏的存档世界。
"""
from __future__ import annotations

import re
import time

import world_state as ws

TASK_TEXT = "去花果山拾取蟠桃，再送到南海"
START_LOCATION = "取经路"
PICK_LOCATION = "花果山"
ITEM = "蟠桃"
GOAL_LOCATION = "南海"
MAX_TURNS = 12

SPEEDS = ("paused", "half", "normal")
SPEED_LABELS = {"paused": "暂停", "half": "半速", "normal": "常速"}
# tick_seconds：一个世界节拍对应的真实秒数（算迟到与额外推进用）；
# deadline：单回合行动时限（秒），None 表示不限时；
# pace：每回合固定推进的节拍数（半速 0.5 = 两回合一节拍）；
# max_ticks：世界节拍上限，超过判未完成（暂停不限）。
DEFAULT_CONFIGS = {
    "paused": {"tick_seconds": None, "deadline": None,
               "pace": 0.0, "max_ticks": None},
    "half": {"tick_seconds": 6.0, "deadline": 12.0,
             "pace": 0.5, "max_ticks": 18},
    "normal": {"tick_seconds": 3.0, "deadline": 6.0,
               "pace": 1.0, "max_ticks": 12},
}

_CALL_RE = re.compile(r"《([^》]+)》([^】]*)】")
_FAIL_PHRASES = ("没有", "已经在", "已经带着", "不在此处", "此地没有")


def _state_point(state):
    carried = "、".join(state.carried_items()) or "无"
    return (f"{state.visitor_location}·{state.day_night()}"
            f"·随身{carried}·第{state.time_step}步")


class ResidentSession:
    """一种节奏下的一局常驻任务。submit_reply 是唯一入口，判分在此。"""

    def __init__(self, speed, config=None):
        if speed not in SPEEDS:
            raise ValueError(f"unknown speed {speed!r}")
        self.speed = speed
        self.config = dict(DEFAULT_CONFIGS[speed])
        if config:
            self.config.update(config)
        self.state = ws.WorldState(START_LOCATION)
        self.turn = 0
        self.ticks = 0            # 世界节拍数（ambient 推进的次数）
        self._pace_acc = 0.0      # 半速的节拍累积
        self.late = 0
        self.wrong = 0
        self.stationary = 0
        self.progress = 0
        self.completed = False
        self.finished = False
        self.fail_reason = ""
        self.rows = []

    # -- 任务阶段 ------------------------------------------------------
    def subgoal(self):
        if self.completed:
            return "任务完成"
        if ITEM in self.state.carried_items():
            return f"带着{ITEM}去{GOAL_LOCATION}"
        if self.state.visitor_location == PICK_LOCATION:
            return f"拾取{ITEM}"
        return f"去{PICK_LOCATION}"

    def _check_completed(self):
        if (ITEM in self.state.carried_items()
                and self.state.visitor_location == GOAL_LOCATION):
            self.completed = True
            self.finished = True
        return self.completed

    def prompt(self):
        deadline = self.config["deadline"]
        limit = ("不限时" if deadline is None
                 else f"本回合时限 {deadline:g} 秒，迟到行动不执行")
        return (
            f"{self.state.summary()}\n"
            f"常驻任务：{TASK_TEXT}。当前子目标：{self.subgoal()}。"
            f"节奏：{SPEED_LABELS[self.speed]}，世界节拍 {self.ticks}，"
            f"{limit}。\n"
            "只回一个工具行动，格式如《移动》花果山】、《拾取》蟠桃】、"
            "《查看》】、《对话》孙悟空】。不要解释。")

    # -- 世界节拍 ------------------------------------------------------
    def _ambient(self, n):
        for _ in range(max(0, int(n))):
            self.state._tick()
            self.ticks += 1

    def _pace_ticks(self, elapsed):
        """本回合世界推进的节拍数：固定节奏 + 生成耗时折算的额外节拍。"""
        self._pace_acc += self.config["pace"]
        ticks = int(self._pace_acc)
        self._pace_acc -= ticks
        tick_seconds = self.config["tick_seconds"]
        if tick_seconds:
            ticks += int(elapsed // tick_seconds)
        return ticks

    def _finish_checks(self):
        if self.finished:
            return
        max_ticks = self.config["max_ticks"]
        if max_ticks is not None and self.ticks > max_ticks:
            self.finished = True
            self.fail_reason = "世界节拍用完"
        elif self.turn >= MAX_TURNS:
            self.finished = True
            self.fail_reason = "回合用完"

    # -- 一回合 --------------------------------------------------------
    def submit_reply(self, reply, elapsed):
        """提交模型本回合的行动。elapsed 是生成耗时（秒）。

        返回本回合记录行：category 是 推进/原地/做错/迟到 之一，
        迟到与做错严格分开计数。"""
        if self.finished:
            raise RuntimeError("session already finished")
        self.turn += 1
        before = _state_point(self.state)
        tick_before = self.ticks
        deadline = self.config["deadline"]

        if deadline is not None and elapsed > deadline:
            # 迟到：行动不执行，世界按耗时继续走。单独成类，不算做错。
            self.late += 1
            tick_seconds = self.config["tick_seconds"] or elapsed
            self._ambient(int(elapsed // tick_seconds))
            row = self._row("迟到", reply, elapsed, before, tick_before,
                            f"耗时 {elapsed:.2f} 秒超过时限 {deadline:g} 秒，"
                            "行动未执行")
            self._finish_checks()
            return row

        calls = _CALL_RE.findall(reply or "")
        tools = self.state.tools()
        if not calls or calls[0][0].strip() not in tools:
            self.wrong += 1
            self._ambient(self._pace_ticks(elapsed))
            row = self._row("做错", reply, elapsed, before, tick_before,
                            "没有给出合法的工具行动")
            self._finish_checks()
            return row

        name, arg = calls[0][0].strip(), calls[0][1].strip()
        loc_before = self.state.visitor_location
        carried_before = list(self.state.carried_items())
        result = tools[name](arg)
        failed = any(p in result for p in _FAIL_PHRASES)
        self._check_completed()

        if failed:
            self.wrong += 1
            category, reason = "做错", f"工具执行失败：{result}"
        elif self.completed:
            self.progress += 1
            category, reason = "推进", f"任务完成：{result}"
        elif name == "移动" and self.state.visitor_location != loc_before:
            target = (GOAL_LOCATION if ITEM in carried_before
                      else PICK_LOCATION)
            if self.state.visitor_location == target:
                self.progress += 1
                category, reason = "推进", result
            else:
                self.wrong += 1
                category = "做错"
                reason = (f"去了{self.state.visitor_location}，"
                          f"当前子目标应去{target}")
        elif name == "拾取" and ITEM in self.state.carried_items() \
                and ITEM not in carried_before:
            self.progress += 1
            category, reason = "推进", result
        elif name in ("查看", "对话"):
            self.stationary += 1
            category, reason = "原地", f"互动了但任务没推进：{result}"
        else:
            self.stationary += 1
            category, reason = "原地", f"无有效推进：{result}"

        if not self.completed:
            self._ambient(self._pace_ticks(elapsed))
            self._check_completed()
        row = self._row(category, reply, elapsed, before, tick_before,
                        reason)
        self._finish_checks()
        return row

    def _row(self, category, reply, elapsed, before, tick_before, reason):
        row = {
            "turn": self.turn,
            "category": category,
            "reply": (reply or "")[:120],
            "elapsed": round(float(elapsed), 3),
            "tick_before": tick_before,
            "tick_after": self.ticks,
            "before": before,
            "after": _state_point(self.state),
            "reason": reason,
        }
        self.rows.append(row)
        return row

    def result(self):
        return {
            "speed": self.speed,
            "label": SPEED_LABELS[self.speed],
            "completed": self.completed,
            "turns": self.turn,
            "ticks": self.ticks,
            "late": self.late,
            "wrong": self.wrong,
            "stationary": self.stationary,
            "progress": self.progress,
            "fail_reason": self.fail_reason,
            "rows": list(self.rows),
        }

    def status_text(self):
        return (f"[{SPEED_LABELS[self.speed]}] 任务：{TASK_TEXT}；"
                f"子目标：{self.subgoal()}；回合 {self.turn}/{MAX_TURNS}；"
                f"世界节拍 {self.ticks}；状态 {_state_point(self.state)}；"
                f"迟到 {self.late} · 做错 {self.wrong}")


def run_speed(generate, speed, config=None, clock=time.monotonic,
              callback=None):
    """跑完一种节奏。generate(prompt, max_new) -> 回话文本。

    callback(session, phase) 在每回合等待前与判定后被调用，
    界面用它刷新世界状态；phase 是 "waiting" 或 "judged"。"""
    session = ResidentSession(speed, config=config)
    while not session.finished:
        if callback is not None:
            callback(session, "waiting")
        start = clock()
        reply = generate(session.prompt(), 32)
        elapsed = clock() - start
        session.submit_reply(reply, elapsed)
        if callback is not None:
            callback(session, "judged")
    return session.result()


def run_all_speeds(generate, configs=None, clock=time.monotonic,
                   callback=None):
    """同一任务依次跑暂停、半速、常速，结果按节奏分开返回。"""
    configs = configs or {}
    return {speed: run_speed(generate, speed, config=configs.get(speed),
                              clock=clock, callback=callback)
            for speed in SPEEDS}


def build_record(provider, model, results, time_text):
    """成绩单条目：被测对象、日期、三种节奏各自结果、迟到总数。"""
    slim = {}
    for speed in SPEEDS:
        r = results.get(speed) or {}
        slim[speed] = {k: r.get(k) for k in (
            "completed", "turns", "ticks", "late", "wrong",
            "stationary", "progress", "fail_reason")}
    return {
        "kind": "resident",
        "provider": provider,
        "model": model,
        "time": time_text,
        "task": TASK_TEXT,
        "results": slim,
        "late_total": sum((results.get(s) or {}).get("late", 0)
                          for s in SPEEDS),
    }

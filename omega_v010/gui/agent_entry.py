#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Omega World 本地 agent 入口：让本机 agent 读状态、交动作、走完一程。

只在本机使用。护栏（代码层落实，不是口头承诺）：
- 无任何网络调用：本模块不 import 网络库，不接受密钥、不转发密钥、不抽成。
  调用方若用云端模型，只能用玩家自己的账号、自己的密钥，在它自己进程里调用；
  本入口只收动作文本，永远看不到密钥。
- 无公开排行榜：成绩只写本地 save_dir/benchmark_results.json，不上传。
- 调用方不能改规则：只暴露 start/state/act/finish；节奏配置、时限、
  判分全在 resident_arena 的确定性代码里，act 只收一个工具行动文本，
  非法行动按做错计，改不了世界规则。
- 见证走空白经页（exam.append_scripture，本地哈希链账本）。

用法一（Python 调用）：
    from agent_entry import AgentEntry
    entry = AgentEntry(save_dir="agent_local", actor="my-agent")
    s = entry.start("paused")          # 进入一程，拿到确定性状态
    while not s["finished"]:
        action = my_model(s["prompt"]) # 调用方自己的模型/逻辑
        s = entry.act(s["session"], action)
    out = entry.finish(s["session"])   # 见证 + 本地成绩单

用法二（JSON-lines 命令行，供任意语言的本地 agent）：
    python3 agent_entry.py serve --save-dir agent_local --actor my-agent
    stdin 每行一个 JSON：{"cmd":"start","speed":"paused"}
                         {"cmd":"act","session":"...","action":"《移动》花果山】"}
                         {"cmd":"state","session":"..."}
                         {"cmd":"finish","session":"..."}
    stdout 每行回一个 JSON。

用法三（假模型全程验证，只证明入口可用，不是真实模型成绩）：
    python3 agent_entry.py demo --save-dir agent_local
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import benchmark
import exam
import resident_arena as arena

SPEEDS = arena.SPEEDS


class AgentEntry:
    """一程 = 一种节奏下的常驻任务。状态只读，动作经确定性代码判分。"""

    def __init__(self, save_dir="agent_local", actor="local-agent"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.actor = str(actor)[:64] or "local-agent"
        self._sessions = {}
        self._results = {}   # speed -> result，本入口内累计，供成绩单

    # -- 内部 ----------------------------------------------------------
    def _state_view(self, sid, sess, row=None):
        st = sess.state
        view = {
            "session": sid,
            "speed": sess.speed,
            "task": arena.TASK_TEXT,
            "subgoal": sess.subgoal(),
            "turn": sess.turn,
            "max_turns": arena.MAX_TURNS,
            "ticks": sess.ticks,
            "finished": sess.finished,
            "completed": sess.completed,
            "fail_reason": sess.fail_reason,
            "state": {
                "location": st.visitor_location,
                "day_night": st.day_night(),
                "carried": list(st.carried_items()),
                "time_step": st.time_step,
            },
            "late": sess.late,
            "wrong": sess.wrong,
            "prompt": None if sess.finished else sess.prompt(),
        }
        if row is not None:
            view["last_row"] = row
        return view

    def _get(self, sid):
        if sid not in self._sessions:
            raise KeyError(f"unknown session {sid!r}")
        return self._sessions[sid]

    # -- 公开入口（只有这四个） ----------------------------------------
    def start(self, speed="paused"):
        if speed not in SPEEDS:
            raise ValueError(f"speed must be one of {SPEEDS}")
        sid = uuid.uuid4().hex[:12]
        sess = arena.ResidentSession(speed)
        self._sessions[sid] = {"sess": sess, "t0": time.monotonic()}
        return self._state_view(sid, sess)

    def state(self, sid):
        rec = self._get(sid)
        rec["t0"] = time.monotonic()
        return self._state_view(sid, rec["sess"])

    def act(self, sid, action):
        """提交一个工具行动文本。耗时由入口实测（自上次读状态起），
        调用方报不了假耗时；迟到/做错由确定性代码判定。"""
        rec = self._get(sid)
        sess = rec["sess"]
        if sess.finished:
            raise RuntimeError("session already finished; call finish()")
        elapsed = time.monotonic() - rec["t0"]
        row = sess.submit_reply(str(action or ""), elapsed)
        rec["t0"] = time.monotonic()
        return self._state_view(sid, sess, row=row)

    def finish(self, sid):
        """收尾：写本地成绩单 + 空白经页见证，返回两者。只写本地。"""
        rec = self._get(sid)
        sess = rec["sess"]
        if not sess.finished:
            raise RuntimeError("session not finished yet")
        result = sess.result()
        self._results[sess.speed] = result
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        record = arena.build_record("local-agent", self.actor,
                                    self._results, now)
        record["entry"] = "agent_entry"
        runs = benchmark.append_run(
            self.save_dir / benchmark.RESULTS_FILE, record)
        done = "完成" if result["completed"] else "未完成"
        witness_line = (
            f"{self.actor} 走完一程（{result['label']}节奏，{done}，"
            f"{result['turns']} 回合，迟到 {result['late']}，"
            f"做错 {result['wrong']}）。")
        exam.append_scripture(self.save_dir, witness_line,
                              actor=self.actor)
        del self._sessions[sid]
        return {
            "witness": witness_line,
            "scorecard": record,
            "scorecard_file": str(self.save_dir / benchmark.RESULTS_FILE),
            "scorecard_runs_total": len(runs),
            "result": {k: result[k] for k in (
                "speed", "label", "completed", "turns", "ticks",
                "late", "wrong", "stationary", "progress",
                "fail_reason")},
        }


def fake_model(prompt):
    """假模型：只按提示里的子目标回固定行动。仅用于验证入口全程可用，
    不是真实模型，其成绩不能表述为模型能力。"""
    if "拾取蟠桃" in prompt and "子目标：拾取" in prompt:
        return "《拾取》蟠桃】"
    if "带着蟠桃去南海" in prompt:
        return "《移动》南海】"
    return "《移动》花果山】"


def run_demo(save_dir):
    """假模型三节奏各走一程，返回验证记录 dict。"""
    entry = AgentEntry(save_dir=save_dir, actor="fake-model-demo")
    journeys = []
    for speed in SPEEDS:
        view = entry.start(speed)
        rows = []
        while not view["finished"]:
            view = entry.act(view["session"], fake_model(view["prompt"]))
            rows.append(view["last_row"])
        out = entry.finish(view["session"])
        journeys.append({"speed": speed, "rows": rows, **out})
    return {
        "kind": "fake-model-validation",
        "note": "假模型全程验证：只证明本地入口可用，不是真实模型成绩。",
        "journeys": journeys,
    }


def serve(save_dir, actor, instream=None, outstream=None):
    instream = instream or sys.stdin
    outstream = outstream or sys.stdout
    entry = AgentEntry(save_dir=save_dir, actor=actor)
    for line in instream:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "start":
                resp = entry.start(req.get("speed", "paused"))
            elif cmd == "state":
                resp = entry.state(req["session"])
            elif cmd == "act":
                resp = entry.act(req["session"], req.get("action", ""))
            elif cmd == "finish":
                resp = entry.finish(req["session"])
            else:
                raise ValueError(f"unknown cmd {cmd!r}")
            resp = {"ok": True, **resp}
        except Exception as e:  # 错误也回 JSON，不让调用方猜
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        outstream.write(json.dumps(resp, ensure_ascii=False) + "\n")
        outstream.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Omega World 本地 agent 入口")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("demo", "serve"):
        p = sub.add_parser(name)
        p.add_argument("--save-dir", default="agent_local")
        p.add_argument("--actor", default="local-agent")
    args = ap.parse_args(argv)
    if args.cmd == "demo":
        print(json.dumps(run_demo(args.save_dir),
                         ensure_ascii=False, indent=2))
    else:
        serve(args.save_dir, args.actor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

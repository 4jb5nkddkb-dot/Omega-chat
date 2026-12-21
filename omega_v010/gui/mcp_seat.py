#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Omega World MCP 风格工具座位（v26 随包发布）。

在 v23 agent_entry 之上加一层 MCP 风格 JSON-RPC 2.0 stdio 接口：
initialize / tools/list / tools/call。只暴露四个工具：
  omega_start   进入一程，返回玩家可见状态
  omega_state   只读玩家可见状态
  omega_act     提交一个合法动作（确定性代码裁决）
  omega_finish  收尾，拿回见证 + 本地成绩单
没有改规则、改分数、改时限的工具；未知工具名直接拒绝。
不收密钥、不联网（无网络 import）、分数只存本地 save_dir。

用法：python3 mcp_seat.py serve --save-dir agent_local --actor my-agent
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_entry import AgentEntry  # noqa: E402

TOOLS = [
    {"name": "omega_start", "description": "进入一程，返回玩家可见状态（地点/昼夜/随身/子目标/提示）。",
     "inputSchema": {"type": "object", "properties": {"speed": {"type": "string", "enum": ["paused", "half", "normal"], "default": "paused"}}}},
    {"name": "omega_state", "description": "只读当前玩家可见状态，不改变世界。",
     "inputSchema": {"type": "object", "properties": {"session": {"type": "string"}}, "required": ["session"]}},
    {"name": "omega_act", "description": "提交一个工具行动文本，如《移动》花果山】。合法与否由游戏确定性代码裁决。",
     "inputSchema": {"type": "object", "properties": {"session": {"type": "string"}, "action": {"type": "string"}}, "required": ["session", "action"]}},
    {"name": "omega_finish", "description": "一程结束后收尾，返回见证与本地成绩单（只存本地）。",
     "inputSchema": {"type": "object", "properties": {"session": {"type": "string"}}, "required": ["session"]}},
]
TOOL_NAMES = {t["name"] for t in TOOLS}

class McpSeat:
    def __init__(self, save_dir="agent_local", actor="mcp-agent"):
        self.entry = AgentEntry(save_dir=save_dir, actor=actor)

    def handle(self, req):
        method, rid = req.get("method"), req.get("id")
        params = req.get("params") or {}
        try:
            if method == "initialize":
                result = {"protocolVersion": "2024-11-05",
                          "capabilities": {"tools": {}},
                          "serverInfo": {"name": "omega-world-seat", "version": "v26"}}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                name, args = params.get("name"), params.get("arguments") or {}
                if name not in TOOL_NAMES:
                    raise ValueError(f"unknown tool {name!r}: 座位只提供 {[t['name'] for t in TOOLS]}，没有改规则/改分数入口")
                if name == "omega_start":
                    out = self.entry.start(args.get("speed", "paused"))
                elif name == "omega_state":
                    out = self.entry.state(args["session"])
                elif name == "omega_act":
                    out = self.entry.act(args["session"], args.get("action", ""))
                else:
                    out = self.entry.finish(args["session"])
                result = {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                          "structuredContent": out, "isError": False}
            else:
                raise ValueError(f"unknown method {method!r}")
            return {"jsonrpc": "2.0", "id": rid, "result": result}
        except Exception as e:
            return {"jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32000, "message": f"{type(e).__name__}: {e}"}}

def serve(save_dir, actor):
    seat = McpSeat(save_dir, actor)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        sys.stdout.write(json.dumps(seat.handle(json.loads(line)), ensure_ascii=False) + "\n")
        sys.stdout.flush()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["serve"])
    ap.add_argument("--save-dir", default="agent_local"); ap.add_argument("--actor", default="mcp-agent")
    a = ap.parse_args(); serve(a.save_dir, a.actor)

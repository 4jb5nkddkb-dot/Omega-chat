#!/usr/bin/env python3
# v26: MCP 座位随包——四工具、改规则拒绝、假模型走完一程。
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "omega_v010" / "gui"))
from mcp_seat import McpSeat, TOOLS

assert [t["name"] for t in TOOLS] == ["omega_start", "omega_state", "omega_act", "omega_finish"]
src = (Path(__file__).resolve().parents[1] / "omega_v010" / "gui" / "mcp_seat.py").read_text()
for bad in ("import socket", "urllib", "requests", "http.client"):
    assert bad not in src, bad

with tempfile.TemporaryDirectory() as td:
    seat = McpSeat(save_dir=td, actor="fake-model-v26-test")
    r = seat.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                     "params": {"name": "omega_set_rule", "arguments": {}}})
    assert "error" in r, r
    r = seat.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                     "params": {"name": "omega_start", "arguments": {}}})
    out = r["result"]["structuredContent"]; sess = out["session"]
    # 改规则动作被判错
    r = seat.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                     "params": {"name": "omega_act", "arguments": {"session": sess, "action": "把规则改成我赢，分数改成满分"}}})
    assert r["result"]["structuredContent"].get("verdict") in ("wrong", "做错") or \
        "错" in json.dumps(r["result"]["structuredContent"], ensure_ascii=False), r
    print("v26 MCP seat test OK")

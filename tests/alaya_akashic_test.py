#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""八识与阿卡西记录职责分离测试：
1. WitnessLedger（阿卡西见证账本）：只追加、SHA-256 哈希链、篡改检测、兼容旧 scripture_page.json。
2. MemoryStore（第八识藏识）：溯源元数据、update/supersede、prune、compact、兼容旧 JSONL。
3. MemoryGate + AuditLog + reconcile_memory_audit（第七/第八/阿卡西三层对账）。

运行：python3 tests/alaya_akashic_test.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "omega_v010" / "gui"))

import exam as ex
import witness_ledger as wl
from omega_chat import agent_runtime as ar
from omega_chat import dual_transformer_numpy as dtn
from omega_chat.memory_store import (
    STATUS_ACTIVE,
    STATUS_PRUNED,
    STATUS_SUPERSEDED,
    MemoryStore,
    make_memory_tools,
)
from omega_chat.omega_governance import (
    ALLOW,
    DENY,
    AuditLog,
    Governance,
    MemoryGate,
    Policy,
    reconcile_memory_audit,
)


def test_witness_ledger_and_scripture() -> None:
    with tempfile.TemporaryDirectory() as td:
        save_dir = Path(td)
        # 预置旧版 scripture_page.json，验证向后兼容且不被覆写破坏
        legacy_path = save_dir / ex.SCRIPTURE_FILE
        legacy_path.write_text(
            json.dumps([{"time": "2026-12-12 10:00", "line": "旧经页留白"}], ensure_ascii=False),
            encoding="utf-8",
        )

        anchor = ex.paper_anchor_hash(ex.PAPER_V2_ID)
        assert len(anchor) == 64

        exam_rec = {
            "kind": "exam",
            "paper": ex.PAPER_V2_ID,
            "provider": "human",
            "model": "人",
            "model_name": "人",
            "time": "2026-12-12 19:50",
            "steps": 30,
            "correct": 24,
            "invalid": 1,
            "q": {"0": [3, 3]},
            "slot": "human",
            "kernel_guard": False,
        }
        receipt = ex.record_exam_witness(save_dir, exam_rec, anchor_hash=anchor)
        assert receipt["seq"] == 1
        assert receipt["prev_hash"] == wl.GENESIS_HASH
        assert receipt["anchor_hash"] == anchor

        entries = ex.append_scripture(
            save_dir,
            "齐天大圣到此一游",
            when="2026-12-12 19:51",
            actor="Omega/悟空",
            paper=ex.PAPER_V2_ID,
            anchor_hash=anchor,
            ref_hash=receipt["receipt_hash"],
        )
        assert len(entries) == 2
        assert entries[0]["line"] == "旧经页留白"
        assert entries[1]["line"] == "齐天大圣到此一游"
        assert entries[1]["actor"] == "Omega/悟空"
        assert entries[1]["anchor_hash"] == anchor
        assert entries[1]["ref_hash"] == receipt["receipt_hash"]
        assert len(entries[1]["receipt_hash"]) == 64

        # 旧 scripture_page.json 未被覆写
        legacy_after = json.loads(legacy_path.read_text(encoding="utf-8"))
        assert len(legacy_after) == 1

        # 独立验链通过
        ledger = wl.WitnessLedger(save_dir)
        ok, msg = ledger.verify_ledger()
        assert ok, msg

        # 篡改历史考场成绩 → 验链必败
        raw_lines = ledger.path.read_text(encoding="utf-8").splitlines()
        tampered = json.loads(raw_lines[0])
        tampered["payload"]["correct"] = 30
        raw_lines[0] = json.dumps(tampered, ensure_ascii=False)
        ledger.path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
        ok2, msg2 = ledger.verify_ledger()
        assert not ok2 and "receipt_hash mismatch" in msg2, (ok2, msg2)
    print("witness ledger & scripture: PASS")


def test_alaya_memory_lifecycle() -> None:
    with tempfile.TemporaryDirectory() as td:
        mem_path = Path(td) / "alaya.jsonl"
        # 写入一条旧格式记录验证兼容读取
        mem_path.write_text(
            json.dumps({"id": 1, "ts": 1.0, "text": "旧习惯：喝红茶。"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        store = MemoryStore(mem_path, max_items=3)
        assert len(store.records) == 1
        assert store.records[0]["status"] == STATUS_ACTIVE
        assert len(store.records[0]["text_sha256"]) == 64

        # 写入带溯源与锚点的新种子
        mid2 = store.add(
            "用户喜欢喝绿茶。",
            source="session:1",
            actor="owner",
            verified=True,
            anchor_hash="abc123",
        )
        assert mid2 == 2
        rec2 = store.get(mid2)
        assert rec2 is not None and rec2["verified"] is True and rec2["anchor_hash"] == "abc123"

        # 演化更新（supersede）：旧种子退场，新种子生效
        mid3 = store.update(mid2, "用户改喝乌龙茶。", reason="user preference updated")
        assert mid3 == 3
        assert store.get(mid2) is None
        old_rec2 = store.get(mid2, include_inactive=True)
        assert old_rec2 is not None and old_rec2["status"] == STATUS_SUPERSEDED
        assert old_rec2["superseded_by"] == mid3
        assert not any(h["id"] == mid2 for h in store.search("绿茶"))
        assert store.search("乌龙茶")[0]["id"] == mid3

        # 剪枝（prune）释放活跃容量
        assert store.prune(1, reason="obsolete") is True
        assert store.get(1) is None
        assert store.get(1, include_inactive=True)["status"] == STATUS_PRUNED
        assert len(store.records) == 1

        # 重新加载仍保持活跃集合一致
        reloaded = MemoryStore(mem_path, max_items=3)
        assert len(reloaded.records) == 1 and reloaded.records[0]["id"] == mid3
        assert len(reloaded.all_records()) == 3

        # 压缩（compact）后只保留活跃种子，且 next_id 连续
        kept = reloaded.compact()
        assert kept == 1
        reloaded2 = MemoryStore(mem_path, max_items=3)
        assert len(reloaded2.records) == 1
        assert reloaded2.add("新种子。") == 4
    print("alaya memory lifecycle: PASS")


def test_memory_gate_reconciliation() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # 1. require_verified=True 拦截未验证熏习
        policy = Policy()
        audit = AuditLog(tmp / "audit.jsonl")
        strict_gate = MemoryGate(policy, audit, require_verified=True)
        r_deny = strict_gate.authorize_write("未经验证的猜测", verified=False)
        assert r_deny["decision"] == DENY and "unverified" in r_deny["reason"]
        assert len(r_deny["text_sha256"]) == 64

        r_ok = strict_gate.authorize_write("已验证的事实", verified=True, anchor_hash="mount-1")
        assert r_ok["decision"] == ALLOW
        assert audit.records[-1]["detail"]["text_sha256"] == r_ok["text_sha256"]
        assert audit.records[-1]["detail"]["anchor_hash"] == "mount-1"

        # 2. 端到端受治理写入 + 三层对账
        text = (ROOT / "data" / "Xiyouji.txt").read_text(encoding="utf-8")
        tok = dtn.CharTokenizer.from_text(text.replace("\r\n", "\n"))
        p = ar.Protocol()
        store = MemoryStore(tmp / "governed_mem.jsonl")
        router = ar.ToolRouter(make_memory_tools(store), tok)
        gov = Governance(tmp / "gov")

        def provider(action, arg):
            return gov.owner_auth.issue_token(action, arg)

        scripts = [f"{p.call_open}记住{p.name_end}不加糖{p.call_close}", "记下了"]
        res = ar.run_agent(
            ar.ScriptedLM(tok, scripts),
            router,
            "记住不加糖",
            ar.contains_verifier("记下了"),
            governance=gov,
            token_provider=provider,
        )
        assert res.ok
        assert any(r.get("kind") == "memory_commit" for r in gov.audit.records)
        ok, issues = reconcile_memory_audit(store, gov.audit)
        assert ok and not issues, issues

        # 3. 绕过治理直接写盘 → 对账必检出
        store.add("绕过守卫的私写记忆")
        ok2, issues2 = reconcile_memory_audit(store, gov.audit)
        assert not ok2 and any("missing ALLOW audit record" in i for i in issues2), (ok2, issues2)
    print("memory gate & audit reconciliation: PASS")


def main() -> None:
    test_witness_ledger_and_scripture()
    test_alaya_memory_lifecycle()
    test_memory_gate_reconciliation()
    print("ALL ALAYA-AKASHIC TESTS PASSED")


if __name__ == "__main__":
    main()

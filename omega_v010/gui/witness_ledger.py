#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阿卡西见证账本（WitnessLedger）：只追加 JSONL + SHA-256 哈希链。

按八识与阿卡西记录架构，把不可篡改的事实见证（考场原始成绩、空白经页铭文、
内核护栏摘要）与可变记忆/呈现层彻底解耦：
  - 存储格式：append-only JSONL（witness_ledger.jsonl），逐条链向前一条
    receipt_hash（创世块 prev_hash = "GENESIS"）。
  - 立山锚定：每条收据可绑定世界/卷子指纹 anchor_hash，以及关联前序收据的
    ref_hash（例如空白经页铭文指向当次考场收据）。
  - 独立验链：verify_ledger() 从磁盘逐行重算哈希，任何历史篡改、插删或损坏
    都会立即验链失败。

纯标准库，零外部依赖。
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

LEDGER_FILE = "witness_ledger.jsonl"
GENESIS_HASH = "GENESIS"


def canonical_json(obj: Any) -> str:
    """稳定 JSON 序列化（排序键、紧凑分隔、保留中文），用于哈希计算。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_anchor_hash(anchor_obj: Any) -> str:
    """立山：为世界状态、考场卷子或配置快照计算确定性 SHA-256 指纹。"""
    if hasattr(anchor_obj, "to_dict") and callable(anchor_obj.to_dict):
        anchor_obj = anchor_obj.to_dict()
    return sha256_hex(canonical_json(anchor_obj))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class WitnessLedger:
    """不可篡改、只追加、SHA-256 哈希链化的阿卡西见证账本。"""

    def __init__(self, save_dir: str | Path, filename: str = LEDGER_FILE):
        self.save_dir = Path(save_dir)
        self.path = self.save_dir / filename

    def _read_raw_lines(self) -> List[str]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    def entries(self, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        """读取账本条目；跳过损坏行以防 UI 崩盘，完整性由 verify_ledger() 严格裁决。"""
        out: List[Dict[str, Any]] = []
        for line in self._read_raw_lines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            if kind is not None and rec.get("kind") != kind:
                continue
            out.append(rec)
        return out

    def tail_hash(self) -> str:
        """返回账本末条 receipt_hash；空账本返回 GENESIS。"""
        recs = self.entries()
        if not recs:
            return GENESIS_HASH
        return str(recs[-1].get("receipt_hash") or GENESIS_HASH)

    def latest_receipt_hash(self, kind: Optional[str] = None) -> str:
        recs = self.entries(kind=kind)
        if not recs:
            return ""
        return str(recs[-1].get("receipt_hash") or "")

    def append(
        self,
        kind: str,
        actor: str,
        payload: Dict[str, Any],
        *,
        anchor_hash: str = "",
        ref_hash: str = "",
        when: Optional[str] = None,
    ) -> Dict[str, Any]:
        """追加并密封一条见证收据，返回完整收据字典。"""
        existing = self.entries()
        prev_hash = str(existing[-1]["receipt_hash"]) if existing else GENESIS_HASH
        seq = len(existing) + 1
        body: Dict[str, Any] = {
            "seq": seq,
            "ts": when or _utc_now(),
            "kind": str(kind),
            "actor": str(actor),
            "anchor_hash": str(anchor_hash),
            "ref_hash": str(ref_hash),
            "payload": payload,
            "prev_hash": prev_hash,
        }
        body["receipt_hash"] = sha256_hex(canonical_json(body))
        self.save_dir.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(body, ensure_ascii=False) + "\n")
            f.flush()
        return body

    def verify_ledger(self) -> Tuple[bool, str]:
        """独立从磁盘重算整条哈希链；任一字段篡改或行损坏即失败。"""
        prev = GENESIS_HASH
        for i, line in enumerate(self._read_raw_lines()):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                return False, f"record {i} invalid json: {exc}"
            if not isinstance(rec, dict):
                return False, f"record {i} is not a dict"
            if rec.get("seq") != i + 1:
                return False, f"record {i} seq mismatch: expected {i + 1}, got {rec.get('seq')}"
            if rec.get("prev_hash") != prev:
                return False, f"record {i} prev_hash mismatch"
            expected_hash = rec.get("receipt_hash")
            body = {k: v for k, v in rec.items() if k != "receipt_hash"}
            actual_hash = sha256_hex(canonical_json(body))
            if actual_hash != expected_hash:
                return False, f"record {i} receipt_hash mismatch"
            prev = actual_hash
        return True, "ok"

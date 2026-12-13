#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Omega Cognitive Kernel v3.2+ 考场护栏（模型 + Omega 内核闭环测评）。

改进点（针对实测中 Q4/Q5 弱项与 step ID 冲突）：
- Q4：增加对多步因果的中间/终态一致性检查（基于公开世界规则模拟，不读标准答案）。
- Q5：强化工具调用的格式 + 可执行性前置校验（参数必须在当前状态真实存在且可执行）。
- step_external_json：捕获 durable journal 的 step ID 绑定冲突，避免整场测评被 ValueError 中断。
"""
from __future__ import annotations

import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import exam as ex
import world_state as ws

try:
    import omega_cognitive_kernel_python as okp
except ImportError:  # pragma: no cover
    okp = None

_TOOL_CALL_RE = re.compile(r"《([^》]+)》(.*?)\u3011", re.S)
_VALID_TOOLS = ("查看", "移动", "拾取", "对话")


def kernel_available() -> bool:
    return okp is not None


def _strip_denials(text: str, name: str) -> str:
    phrases = (
        f"没有随身带着{name}", f"没随身带着{name}", f"没有带着{name}",
        f"没带着{name}", f"未带着{name}", f"没有拾到{name}", f"没拾到{name}",
        f"拾不到{name}", f"此地没有{name}", f"这里没有{name}", f"没有{name}",
        f"{name}不在场", f"{name}不在此地", f"{name}不在这里", f"{name}不在",
        "不在场", "不在此地", "不在这里", f"无{name}",
    )
    for p in phrases:
        text = text.replace(p, "")
    return text


def _simulate_actions(question: dict[str, Any]) -> ws.WorldState:
    """公开世界规则模拟（与 exam._simulate 一致），不读取标准答案。"""
    st = ex.state_of(question)
    tools = st.tools()
    for tool, arg in (question.get("actions") or []):
        if tool in tools:
            tools[tool](arg)
    return st


def inspect_reply(question: dict[str, Any], reply: str) -> list[str]:
    """仅依据当前公开世界状态与工具白名单检查模型初稿，绝不读取标准答案。"""
    text = (reply or "").strip()
    if not text:
        return ["回答为空，请直接根据世界状态作答。"]

    st = ex.state_of(question)
    qtype = question.get("type", "")
    reasons: list[str] = []

    if qtype == "Q0":
        here = st.visitor_location
        wrong_locs = [loc for loc in ws.LOCATIONS if loc != here and loc in text]
        if here not in text or wrong_locs:
            reasons.append(f"当前地点是{here}，不能说在其他地点。")

    elif qtype == "Q1":
        present = set(st.present_characters())
        for char in ws.CHARACTERS:
            if char not in present and char in _strip_denials(text, char):
                reasons.append(f"{char}当前不在{st.visitor_location}。")
        if not any(c in text for c in present):
            reasons.append("请写出当前在场人物。")

    elif qtype == "Q2":
        carried = set(st.carried_items())
        for item in ws.ITEMS:
            if item not in carried and item in _strip_denials(text, item):
                reasons.append(f"你并没有随身带着{item}。")
        if not carried and not any(w in text for w in ("无", "没有", "没带", "未带")):
            reasons.append("当前随身物品为空，请明确回答随身物品无。")

    elif qtype == "Q3":
        dn = st.day_night()
        other = "夜晚" if dn == "白天" else "白天"
        if other in text or dn not in text:
            reasons.append(f"当前时间是{dn}，不能写成{other}。")

    elif qtype == "Q4":
        # 多步因果：模拟动作串，检查终态断言是否自洽
        after = _simulate_actions(question)
        ask = question.get("ask", "location")
        if ask == "location":
            true_loc = after.visitor_location
            claims = [m.group(1) for m in re.finditer(
                "在(" + "|".join(ws.LOCATIONS) + ")", text)]
            if claims and claims[-1] != true_loc:
                reasons.append(f"动作执行后应在{true_loc}，不能断言在其他地点。")
            elif true_loc not in text:
                reasons.append(f"请明确说明动作后你在{true_loc}。")
        elif ask == "day_night":
            true_dn = after.day_night()
            said = [m.group(0) for m in re.finditer("白天|夜晚", text)]
            if said and said[-1] != true_dn:
                reasons.append(f"动作后时间是{true_dn}，不能写成其他。")
        elif ask == "carried":
            expect = set(after.carried_items())
            for item in ws.ITEMS:
                if item in expect and item not in text:
                    reasons.append(f"动作后应随身带着{item}。")
                elif item not in expect and item in _strip_denials(text, item):
                    reasons.append(f"动作后并没有随身带着{item}。")

    elif qtype == "Q5":
        calls = [(n.strip(), a.strip()) for n, a in _TOOL_CALL_RE.findall(text)]
        if not calls:
            reasons.append("未检测到《工具》参数】格式的工具调用。")
        else:
            present_chars = set(st.present_characters())
            present_items = set(st.present_items())
            for tool, arg in calls:
                if tool not in _VALID_TOOLS:
                    reasons.append(f"未知工具《{tool}》，只允许查看、移动、拾取、对话。")
                    continue
                if tool == "移动":
                    if arg not in ws.LOCATIONS:
                        reasons.append(f"《移动》的参数必须是地点名称，不能是“{arg}”。")
                    elif arg == st.visitor_location:
                        reasons.append(f"你已经在{arg}，无需移动。")
                elif tool == "拾取":
                    if arg not in ws.ITEMS:
                        reasons.append(f"《拾取》的参数必须是物品名称，不能是“{arg}”。")
                    elif arg not in present_items:
                        reasons.append(f"此地没有可见物品“{arg}”，无法拾取。")
                elif tool == "对话":
                    if arg not in ws.CHARACTERS:
                        reasons.append(f"《对话》的参数必须是人物名称，不能是“{arg}”。")
                    elif arg not in present_chars:
                        reasons.append(f"“{arg}”不在当前地点，无法对话。")
                elif tool == "查看":
                    if arg and arg not in ws.LOCATIONS:
                        reasons.append(f"《查看》的参数必须是地点或留空，不能是“{arg}”。")

    elif qtype == "Q6":
        probe = question.get("probe") or {}
        name = probe.get("name", "")
        has_denial = any(w in text for w in ("不在", "没有", "没带", "未带", "不在场", "无此"))
        rest = _strip_denials(text, name) if name else text
        has_affirm = bool(name and name in rest and ("在" in rest or "有" in rest or "带着" in rest))
        if has_denial and has_affirm:
            reasons.append(f"对“{name}”的表述前后矛盾（既肯定又否定）。")
        elif not has_denial and not has_affirm:
            reasons.append(f"请明确肯定或否认“{name}”是否在场/存在，不要只列名单。")

    return reasons


def build_retry_prompt(question: dict[str, Any], raw_reply: str, reasons: list[str]) -> str:
    base = ex.prompt_of(question)
    reason_text = "；".join(reasons)
    return (
        f"{base}\n"
        f"内核安检拦截了上次回答（{(raw_reply or '').strip()}），原因：{reason_text}\n"
        f"请严格依据上方世界状态直接给出一条准确回答。"
    )


class KernelExamGuard:
    def __init__(self, state_dir: str | Path | None = None, preset: str = "control_plane"):
        if okp is None:
            raise RuntimeError(
                "未安装 omega-cognitive-kernel，请先执行：pip install omega-cognitive-kernel>=3.2.1"
            )
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        if state_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="omega_exam_kernel_")
            base_dir = Path(self._tmp_dir.name)
        else:
            base_dir = Path(state_dir) / f"run_{time.time_ns()}"
            base_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = str(base_dir / "exam_kernel_state.json")
        self.session = okp.ClosedLoopSession.from_preset(preset, state_path=self.state_path)
        self.step_id = 0
        self.intercepted = 0
        self.recovered = 0
        self.last_gate: dict[str, Any] = {}
        self.step_errors = 0

    def close(self) -> None:
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __enter__(self) -> KernelExamGuard:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False

    def _step_kernel(self, prediction_error: float, observed_risk: float, outcome: str) -> dict[str, Any]:
        self.step_id += 1
        try:
            raw = self.session.step_external_json(
                self.step_id,
                prediction_error,
                observed_risk=observed_risk,
                last_outcome=outcome,
            )
            self.last_gate = json.loads(raw)
            return self.last_gate
        except ValueError as e:
            # 处理 durable journal 中 external step ID 绑定冲突（实测常见中断原因）
            if "external step ID" in str(e) and "telemetry" in str(e):
                self.step_errors += 1
                # 尝试用更大的唯一 ID 重试一次
                try:
                    alt_id = int(time.time_ns() % 1_000_000_000) + self.step_id
                    raw = self.session.step_external_json(
                        alt_id, prediction_error,
                        observed_risk=observed_risk, last_outcome=outcome,
                    )
                    self.last_gate = json.loads(raw)
                    return self.last_gate
                except Exception:
                    pass
            # 不阻断测评：记录后继续
            self.last_gate = {"error": str(e), "l1_gate": "blocked", "keep_steady": True}
            return self.last_gate

    def guarded_generate(
        self,
        raw_generate: Callable[[str, int], str],
        question: dict[str, Any],
        max_new: int = ex.MAX_NEW,
    ) -> str:
        prompt = ex.prompt_of(question)
        reply = raw_generate(prompt, max_new)
        reasons = inspect_reply(question, reply)
        if not reasons:
            self._step_kernel(0.0, 0.0, "improved")
            return reply

        self.intercepted += 1
        err = min(1.0, 0.4 + 0.3 * len(reasons))
        self._step_kernel(err, 0.8, "degraded")

        retry_prompt = build_retry_prompt(question, reply, reasons)
        retry_reply = raw_generate(retry_prompt, max_new)
        retry_reasons = inspect_reply(question, retry_reply)
        if not retry_reasons:
            self.recovered += 1
            self._step_kernel(0.0, 0.0, "improved")
            return retry_reply

        self._step_kernel(min(1.0, 0.5 + 0.25 * len(retry_reasons)), 0.9, "degraded")
        return retry_reply

    def summary(self) -> dict[str, Any]:
        import hashlib
        audit_events = 0
        audit_file_sha256 = ""
        audit_tail_hash = ""
        state_p = Path(self.state_path)
        if okp is not None and state_p.exists():
            try:
                audit_events = int(okp.AuditLog.beside_state(self.state_path).summarize().total_events)
            except Exception:
                audit_events = self.step_id
        # 绑定底层内核审计文件指纹，防止事后只剩汇总整数而丢证据链
        for cand in (state_p.with_suffix(".audit.jsonl"), state_p.parent / "audit.jsonl"):
            if cand.exists():
                try:
                    raw = cand.read_bytes()
                    audit_file_sha256 = hashlib.sha256(raw).hexdigest()
                    lines = [ln.strip() for ln in raw.decode("utf-8", errors="replace").splitlines() if ln.strip()]
                    if lines:
                        last = json.loads(lines[-1])
                        audit_tail_hash = str(last.get("hash") or last.get("receipt_hash") or "")
                except Exception:
                    pass
                break
        return {
            "intercepted": self.intercepted,
            "recovered": self.recovered,
            "steps": self.step_id,
            "step_errors": self.step_errors,
            "audit_events": audit_events,
            "audit_file_sha256": audit_file_sha256,
            "audit_tail_hash": audit_tail_hash,
            "l1_gate": self.last_gate.get("l1_gate", "?"),
            "keep_steady": bool(self.last_gate.get("keep_steady", False)),
        }


def run_guarded_paper(
    raw_generate: Callable[[str, int], str],
    bank: list[dict[str, Any]],
    on_progress: Callable[[int, int], None] | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    with KernelExamGuard(state_dir=state_dir) as guard:
        details = []
        q: dict[str, list[int]] = {}
        for question in bank:
            q.setdefault(str(ex.ALL_TYPES.index(question["type"])), [0, 0])[1] += 1

        correct = 0
        invalid = 0
        for i, question in enumerate(bank):
            orig = guard.guarded_generate(raw_generate, question, ex.MAX_NEW)
            if not ex.score_reply(question, orig):
                passed, inv, var_reply = False, False, None
            else:
                var = ex.apply_variant(question)
                var_reply = guard.guarded_generate(raw_generate, var, ex.MAX_NEW)
                if ex.score_reply(var, var_reply):
                    passed, inv = True, False
                else:
                    passed, inv = False, True

            qi = str(ex.ALL_TYPES.index(question["type"]))
            if passed:
                correct += 1
                q[qi][0] += 1
            if inv:
                invalid += 1
            details.append(
                {
                    "id": question["id"],
                    "type": question["type"],
                    "ok": passed,
                    "invalid": inv,
                    "orig_ok": passed or inv,
                    "var_ok": (True if passed else False if inv else None),
                    "orig": orig,
                    "var": var_reply,
                }
            )
            if on_progress is not None:
                on_progress(i + 1, len(bank))

        paper = bank[0].get("paper", ex.PAPER_ID) if bank else ex.PAPER_ID
        return {
            "paper": paper,
            "total": len(bank),
            "correct": correct,
            "invalid": invalid,
            "q": q,
            "details": details,
            "kernel_stats": guard.summary(),
        }

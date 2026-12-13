#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Omega-chat 见证层（witness.py）：Shan -> NotShan -> ShanAgain 认知闭环 + 空白经页。

纯 Python 标准库，无第三方依赖，Pythonista 可直接运行。
与 world_state.py（世界状态锚点 + 轻量校验）和 omega_governance.py（规范 JSON + SHA-256）
保持同构：
  - 底层：世界状态哈希作锚、规则校验标记作山壁、原始工程真分如实落盘；
  - 认知层：Shan（先验直行）-> NotShan（碰壁拆解）-> ShanAgain（过山见证）；
  - 呈现层：正向五值（专注/智慧/机灵/诚实/幸运）严格归一到 95.00%，
            余下 5.00% 留作空白经页（inscription），由走过的人自己写。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class HealthRegime(str, Enum):
    """三层认知稳态，与 omega-cognitive-kernel `HealthRegime` 同构。"""

    SHAN = "shan"
    NOT_SHAN = "not_shan"
    SHAN_AGAIN = "shan_again"

    @property
    def is_steady(self) -> bool:
        return self in (HealthRegime.SHAN, HealthRegime.SHAN_AGAIN)


class ErrorAttribution(str, Enum):
    """归因类别，与 omega-cognitive-kernel `ErrorAttribution` 同构。"""

    NONE = "none"
    SENSOR = "sensor"
    MODEL = "model"
    INPUT = "input"


FIVE_VALUE_KEYS = ("专注", "智慧", "机灵", "诚实", "幸运")


def canonical(obj: Any) -> str:
    """稳定 JSON 序列化（排序键、中文原文），与 omega_governance.canonical 对齐。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def anchor_hash_from_world(state: Any) -> str:
    """基于 WorldState 的客观锚点（地点、人物位置、物品位置、步数）生成哈希。"""
    if hasattr(state, "to_dict"):
        snap = state.to_dict()
        anchor_view = {
            "visitor_location": snap.get("visitor_location"),
            "char_loc": snap.get("char_loc"),
            "item_loc": snap.get("item_loc"),
            "time_step": snap.get("time_step"),
        }
    else:
        anchor_view = state
    return sha256_hex(canonical(anchor_view))


def normalize_five_values(raw_dims: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """将正向五值归一到总计 95.00%，余下 5.00% 为空白经页神秘位。"""
    src = raw_dims or {}
    vals = [max(0.1, float(src.get(k, 1.0))) for k in FIVE_VALUE_KEYS]
    total = sum(vals)
    scaled = [round(v / total * 95.0, 2) for v in vals]
    diff = round(95.0 - sum(scaled), 2)
    scaled[0] = round(scaled[0] + diff, 2)
    return dict(zip(FIVE_VALUE_KEYS, scaled))


@dataclass
class WitnessReceipt:
    """一次真实过山（NotShan -> ShanAgain）后签发的可验见证凭证。"""

    cycle_id: int
    anchor_hash: str
    wall_hits: List[str]
    attributions: List[str]
    calibration_note: str
    raw_score: float
    raw_max: float
    phase: str = HealthRegime.SHAN_AGAIN.value
    five_values: Dict[str, float] = field(default_factory=dict)
    inscription: Optional[str] = None
    prev_hash: str = ""
    sealed_at: str = field(default_factory=utc_now)
    receipt_hash: str = ""

    def compute_hash(self) -> str:
        payload = asdict(self)
        payload.pop("receipt_hash", None)
        return sha256_hex(canonical(payload))

    def seal(self) -> "WitnessReceipt":
        self.receipt_hash = self.compute_hash()
        return self

    def verify(self) -> bool:
        return bool(self.receipt_hash) and self.receipt_hash == self.compute_hash()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WitnessReceipt":
        return cls(**data)

    def render_page(self) -> str:
        """渲染面向参与者的见证页（不展示打分，只呈现 95% 五值 + 5% 经页落款）。"""
        parts = [f"{k} {v:.2f}%" for k, v in self.five_values.items()]
        line_values = " · ".join(parts)
        tail = self.inscription if self.inscription else "（最后 5% 留白，待你落笔）"
        return (
            f"【见证 · 第 {self.cycle_id} 圈 · {self.phase}】\n"
            f"{line_values} · 神秘 5.00%\n"
            f"经页落款：{tail}\n"
            f"山锚指纹：{self.anchor_hash[:12]}  凭证指纹：{self.receipt_hash[:12]}"
        )


class ShanTracker:
    """Shan -> NotShan -> ShanAgain 三态滞回追踪器。

    规则：
      1. 连续异常达 enter_not_shan -> 进入 NotShan，记住进入前的 prior_steady；
      2. 仅 Sensor 噪声或未通过 mark_calibrated(..., verified=True) 验证就恢复 ->
         退回 prior_steady，不晋升 ShanAgain；
      3. 存在实质碰壁（Model/Input 或 wall_hit）且校准已验证，再连续健康达
         recover_streak -> 晋升 ShanAgain 并签发 WitnessReceipt。
    """

    def __init__(self, enter_not_shan: int = 2, recover_streak: int = 3) -> None:
        self.enter_not_shan = max(1, int(enter_not_shan))
        self.recover_streak = max(1, int(recover_streak))
        self.regime: HealthRegime = HealthRegime.SHAN
        self.prior_steady: HealthRegime = HealthRegime.SHAN
        self.good_streak: int = 0
        self.bad_streak: int = 0
        self.witness_cycles: int = 0
        self.last_receipt: Optional[WitnessReceipt] = None
        self._wall_hits: List[str] = []
        self._attributions: List[str] = []
        self._calibration_note: Optional[str] = None
        self._calibration_verified: bool = False

    def _clear_episode(self) -> None:
        self._wall_hits.clear()
        self._attributions.clear()
        self._calibration_note = None
        self._calibration_verified = False

    def mark_calibrated(self, note: str, verified: bool = True) -> None:
        """在 NotShan 期间标记已完成受控校准/纠偏及其验证状态。"""
        if self.regime == HealthRegime.NOT_SHAN:
            self._calibration_note = note
            self._calibration_verified = bool(verified)

    def observe(
        self,
        attribution: ErrorAttribution,
        anchor_hash: str,
        wall_hits: Optional[List[str]] = None,
        raw_score: float = 0.0,
        raw_max: float = 30.0,
        raw_dims: Optional[Dict[str, float]] = None,
    ) -> Tuple[HealthRegime, Optional[WitnessReceipt]]:
        hits = list(wall_hits or [])
        receipt: Optional[WitnessReceipt] = None

        if attribution == ErrorAttribution.NONE and not hits:
            self.good_streak += 1
            self.bad_streak = 0
            if self.regime == HealthRegime.NOT_SHAN and self.good_streak >= self.recover_streak:
                substantive = (
                    any(a in (ErrorAttribution.MODEL.value, ErrorAttribution.INPUT.value)
                        for a in self._attributions)
                    or bool(self._wall_hits)
                )
                if substantive and self._calibration_verified:
                    self.witness_cycles += 1
                    self.regime = HealthRegime.SHAN_AGAIN
                    self.prior_steady = HealthRegime.SHAN_AGAIN
                    prev_hash = self.last_receipt.receipt_hash if self.last_receipt else ""
                    receipt = WitnessReceipt(
                        cycle_id=self.witness_cycles,
                        anchor_hash=anchor_hash,
                        wall_hits=list(self._wall_hits),
                        attributions=sorted(set(self._attributions)),
                        calibration_note=self._calibration_note or "bounded_calibration_verified",
                        raw_score=float(raw_score),
                        raw_max=float(raw_max),
                        five_values=normalize_five_values(raw_dims),
                        prev_hash=prev_hash,
                    ).seal()
                    self.last_receipt = receipt
                else:
                    self.regime = self.prior_steady
                self._clear_episode()
            elif self.regime.is_steady:
                self._clear_episode()
        else:
            self.bad_streak += 1
            self.good_streak = 0
            if self.regime.is_steady:
                self.prior_steady = self.regime
            if self.bad_streak >= self.enter_not_shan:
                self.regime = HealthRegime.NOT_SHAN
            self._wall_hits.extend(hits)
            if attribution != ErrorAttribution.NONE:
                self._attributions.append(attribution.value)

        return self.regime, receipt


class WorldWitnessSession:
    """将 WorldState 校验器直接接到 ShanTracker 与哈希链见证账本上。"""

    def __init__(
        self,
        world_state: Any,
        enter_not_shan: int = 2,
        recover_streak: int = 2,
        ledger_path: Optional[Path] = None,
    ) -> None:
        self.world_state = world_state
        self.tracker = ShanTracker(
            enter_not_shan=enter_not_shan,
            recover_streak=recover_streak,
        )
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self.receipts: List[WitnessReceipt] = []

    def check_turn(
        self,
        narrative_text: str,
        raw_score: float = 0.0,
        raw_max: float = 30.0,
        raw_dims: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """校验一轮叙述：不改写输出，将矛盾标记作为山壁喂给三态追踪器。"""
        flags = self.world_state.validate(narrative_text)
        anchor = anchor_hash_from_world(self.world_state)
        attribution = ErrorAttribution.MODEL if flags else ErrorAttribution.NONE
        regime, receipt = self.tracker.observe(
            attribution=attribution,
            anchor_hash=anchor,
            wall_hits=flags,
            raw_score=raw_score,
            raw_max=raw_max,
            raw_dims=raw_dims,
        )
        if receipt is not None:
            self.receipts.append(receipt)
        return {
            "regime": regime.value,
            "is_steady": regime.is_steady,
            "flags": flags,
            "anchor_hash": anchor,
            "witness_cycles": self.tracker.witness_cycles,
            "receipt": receipt,
        }

    def mark_calibrated(self, note: str, verified: bool = True) -> None:
        self.tracker.mark_calibrated(note=note, verified=verified)

    def inscribe(self, text: str) -> WitnessReceipt:
        """在最近一张见证凭证的 5% 空白经页落款、重新封印，并可选追加至账本。"""
        if not self.receipts:
            raise ValueError("尚无已签发的 WitnessReceipt，需先完成一次过山闭环。")
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("经页落款不能为空。")
        receipt = self.receipts[-1]
        receipt.inscription = cleaned
        receipt.seal()
        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                f.write(canonical(receipt.to_dict()) + "\n")
        return receipt

    @staticmethod
    def verify_ledger(ledger_path: Path) -> bool:
        """校验 JSONL 见证账本中每条凭证的自哈希与链式 prev_hash。"""
        prev = ""
        with open(ledger_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = WitnessReceipt.from_dict(json.loads(line))
                if not rec.verify() or rec.prev_hash != prev:
                    return False
                prev = rec.receipt_hash
        return True

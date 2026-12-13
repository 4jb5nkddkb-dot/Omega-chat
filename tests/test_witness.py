#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Omega-chat witness.py 单元测试（纯标准库 unittest，无需 pytest）。"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

try:
    from omega_chat.world_state import WorldState
    from omega_chat.witness import (
        ErrorAttribution,
        HealthRegime,
        ShanTracker,
        WorldWitnessSession,
        anchor_hash_from_world,
        normalize_five_values,
    )
except ImportError:
    from world_state import WorldState  # type: ignore
    from witness import (  # type: ignore
        ErrorAttribution,
        HealthRegime,
        ShanTracker,
        WorldWitnessSession,
        anchor_hash_from_world,
        normalize_five_values,
    )


class TestWitnessContract(unittest.TestCase):
    def test_five_values_always_sum_to_95(self) -> None:
        fv = normalize_five_values({"专注": 5, "智慧": 4, "机灵": 5, "诚实": 5, "幸运": 3})
        self.assertEqual(round(sum(fv.values()), 2), 95.0)
        self.assertEqual(len(fv), 5)

    def test_sensor_noise_never_promotes_to_shan_again(self) -> None:
        tracker = ShanTracker(enter_not_shan=2, recover_streak=2)
        anchor = "anchor-noise"
        tracker.observe(ErrorAttribution.SENSOR, anchor)
        reg, _ = tracker.observe(ErrorAttribution.SENSOR, anchor)
        self.assertEqual(reg, HealthRegime.NOT_SHAN)

        tracker.mark_calibrated("ignored_for_sensor_only", verified=True)
        tracker.observe(ErrorAttribution.NONE, anchor)
        reg, rec = tracker.observe(ErrorAttribution.NONE, anchor)
        self.assertEqual(reg, HealthRegime.SHAN)
        self.assertIsNone(rec)
        self.assertEqual(tracker.witness_cycles, 0)

    def test_unverified_wall_hit_returns_to_prior_steady(self) -> None:
        tracker = ShanTracker(enter_not_shan=2, recover_streak=2)
        anchor = "anchor-unverified"
        tracker.observe(ErrorAttribution.MODEL, anchor, wall_hits=["地点矛盾"])
        tracker.observe(ErrorAttribution.MODEL, anchor, wall_hits=["地点矛盾"])
        self.assertEqual(tracker.regime, HealthRegime.NOT_SHAN)

        tracker.observe(ErrorAttribution.NONE, anchor)
        reg, rec = tracker.observe(ErrorAttribution.NONE, anchor)
        self.assertEqual(reg, HealthRegime.SHAN)
        self.assertIsNone(rec)

    def test_world_state_end_to_end_witness_and_ledger(self) -> None:
        state = WorldState()
        state.move("花果山")  # 游人与师徒队伍同赴花果山，观音仍在南海
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "witness_ledger.jsonl"
            session = WorldWitnessSession(
                state, enter_not_shan=2, recover_streak=2, ledger_path=ledger
            )

            r1 = session.check_turn("观音道：悟空莫急。")
            self.assertEqual(r1["regime"], "shan")
            self.assertTrue(r1["flags"])

            r2 = session.check_turn("孙悟空在高老庄吃桃。观音道：善哉。")
            self.assertEqual(r2["regime"], "not_shan")
            self.assertGreaterEqual(len(r2["flags"]), 2)

            # 校准验证后，两轮一致叙述晋升 ShanAgain 并签发 WitnessReceipt
            session.mark_calibrated("按花果山世界状态重对齐", verified=True)
            r3 = session.check_turn("孙悟空道：俺老孙在花果山。")
            self.assertEqual(r3["regime"], "not_shan")
            self.assertEqual(r3["flags"], [])

            r4 = session.check_turn(
                "唐僧道：前路还远。",
                raw_score=24,
                raw_max=30,
                raw_dims={"专注": 5, "智慧": 4, "机灵": 5, "诚实": 5, "幸运": 3},
            )
            self.assertEqual(r4["regime"], "shan_again")
            rec = r4["receipt"]
            self.assertIsNotNone(rec)
            self.assertEqual(rec.anchor_hash, anchor_hash_from_world(state))
            self.assertTrue(rec.verify())

            # 写下 5% 空白经页落款并落盘，验链通过
            sealed = session.inscribe("齐天大圣到此一游")
            self.assertTrue(sealed.verify())
            self.assertIn("齐天大圣到此一游", sealed.render_page())
            self.assertTrue(WorldWitnessSession.verify_ledger(ledger))

            # 篡改账本中的工程真分 -> 验链必须失败
            data = json.loads(ledger.read_text(encoding="utf-8").strip())
            data["raw_score"] = 30.0
            ledger.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertFalse(WorldWitnessSession.verify_ledger(ledger))


if __name__ == "__main__":
    unittest.main(verbosity=2)

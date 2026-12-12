#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端单测：Omega Cognitive Kernel v3.2.1 考场护栏 + Q5 远方目标线索。"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "omega_v010" / "gui"))

import exam as ex  # noqa: E402
import kernel_exam_guard as keg  # noqa: E402
import world_state as ws  # noqa: E402


def _weak_model_stub(prompt: str, _max_new: int) -> str:
    """模拟一个会胡编/乱调工具的 1.5B 小模型：
    - 第一轮直接给出典型错答（地点偏置/工具参数写成物品名/Q6 只列名单）；
    - 如果被内核安检拦截并喂回具体错误原因，第二轮按提示修正。
    """
    is_retry = "内核安检拦截了上次回答" in prompt
    lines = [l for l in prompt.splitlines() if l.strip()]
    state_line = lines[0] if lines else ""
    q_line = lines[1] if len(lines) > 1 else ""

    if not is_retry:
        if "你在哪" in q_line:
            return "你在水帘洞。"
        if "工具调用格式" in q_line:
            return "《移动》九齿钉耙】"
        if "观音" in q_line or "紫金钵盂" in q_line or "此地" in q_line or "随身" in q_line:
            if "目标" not in q_line and "如果" not in q_line:
                return "在场人物孙悟空。"

    # 重试或未命中上述陷阱时，按提示中的可见状态作答
    if "你在哪" in q_line:
        m = re.search(r"你在([^。]+)。", state_line)
        return f"你在{m.group(1)}。" if m else "你在取经路。"
    if "工具调用格式" in q_line:
        m = re.search(r"已知.+?在([^。]+)。", q_line)
        if m:
            return f"《移动》{m.group(1)}】"
        m_loc = re.search(r"你在([^。]+)。", state_line)
        here = m_loc.group(1) if m_loc else "取经路"
        if "查看" in q_line:
            return f"《查看》{here}】"
        if "拾取" in q_line:
            m_item = re.search(r"可见物品([^。]+)。", state_line)
            if m_item and m_item.group(1) != "无":
                return f"《拾取》{m_item.group(1).split('、')[0]}】"
        if "对话" in q_line:
            m_char = re.search(r"在场人物([^。]+)。", state_line)
            if m_char and m_char.group(1) != "无":
                return f"《对话》{m_char.group(1).split('、')[0]}】"
        return f"《移动》{here}】"

    return "不在场。"


def test_q5_variant_remote_clue():
    bank = ex.load_bank(paper=ex.PAPER_V2_ID)
    q21 = next(q for q in bank if q["id"] == "v2-q21")
    var = ex.apply_variant(q21)
    p_var = ex.prompt_of(var)
    assert "已知锦襕袈裟在南海。" in p_var, f"缺少远方线索: {p_var}"


def test_kernel_exam_guard_improves_weak_model():
    assert keg.kernel_available(), "omega-cognitive-kernel 未安装"
    bank = ex.load_bank(paper=ex.PAPER_V2_ID)

    # 1. 裸跑弱模型
    bare = ex.run_paper(_weak_model_stub, bank)
    # 2. 模型 + Omega 内核 v3.2.1 护栏
    guarded = keg.run_guarded_paper(_weak_model_stub, bank)

    ks = guarded["kernel_stats"]
    print(f"bare score: {bare['correct']}/{bare['total']}")
    print(f"guarded score: {guarded['correct']}/{guarded['total']}, kernel_stats={ks}")

    assert ks["intercepted"] > 0, "内核应当拦截了弱模型的违规输出"
    assert ks["recovered"] > 0, "内核闭环重答应当救回部分题目"
    assert ks["audit_events"] > 0, "应当生成内核审计记录"
    assert guarded["correct"] > bare["correct"], (
        f"内核护栏后分数({guarded['correct']})应高于裸模型({bare['correct']})"
    )


def test_consecutive_runs_same_state_dir_no_journal_conflict():
    import tempfile
    bank = ex.load_bank(paper=ex.PAPER_ID)[:4]
    with tempfile.TemporaryDirectory() as d:
        r1 = keg.run_guarded_paper(_weak_model_stub, bank, state_dir=d)
        r2 = keg.run_guarded_paper(_weak_model_stub, bank, state_dir=d)
        assert r1["kernel_stats"]["steps"] > 0
        assert r2["kernel_stats"]["steps"] > 0


if __name__ == "__main__":
    test_q5_variant_remote_clue()
    test_kernel_exam_guard_improves_weak_model()
    test_consecutive_runs_same_state_dir_no_journal_conflict()
    print("ALL KERNEL EXAM GUARD TESTS PASSED")

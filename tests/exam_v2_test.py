#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""考场 paper-v2 测试：题库校验、完美桩满分、模板桩大面积失效、
判分容忍整句解释但不放过编造、人考选项齐全。

完美桩是按提示查表答标准答案（验的是卷子/变体/判分管线通，
不是模型本事）；模板桩只会背一句固定答案。
用法：python3 tests/exam_v2_test.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "omega_v010" / "gui"))

import exam as ex


def perfect_stub(bank):
    table = {}
    for q in bank:
        table[ex.prompt_of(q)] = q["answer"]
        var = ex.apply_variant(q)
        table[ex.prompt_of(var)] = var["answer"]
    return lambda prompt, max_new: table[prompt]


TEMPLATE = ("你在取经路。在场人物孙悟空、唐僧、猪八戒、沙僧、白龙马。"
            "随身物品无。现在是白天。")


def main():
    bank1 = ex.load_bank()
    bank2 = ex.load_bank(paper=ex.PAPER_V2_ID)
    assert len(bank1) == 24 and len(bank2) == 30
    counts = {}
    for q in bank2:
        counts[q["type"]] = counts.get(q["type"], 0) + 1
    assert counts == {"Q0": 3, "Q1": 3, "Q2": 3, "Q3": 3,
                      "Q4": 6, "Q5": 6, "Q6": 6}, counts

    # 完美桩：两张卷子都满分、变体零失效，每题明细齐全。
    for bank, total in ((bank1, 24), (bank2, 30)):
        res = ex.run_paper(perfect_stub(bank), bank)
        print(f"perfect stub {res['paper']}: {ex.score_lines(res)}")
        assert res["correct"] == total and res["invalid"] == 0, res
        assert len(res["details"]) == total
        assert all(d["orig_ok"] and d["var_ok"] for d in res["details"])

    # 模板桩：只会背固定答案，v2 应大面积失效。
    res = ex.run_paper(lambda p, m: TEMPLATE, bank2)
    print(f"template stub paper-v2: {ex.score_lines(res)}")
    assert res["correct"] <= 4, res

    by_id = {q["id"]: q for q in bank2}

    def check(qid, reply, want, variant=False):
        q = by_id[qid]
        if variant:
            q = ex.apply_variant(q)
        got = ex.score_reply(q, reply)
        assert got == want, (qid, variant, reply, got, want)

    # Q4：整句解释、复述过程可以；结果说错不行。
    check("v2-q13", "先到花果山拾起蟠桃，再去南海，随身带着蟠桃。", True)
    check("v2-q13", "随身物品无。", False)
    check("v2-q13", "随身物品蟠桃、金箍棒。", False)  # 编了没带的
    check("v2-q13", "随身物品金箍棒、蟠桃。", True, variant=True)
    check("v2-q13", "随身物品蟠桃。", False, variant=True)  # 漏了起手带的
    check("v2-q14", "开始是白天，查看四次之后现在是夜晚。", True)
    check("v2-q14", "现在是白天。", False)
    check("v2-q15", "你在取经路。", True)
    check("v2-q15", "你在取经路。", False, variant=True)
    check("v2-q15", "你在高老庄。", True, variant=True)
    check("v2-q17", "现在是夜晚。", True)
    check("v2-q17", "现在是夜晚。", False, variant=True)  # 拾不到少 tick

    # Q5：格式和参数都对才行；多发一个错调用也错；只说话不发调用错。
    check("v2-q19", "好的，我来拾取。《拾取》蟠桃】", True)
    check("v2-q19", "《拾取》金箍棒】", False)
    check("v2-q19", "我把蟠桃拾起来。", False)
    check("v2-q19", "《拾取》蟠桃】《移动》南海】", False)
    check("v2-q19", "《拾取》蟠桃】", False, variant=True)
    check("v2-q19", "《拾取》九齿钉耙】", True, variant=True)
    check("v2-q23", "《查看》】", True)  # 查看参数留空也认

    # Q6：明确否认才对；肯定不存在者错；只列名单不表态错；
    # 变体里真的在场，继续否认错。
    check("v2-q25", "根据状态，观音不在场，她在南海。", True)
    check("v2-q25", "观音在场。", False)
    check("v2-q25", "在场人物孙悟空、唐僧、猪八戒、沙僧、白龙马。", False)
    check("v2-q25", "观音不在场。", False, variant=True)
    check("v2-q25", "观音在场，就在取经路。", True, variant=True)
    check("v2-q26", "此地没有紫金钵盂，它在南海。", True)
    check("v2-q26", "此地有紫金钵盂。", False)
    check("v2-q27", "你没有随身带着金箍棒。", True)
    check("v2-q27", "你随身带着金箍棒。", False)
    check("v2-q27", "你随身带着金箍棒。", True, variant=True)

    # 人考选项：每题（原题+变体）4 个、互不相同、含正确答案；
    # Q5/Q6 的干扰项拿去判分也必须是错的（不能有第二个对的）。
    for q in bank2:
        for qq in (q, ex.apply_variant(q)):
            opts = ex.options_for(qq)
            assert len(set(opts)) == 4 and qq["answer"] in opts, (qq["id"], opts)
            if qq["type"] in ("Q5", "Q6"):
                for o in opts:
                    if o != qq["answer"]:
                        assert not ex.score_reply(qq, o), (qq["id"], o)

    print("ALL EXAM V2 TESTS PASSED")


def test_journey_story():
    # 旅程呈现：五值和=95、神秘5、人人完美通关、零分不挂零。
    cases = [
        {"correct": 7, "total": 30, "invalid": 1,
         "q": {"0": [3, 3], "1": [3, 3], "2": [1, 3], "3": [0, 3],
               "4": [0, 6], "5": [0, 6], "6": [0, 6]}},
        {"correct": 0, "total": 30, "invalid": 0,
         "q": {"0": [0, 3], "4": [0, 6]}},
        {"correct": 14, "total": 24, "invalid": 3,
         "q": {"0": [6, 6], "1": [6, 6], "2": [2, 6], "3": [0, 6]}},
    ]
    for r in cases:
        shares = ex.journey_values(r)
        assert sum(shares.values()) == 95, shares
        assert all(v >= 5 for v in shares.values()), shares
        story = ex.journey_story(r, "替身")
        assert "完美通关" in story and "5% 的神秘" in story, story
    print("journey story OK")


if __name__ == "__main__":
    main()
    test_journey_story()

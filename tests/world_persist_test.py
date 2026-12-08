#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""“世界记得你”切片测试：事件记忆、存档往返、因果、提示含记忆、重启模拟。

运行：python3 tests/world_persist_test.py
全部断言通过则打印 ALL WORLD PERSIST TESTS PASSED。
不加载模型权重：Game 用 agent_runtime.ScriptedLM 替身；
词表用游戏当前产品 s5100 的 meta（只读 meta，不建模型）。
Game 一律传临时 data_dir，不碰真存档。
"""
import json
import os
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name in ("tests", "tools", "legacy") else _HERE
GUI = ROOT / "omega_v010" / "gui"
sys.path.insert(0, str(GUI))

import numpy as np

import agent_runtime as ar
import dual_transformer_numpy as dtn
import omega_world_gui as gui
import world_anchor as wa
import world_loop as wl
import world_persist as wp
import world_state as ws

PRODUCT = Path(os.path.expanduser(
    "~/workspace/dual_sft/out/generalist2_s5100.npz"))


def _tok():
    z = np.load(PRODUCT, allow_pickle=False)
    meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
    return dtn.tokenizer_from_meta(meta)


TOK = _tok()
FAKE = {"scripts": []}


def _fake_load_world_model(ckpt):
    # 每次调用新建一个 ScriptedLM（脚本按调用顺序弹出）。
    return ar.ScriptedLM(TOK, list(FAKE["scripts"])), TOK, 5100, "dual"


wl.load_world_model = _fake_load_world_model


def _game(tmpdir, scripts=()):
    FAKE["scripts"] = list(scripts)
    return gui.Game("fake.npz", data_dir=tmpdir)


def test_events_and_clock():
    st = ws.WorldState()
    assert st.events == [] and st.events_text() == ""
    st.move("花果山")
    st.take("蟠桃")
    st.talk("孙悟空")
    assert len(st.events) == 3, st.events
    assert all(e["kind"] == "tool" for e in st.events)
    assert "第一步你来到花果山" in st.events_text()
    assert "第二步你拾起了蟠桃" in st.events_text()
    assert "第三步孙悟空道" in st.events_text()
    # 没效果的调用不记事件、不 tick。
    t = st.time_step
    assert "此地没有" in st.take("九齿钉耙")
    assert st.time_step == t and len(st.events) == 3
    # 昼夜翻转记成时钟事件：第 4 步入夜，第 8 步天亮。
    st = ws.WorldState()
    for _ in range(8):
        st.look("")
    assert st.time_step == 8
    clocks = [e for e in st.events if e["kind"] == "clock"]
    assert [(e["step"], e["text"]) for e in clocks] == [
        (4, "夜幕降临。"), (8, "天亮了。")], clocks
    assert "第四步夜幕降临。" in st.events_text(99)
    # 事件只留最近 12 条（15 次查看 = 15 工具 + 3 时钟 = 18 条，
    # 最早的第 4 步时钟事件被顶掉，留下的从第 6 步开始）。
    st = ws.WorldState()
    for _ in range(15):
        st.look("")
    assert st.time_step == 15
    assert len(st.events) == 12
    assert st.events[0]["step"] == 6, st.events[0]
    assert [(e["step"], e["text"]) for e in st.events
            if e["kind"] == "clock"] == [(8, "天亮了。"), (12, "夜幕降临。")]
    print("events and clock: PASS")


def test_persist_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        st = ws.WorldState()
        st.move("花果山")
        st.take("蟠桃")
        st.talk("孙悟空")
        me = wa.SelfState(persona="悟空", intent="找金箍棒")
        wp.save_game(d, st, me)
        save = json.loads((Path(d) / "world_save.json").read_text(
            encoding="utf-8"))
        assert save["version"] == 1 and set(save) == {"version", "world", "self"}
        st2, me2 = wp.load_game(d)
        assert st2.visitor_location == "花果山"
        assert st2.time_step == 3 and st2.day_night() == "白天"
        assert st2.item_loc["蟠桃"] == "随身"
        assert st2.carried_items() == ["蟠桃"]
        assert len(st2.events) == 3
        assert st2.to_dict() == st.to_dict()
        assert me2.persona == "悟空" and me2.intent == "找金箍棒"
        # 坏文件 / 没文件都当新局，不抛错。
        (Path(d) / "world_save.json").write_text("{坏了", encoding="utf-8")
        assert wp.load_game(d) == (None, None)
        (Path(d) / "world_save.json").unlink()
        assert wp.load_game(d) == (None, None)
    # from_dict 容错：未知地点/人物/物品忽略，负步数归零。
    st3 = ws.WorldState.from_dict({
        "visitor_location": "月宫",
        "char_loc": {"孙悟空": "月宫", "唐僧": "花果山"},
        "item_loc": {"蟠桃": "月宫", "金箍棒": "随身"},
        "time_step": -5,
        "events": [{"step": 1, "kind": "tool", "text": "x"},
                   {"step": "bad"}, "junk"]})
    assert st3.visitor_location == "取经路"
    assert st3.char_loc["唐僧"] == "花果山"
    assert st3.char_loc["孙悟空"] == "取经路"
    assert st3.item_loc["金箍棒"] == "随身"
    assert st3.item_loc["蟠桃"] == "花果山"
    assert st3.time_step == 0 and len(st3.events) == 1
    print("persist roundtrip + corrupt/missing/junk: PASS")


def test_same_reply_different_state():
    """因果：同一回答，在不同世界状态下走向不同。"""
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        a = _game(d1)  # 取经路，第 0 步
        b = _game(d2)
        b.apply_reply_tools("《移动》花果山】")  # 先走到花果山，第 1 步
        assert b.state.visitor_location == "花果山"
        # 同一句《拾取》蟠桃】：A 在取经路捡不到，B 在花果山捡到了。
        note_a2 = a.apply_reply_tools("《拾取》蟠桃】")
        note_b2 = b.apply_reply_tools("《拾取》蟠桃】")
        assert "此地没有蟠桃" in note_a2 and "蟠桃" not in a.state.carried_items()
        assert "你拾起了蟠桃" in note_b2 and "蟠桃" in b.state.carried_items()
        assert a.state.time_step == 0 and b.state.time_step == 2
        # 同一句《移动》花果山】：A 真走了，B 原地不动。
        note_a = a.apply_reply_tools("《移动》花果山】")
        note_b = b.apply_reply_tools("《移动》花果山】")
        assert "世界动了" in note_a and a.state.visitor_location == "花果山"
        assert a.state.time_step == 1
        assert "你已经在花果山了" in note_b and b.state.time_step == 2
        # 不在世界工具里的调用不执行、只记一笔，状态不动。
        note_c = a.apply_reply_tools("《飞行》天宫】")
        assert "没接的动作" in note_c and "飞行" in note_c
        assert a.state.visitor_location == "花果山" and a.state.time_step == 1
        # 没有工具调用的回话什么都不做。
        assert a.apply_reply_tools("今天天气真好。") == ""
        # 转移后立刻落盘：读存档就是新状态。
        st2, _ = wp.load_game(d1)
        assert st2.visitor_location == "花果山" and st2.time_step == 1
    print("same reply, different state (causality): PASS")


def test_prompt_carries_events():
    with tempfile.TemporaryDirectory() as d:
        g = _game(d, scripts=["你在花果山。"])
        g.apply_reply_tools("《移动》花果山】")
        g.apply_reply_tools("《拾取》蟠桃】")
        assert g.state.time_step == 2
        g.ask(0)  # 生成一次，提示进 ScriptedLM.calls[0]
        prompt = TOK.decode(g.model.calls[0])
        # 下一步提示拿到更新后的只读寄存器 + 最近事件。
        assert "你在花果山" in prompt, prompt
        assert "随身物品蟠桃" in prompt, prompt
        assert "第一步你来到花果山" in prompt, prompt
        assert "第二步你拾起了蟠桃" in prompt, prompt
        assert "你在取经路" not in prompt, prompt
    print("prompt carries updated register + recent events: PASS")


def test_restart_keeps_world():
    """无界面模拟跑：跨步改变状态，关了再开还在。"""
    with tempfile.TemporaryDirectory() as d:
        g1 = _game(d, scripts=["你在花果山。", "俺老孙在此。"])
        g1.apply_reply_tools("《移动》花果山】")   # 第 1 步
        g1.ask(0)                                  # 问一句，不动世界
        g1.apply_reply_tools("《拾取》蟠桃】")   # 第 2 步
        g1.talk("孙悟空")                         # 第 3 步（人物开口 + 模型续聊）
        assert g1.state.visitor_location == "花果山"
        assert g1.state.time_step == 3
        assert g1.state.carried_items() == ["蟠桃"]
        assert len(g1.state.events) == 3
        assert (Path(d) / "world_save.json").exists()
        # 关了再开：同一目录的新 Game 恢复上次的世界。
        g2 = _game(d, scripts=["还在花果山。"])
        assert g2.restored is True
        assert g2.state.visitor_location == "花果山"
        assert g2.state.time_step == 3
        assert g2.state.carried_items() == ["蟠桃"]
        assert len(g2.state.events) == 3
        # 恢复后的下一步提示仍带着记忆。
        g2.ask(0)
        prompt = TOK.decode(g2.model.calls[0])
        assert "你在花果山" in prompt and "随身物品蟠桃" in prompt
        assert "第一步你来到花果山" in prompt
        assert "第三步孙悟空道" in prompt
        print(f"restart sim: 花果山/第3步/随身蟠桃/事件3条，"
              f"重启后恢复，提示含记忆 — PASS")


def main():
    test_events_and_clock()
    test_persist_roundtrip()
    test_same_reply_different_state()
    test_prompt_carries_events()
    test_restart_keeps_world()
    print("ALL WORLD PERSIST TESTS PASSED")


if __name__ == "__main__":
    main()

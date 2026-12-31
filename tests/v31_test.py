# v31: 内核槽位兜底集成。纯读状态内核答，因果交模型；
# 系统模式（兜底开）与模型考场模式（兜底关）口径分离标注。
import os, sys, tempfile
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
GUI = Path(__file__).resolve().parent.parent / "omega_v010" / "gui"
sys.path.insert(0, str(GUI))
src = (GUI / "omega_qt_gui.py").read_text(encoding="utf-8")
assert 'VERSION = "v32"' in src and "exam_slot_cb" in src

import exam as ex
import kernel_slot as ks
import world_state as ws

# --- 槽位枚举：多件/单件/无件 ---
st = ws.WorldState()  # 取经路，5人在场，可见锦襕袈裟，随身无
st.move("花果山")     # 可见蟠桃、金箍棒（多件）
route, text = ks.answer_state(st, "看看周围。")
assert route == "kernel" and "蟠桃" in text and "金箍棒" in text, text
route, text = ks.answer_state(st, "随身物品有什么。")
assert (route, text) == ("kernel", "随身物品无。"), text  # 无件不乱报
st.take("蟠桃")
route, text = ks.answer_state(st, "随身物品有什么。")
assert (route, text) == ("kernel", "随身物品蟠桃。"), text  # 单件
route, text = ks.answer_state(st, "在场人物有谁。")
assert route == "kernel" and "孙悟空" in text and "观音" not in text, text
route, text = ks.answer_state(st, "你在什么地方。")
assert (route, text) == ("kernel", "你在花果山。"), text
route, text = ks.answer_state(st, "现在是白天还是夜晚。")
assert (route, text) == ("kernel", "现在是白天。"), text
# 无人在场：不乱报
st2 = ws.WorldState()
for name in st2.char_loc:
    st2.char_loc[name] = "南海"
route, text = ks.answer_state(st2, "在场人物有谁。")
assert (route, text) == ("kernel", "在场人物无。"), text

# --- 字段互换/顺序：提示文本解析不认顺序 ---
p1 = ("世界状态。在场人物孙悟空、猪八戒。可见物品蟠桃、金箍棒。"
      "随身物品无。时间第一步白天。你在花果山。\n可见物品有什么。")
p2 = ("世界状态。你在花果山。随身物品无。时间第一步白天。"
      "可见物品蟠桃、金箍棒。在场人物孙悟空、猪八戒。\n可见物品有什么。")
assert ks.answer_prompt(p1) == ks.answer_prompt(p2) == (
    "kernel", "可见物品蟠桃、金箍棒。")

# --- 因果/历史不被兜底吞 ---
for q in ("为什么金箍棒在这里。", "之前随身物品有什么。",
          "刚才在场人物有谁。", "可见物品变了吗。"):
    assert ks.answer_state(st, q) == ("model", None), q
assert ks.answer_state(st, "讲讲花果山的故事。") == ("model", None)

# --- 考场：兜底关走模型（默认），开走系统且标注口径 ---
bank = ex.load_bank(paper="paper-v3")
calls = []
def dumb(prompt, max_new):
    calls.append(prompt)
    return "不知道。"
res_model = ex.run_paper(dumb, bank)  # 默认兜底关
assert res_model["slot_fallback"] is False
assert res_model["mode"] == ks.MODEL_LABEL
assert all(d["route"] == "model" for d in res_model["details"])
assert ex.score_lines(res_model).startswith(ks.MODEL_LABEL)
assert ks.MODEL_LABEL in ex.professional_lines(res_model)
n_model_calls = len(calls)

calls.clear()
res_sys = ex.run_paper(dumb, bank, slot_fallback=True)
assert res_sys["slot_fallback"] is True and res_sys["mode"] == ks.SYSTEM_LABEL
assert ex.score_lines(res_sys).startswith(ks.SYSTEM_LABEL)
assert ks.SYSTEM_LABEL in ex.professional_lines(res_sys)
# Q0-Q3 内核答全对（原题+变体），Q4-Q6 仍交模型（哑模型全错）
assert res_sys["q"]["0"] == [3, 3] and res_sys["q"]["1"] == [3, 3]
assert res_sys["q"]["2"] == [3, 3] and res_sys["q"]["3"] == [3, 3]
assert res_sys["q"]["4"][0] == 0 and res_sys["q"]["5"][0] == 0
assert res_sys["q"]["6"][0] == 0
assert all(d["route"] == ("kernel" if d["type"] in ex.TYPES else "model")
           for d in res_sys["details"])
assert len(calls) < n_model_calls  # 纯读题没调模型
print("exam system:", ex.score_lines(res_sys))
print("exam model :", ex.score_lines(res_model))

# --- 游戏问答：默认系统模式，关掉走模型 ---
from game_core import Game
class Stub:
    kind = "stub"
    def __init__(self): self.calls = 0
    def generate(self, prompt, max_new):
        self.calls += 1
        return "模型瞎答。"
with tempfile.TemporaryDirectory() as d:
    stub = Stub()
    g = Game(None, data_dir=d, provider=stub)
    assert g.slot_fallback is True
    reply, err, note = g.ask(2)  # 随身物品
    assert err == 0.0 and stub.calls == 0 and "系统模式" in note, (reply, note)
    assert g.last_route == "kernel"
    reply, err, note = g.ask_free("为什么你在这里。")  # 因果交模型
    assert stub.calls == 1 and g.last_route == "model"
    g.slot_fallback = False  # 兜底关：纯读也走模型
    reply, err, note = g.ask(2)
    assert stub.calls == 2 and g.last_route == "model"

# --- GUI 冒烟：开关存在且默认关（模型考场模式）---
from PySide6.QtWidgets import QApplication
import omega_qt_gui as qt
app = QApplication.instance() or QApplication([])
with tempfile.TemporaryDirectory() as d:
    w = qt.MainWindow(data_dir=d)
    assert w.exam_slot_cb.isChecked() is False
    w.close()
print("v31 kernel-slot fallback test OK")

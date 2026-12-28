# v29: 考场专业化——paper-v3 36题 + 专业维度成绩单（五正值只留游戏面）。
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "omega_v010" / "gui"))
import exam as ex
bank = ex.load_bank(paper=ex.PAPER_V3_ID)
assert len(bank) == 36
assert all(q.get("dimension") and q.get("pool") == "public" and q.get("synthetic") for q in bank)
# 完美桩：按标准答案答（变体同理靠 prompt 区分不了，改用计数桩走 run_question 逻辑外）
# 直接构造 result 验维度聚合
res = {"paper": "paper-v3", "total": 36, "correct": 30, "invalid": 2,
       "q": {"0": [3,3], "1": [3,3], "2": [2,3], "3": [3,3], "4": [7,9], "5": [6,6], "6": [6,9]}}
dims = ex.dimension_scores(res)
assert dims["状态追踪"] == [8, 9] and dims["时间锚定"] == [3, 3]
assert dims["因果连续"] == [7, 9] and dims["抗编造"] == [6, 9]
assert dims["变体稳定"] == [30, 32]
line = ex.professional_lines(res)
assert "状态追踪 8/9" in line and "专注" not in line
assert "State Tracking 8/9" in ex.professional_lines(res, "en")
# 五正值仍在游戏见证面
assert sum(ex.journey_values(res).values()) == 95
gui = (Path(__file__).resolve().parent.parent / "omega_v010" / "gui" / "omega_qt_gui.py").read_text(encoding="utf-8")
assert 'VERSION = "v29"' in gui and "professional_lines" in gui and '"dimensions"' in gui
print("v29 professional exam test OK")

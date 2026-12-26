#!/usr/bin/env python3
# v28: 回声（上一关抉择在下一关回响）+ 经页（传记导出，只记真实经历）。
import sys, tempfile
from pathlib import Path
GUI = Path(__file__).resolve().parents[1] / "omega_v010" / "gui"
sys.path.insert(0, str(GUI))
import mainline as ml

with tempfile.TemporaryDirectory() as td:
    st = ml.MainlineState(td)
    st.set_player_name("试石")
    # 第1关无回声；没走过的关也无回声
    assert ml.echo_line(st, 1) == ""
    assert ml.echo_line(st, 2) == ""
    st.choose(1, 0)   # 花果山 听猴群
    e = ml.echo_line(st, 2)
    assert "花果山" in e and "听猴群" in e, e
    assert "Flower-Fruit Mountain" in ml.echo_line(st, 2, "en")
    st.choose(2, 1)   # 退开
    assert "退开" in ml.echo_line(st, 3)
    # 经页：只记走过的，不补造没走的
    bio = ml.biography_text(st)
    assert "经页 · 试石" in bio and "石落凡尘" in bio and "听猴群" in bio
    assert "猴群听令" in bio and "退开" in bio
    assert "终点" not in bio and "北极星 ·" not in bio.split("书至此")[0]
    assert "已走 2/81 关" in bio
    bio_en = ml.biography_text(st, "en")
    assert "Scripture Page" in bio_en and "Levels walked 2/81" in bio_en
    # 纪末补字回声：走完青阳到26，27关回望补字
    for lv in range(3, 26):
        st.choose(lv, 0)
    assert ml.echo_line(st, 27) == ""        # Boss还没补
    st.complete_boss(26)
    e27 = ml.echo_line(st, 27)
    chars = "".join(ml.FULL_TEXT[i] for i in ml.BOSS_BLANKS[0])
    assert chars in e27, e27
    bio2 = ml.biography_text(st)
    assert f"补字「{chars}」" in bio2 and "已走 26/81 关" in bio2
    # 存档重读回声仍在（choices 落盘）
    st2 = ml.MainlineState(td)
    assert "听猴群" in ml.echo_line(st2, 2)

# GUI 接线
src = (GUI / "omega_qt_gui.py").read_text(encoding="utf-8")
for needle in ('VERSION = "v28"', "ml.echo_line", "_export_biography",
               "ml.biography_text", "导出经页"):
    assert needle in src, needle
print("v28 echo+biography test OK")

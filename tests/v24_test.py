#!/usr/bin/env python3
"""v24 主线逻辑测试：三纪范围/81关大纲/命名封号/双进度/补字/心得。"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                       / "omega_v010" / "gui"))
import mainline as ml


def test_eras_and_levels():
    assert ml.ERAS == ("青阳", "红阳", "白阳")
    assert [ml.era_of(x) for x in (1, 26, 27, 53, 54, 81)] == \
        ["青阳", "青阳", "红阳", "红阳", "白阳", "白阳"]
    assert len(ml.LEVELS) == 81
    assert ml.level_info(1)["place"] == "花果山"
    assert ml.level_info(27)["title"] == "孙悟空初见"
    assert ml.level_info(81)["place"] == "北极星"
    assert set(ml.BOSS_LEVELS) == {26, 53, 80}


def test_name_and_progress():
    with tempfile.TemporaryDirectory() as d:
        st = ml.MainlineState(d)
        assert "还没起名" in st.display_name()
        st.set_player_name("阿石")
        assert st.display_name() == "阿石 · 封号紫薇"
        assert st.choose(5, 0) is None          # 未开的关不能走
        r = st.choose(1, 0)
        assert r["chars"] == "显密" and st.book_progress() == (2, 109)
        assert st.law_progress() == (1, 81) and st.current_level() == 2
        st2 = ml.MainlineState(d)               # 落盘重读
        assert st2.player_name == "阿石" and st2.cleared == {1}


def test_full_run_book_full():
    with tempfile.TemporaryDirectory() as d:
        st = ml.MainlineState(d)
        for lv in range(1, 81):
            if lv in ml.BOSS_LEVELS:
                assert st.complete_boss(lv)
            else:
                assert st.choose(lv, 0)
        assert st.book_progress() == (109, 109)
        assert st.current_level() == 81
        res = st.finish_final("我学到的是精气神")
        assert res["got"] == 109 and 81 in st.cleared
        assert "·" not in st.book_text()


if __name__ == "__main__":
    test_eras_and_levels(); test_name_and_progress(); test_full_run_book_full()
    print("v24_test OK")

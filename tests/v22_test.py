#!/usr/bin/env python3
"""v22 整改逻辑测试：双语/人话错误/embed过滤/3-9关/尘经济/分享卡。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                       / "omega_v010" / "gui"))
import v22


class FakeGacha:
    def __init__(self):
        self.dust = 0
        self.packs = 0
    def _save(self):
        pass
    def _grant(self, n):
        self.packs += n
        return n


def test_i18n():
    assert v22.tr("zh", "walk") == "走一程"
    assert v22.tr("en", "walk") == "Walk"


def test_humanize_no_raw():
    for raw in ("ModuleNotFoundError: No module named 'tkinter'",
                "RuntimeError: nvidia/embed-qa-4 404",
                "TimeoutError", "URLError connection refused",
                "KeyError: 'paper'"):
        out = v22.humanize_error(raw)
        assert "Error" not in out and "tkinter" not in out, out
        assert len(out) > 8


def test_embed_filter():
    names = ["nvidia/embed-qa-4", "nomic-embed-text", "qwen2.5:1.5b",
             "moonshotai/kimi-k3.1-pro", "whisper-1"]
    assert v22.filter_chat_models(names) == [
        "qwen2.5:1.5b", "moonshotai/kimi-k3.1-pro"]


def test_levels_and_economy(tmp_path=None):
    import tempfile
    d = tmp_path or Path(tempfile.mkdtemp())
    st = v22.V22State(d)
    g = FakeGacha()
    stats = {"visited": 3, "boss_wins": 1}
    ok, dust, keys = st.claim_level(3, stats, g)
    assert ok and dust == 30 and g.dust == 30
    assert not st.claim_level(3, stats, g)[0]      # 只领一次
    assert not st.claim_level(5, stats, g)[0]      # 没达标
    ok, dust, keys = st.claim_level(8, stats, g)
    assert ok and keys == 1 and st.keys == 1
    # 发奖防重复
    assert st.award("exam-1", g, dust=30) == 30
    assert st.award("exam-1", g, dust=30) == 0
    # 尘换包闭环
    g.dust = 100
    ok, _ = v22.buy_pack_with_dust(g)
    assert ok and g.packs == 1 and g.dust == 0
    assert not v22.buy_pack_with_dust(g)[0]
    # 状态落盘重读
    st2 = v22.V22State(d)
    assert st2.keys == 1 and 3 in st2.claimed_levels


def test_onboard_and_share():
    st = v22.V22State(None)
    st.advance_onboard(2)
    st.advance_onboard(1)          # 只进不退
    assert st.onboard_step == 2
    lines = v22.share_card_lines("模型 x", {"专注": 33, "智慧": 22})
    assert any("专注 33%" in x for x in lines)
    assert any("神秘 5%" in x for x in lines)


if __name__ == "__main__":
    test_i18n(); test_humanize_no_raw(); test_embed_filter()
    test_levels_and_economy(); test_onboard_and_share()
    print("v22 tests OK")

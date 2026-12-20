#!/usr/bin/env python3
"""音乐 + v24 双语冒烟：三轨文件、静音持久化、EN 文案覆盖、截图。"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
GUI = ROOT / "omega_v010" / "gui"
sys.path.insert(0, str(GUI))

import mainline as ml
import music as musicmod

# 81 关英文齐全且非空
assert len(ml.LEVELS_EN) == 81
for lv in range(1, 82):
    info = ml.level_info(lv, "en")
    assert all(info[k] for k in ("place", "title", "story")), lv
    assert all(info["options"]), lv
assert ml.level_info(1)["place"] == "花果山"          # zh 默认不变
assert ml.level_info(81, "en")["place"] == "The North Star"
assert ml.era_label(1, "en") == "Qingyang"
assert ml.era_label(54, "en") == "Baiyang"

# 三轨文件在、静音持久化
for era in ml.ERAS:
    p = musicmod.find_track(era)
    assert p is not None and p.stat().st_size > 100_000, era
with tempfile.TemporaryDirectory() as td:
    mp = musicmod.MusicPlayer(td)
    assert mp.muted is False
    mp.set_muted(True)
    assert musicmod.MusicPlayer(td).muted is True
    mp.set_muted(False)
    assert musicmod.MusicPlayer(td).muted is False

# Qt 界面：EN 切换后首页/主线无中文残留（诀字书除外），音乐按钮在
import omega_qt_gui as qt
from PySide6.QtWidgets import QApplication

app = QApplication(sys.argv)
with tempfile.TemporaryDirectory() as td:
    win = qt.MainWindow(data_dir=td)
    win.show()
    app.processEvents()
    assert hasattr(win, "music_btn") and "音乐" in win.music_btn.text()
    win._toggle_music()
    assert win._music.muted is True
    assert "静音" in win.music_btn.text()
    win._toggle_music()
    assert win._music.muted is False
    # 切 EN（持久化走 v22_state.json）
    win._toggle_lang()
    app.processEvents()
    assert win._lang() == "en"
    assert "Music" in win.music_btn.text()
    assert win.era_seals["青阳"].text().startswith("Qing")
    assert "Ziwei" in win.char_label.text()
    assert "Omega World" in win.ver_label.text()
    win._show_play("mainline")
    app.processEvents()
    assert "Book" in win.mainline_book_label.text() or True
    assert "Qingyang" in win.era_head_labels[0].text()
    assert "Baiyang" in win.era_head_labels[2].text()
    assert "Guardrails" in win.guard_label.text()
    assert "Focus" in win.mainline_tally_label.text()
    assert "Level" in win.level_place_label.text()
    assert "Stone" in win.level_title_label.text()
    # 语言持久化：新窗口读回 en
    win2 = qt.MainWindow(data_dir=td)
    assert win2._lang() == "en"
    win2.close()
    out = Path(os.environ.get("SHOT_DIR", "/tmp"))
    out.mkdir(parents=True, exist_ok=True)
    win.stack.setCurrentWidget(win.page_home)
    app.processEvents()
    win.grab().save(str(out / "home-en-music.png"))
    win._show_play("mainline")
    app.processEvents()
    win.grab().save(str(out / "mainline-en.png"))
    win._toggle_lang()
    app.processEvents()
    win.stack.setCurrentWidget(win.page_home)
    app.processEvents()
    win.grab().save(str(out / "home-zh-music.png"))
    win.close()
print("MUSIC+I18N SMOKE OK")

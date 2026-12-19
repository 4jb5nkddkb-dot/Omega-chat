#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""主线「书成紫薇动，律定凤凰训」骨架（v16，用户 2026-12-15 夜定）。

青阳/白阳/红阳三纪元，81 关：训模型=第一关，自动跑=第二关。
角色：菩提老祖（上一纪元紫薇大帝）/ 悟空（本纪元紫薇星下凡灵石）。
第一关内分小关：接模型自设，云端免费/闭源/本地各一分，累加过关
（过关分非评价分）。把关三条：钥匙 BYOK 只存本地不转发、免费只用
自己账号、分数本地累加不公开排名。纯呈现层，不动模型范围与难度。
状态存 save_dir/mainline_state.json，坏了当新状态不崩。
"""
from __future__ import annotations
import json
from pathlib import Path

MAINLINE_NAME = "书成紫薇动，律定凤凰训"
TAGLINE = "一场游戏一场梦，一场游戏一场人生，谁都能来经历一场"
ERAS = ("青阳", "白阳", "红阳")
LEVELS_PER_ERA = 27
TOTAL_LEVELS = 81
CHARACTERS = {
    "菩提老祖": "上一纪元紫薇大帝",
    "悟空": "本纪元紫薇星下凡的灵石（星对石）",
}
# 第一关小关：接上一种得一分，累加 PASS_SCORE 过关；不接不卡死。
LEVEL1_SOURCES = ("云端免费", "闭源", "本地")
LEVEL1_PASS_SCORE = 2
GUARD_LINES = (
    "钥匙自带，只存本地，不转发不抽成",
    "免费额度只用自己的账号，不池化、不绕限流",
    "分数本地累加，不做公开排行榜",
)

def era_of(level: int) -> str:
    level = max(1, min(TOTAL_LEVELS, int(level)))
    return ERAS[(level - 1) // LEVELS_PER_ERA]

def level_title(level: int) -> str:
    if level == 1:
        return "训模型"
    if level == 2:
        return "自动跑"
    return {3: "初入花果山", 4: "拾取行囊", 5: "同行见证",
            6: "三节奏", 7: "路上遇见", 8: "Boss初战",
            9: "经页留字"}.get(level, "待开")

class MainlineState:
    def __init__(self, save_dir=None):
        self.path = Path(save_dir) / "mainline_state.json" if save_dir else None
        self.character = None
        self.level1_connected = []
        self._load()

    def _load(self):
        if not self.path:
            return
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        if d.get("character") in CHARACTERS:
            self.character = d["character"]
        self.level1_connected = [s for s in d.get("level1_connected", [])
                                 if s in LEVEL1_SOURCES]

    def _save(self):
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(
                {"character": self.character,
                 "level1_connected": self.level1_connected},
                ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def choose_character(self, name):
        if name in CHARACTERS:
            self.character = name
            self._save()
        return self.character

    def toggle_level1(self, source):
        if source not in LEVEL1_SOURCES:
            return self.level1_score()
        if source in self.level1_connected:
            self.level1_connected.remove(source)
        else:
            self.level1_connected.append(source)
        self._save()
        return self.level1_score()

    def level1_score(self):
        return len(self.level1_connected)

    def level1_passed(self):
        return self.level1_score() >= LEVEL1_PASS_SCORE

    def current_level(self):
        return 2 if self.level1_passed() else 1

def map_text(state: MainlineState) -> str:
    """81 关地图文本：三纪元分段，当前关点亮，走过留足迹。"""
    cur = state.current_level()
    lines = [f"主线：{MAINLINE_NAME}", TAGLINE, ""]
    if state.character:
        lines.append(f"你是{state.character}——{CHARACTERS[state.character]}。")
    else:
        lines.append("还没选角色：菩提老祖（上一纪元视角）或悟空（本纪元视角）。")
    lines.append("")
    for era_i, era in enumerate(ERAS):
        lines.append(f"【{era}纪元】第 {era_i*LEVELS_PER_ERA+1}–{(era_i+1)*LEVELS_PER_ERA} 关")
        cells = []
        for lv in range(era_i * LEVELS_PER_ERA + 1, (era_i + 1) * LEVELS_PER_ERA + 1):
            mark = "●" if lv == cur else ("✓" if lv < cur else "·")
            name = level_title(lv)
            cells.append(f"{mark}{lv}.{name}" if name != "待开" else f"{mark}{lv}")
        for i in range(0, len(cells), 9):
            lines.append("  ".join(cells[i:i+9]))
        lines.append("")
    lines.append(f"第一关「训模型」小关：接上一种模型得一分，累加 {LEVEL1_PASS_SCORE} 分过关"
                 f"（现在 {state.level1_score()} 分"
                 + ("，已过关，第二关自动跑开着" if state.level1_passed() else "，不接也不卡死")
                 + "）。")
    for s in LEVEL1_SOURCES:
        lines.append(f"  {'✓' if s in state.level1_connected else '○'} {s}")
    lines.append("把关：" + "；".join(GUARD_LINES) + "。")
    lines.append("进游戏注生，出游戏注死——注死不是死，是轮回。经页就是这一生的传记。")
    return "\n".join(lines)

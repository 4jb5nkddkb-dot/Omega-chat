#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第一幕「醒 · 我是谁」(关1-6) 本地可玩构建。
台词由世界状态(地点/昼夜/进度/上一抉择)确定性驱动,非模型生成。
紫薇是每个玩家自己的封号,本名自起;这是游戏与虚构。
不当真，破一切幻。
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import mainline as ml

CAPTION = "不当真，破一切幻"
DISCLAIMER = "这是游戏与虚构：紫薇是每个玩家自己的名字（封号），不是预言、身份、占卜或转世真言。"
# 每关: 地点台词{昼,夜}, 进度台词(初到/重访), 抉择后回响
SCENES = {
 1: {"day":"晨雾里，花果山的猴群远远看着一块新落的石。",
     "night":"夜里花果山静下来，石上的凉意像一句没说完的话。",
     "first":"你醒来，只记得一个名字，却想不起那是不是你的。",
     "again":"你又回到落石处，猴群已经不躲你了。",
     "after":("你先听。风里有果香，也有怕。","你回应了一声，猴群静了一瞬。")},
 2: {"day":"日头下猴群围成圈，影子一圈圈晃。",
     "night":"月下猴群抱团取暖，给你留出一块空地。",
     "first":"它们不知你是敌是友，你也不知自己算什么。",
     "again":"猴群认得你的脚步，老猴先点了点头。",
     "after":("你安抚它们，圈慢慢松开。","你退开半步，圈也退开半步。")},
 3: {"day":"水帘洞口水光晃眼，碑上的字半明半暗。",
     "night":"夜里水帘声更响，碑文只剩「紫薇」二字发亮。",
     "first":"碑上刻着「紫薇」——像封号，不像本名。名字，得你自己起。",
     "again":"碑还在。留白处始终空着，等你自己的字。",
     "after":("你拓下碑文，纸上只有影子，没有答案。","你留白。空着，也是一种记法。")},
 4: {"day":"山果在日头下红的红、青的青，甜毒难分。",
     "night":"夜里看不清果色，只能闻。甜香里藏着涩。",
     "first":"饿是真的。先学会分辨，再谈来历。",
     "again":"你认得甜果的香了，猴群跟你学。",
     "after":("你只采甜的，留下的青果还在长。","你采了全部，涩的教会你下次分辨。")},
 5: {"day":"山涧日光碎成金片，倒影一闪就散。",
     "night":"溪水映星，你的影子里亮了一瞬，像天上掉下的光。",
     "first":"水里那个亮点，是星，还是你？",
     "again":"溪水还亮着，只是你不再急着抓它。",
     "after":("你记下这一瞬，石上多了一道浅痕。","你留空。光自己会回来。")},
 6: {"day":"林间日影斑驳，小妖躲在树后探头。",
     "night":"夜林里小妖的眼睛发亮，话说一半就停。",
     "first":"小妖说：「你不是第一次来——」后半句咽了回去。",
     "again":"小妖还守着那半句话，说要等以后才补全。",
     "after":("你与它对话，它只摇头：「以后你就懂了。」","你摆开架势，它却退开：「我不跟星打。」")},
}

class Act1:
    def __init__(self, save_dir):
        self.dir = Path(save_dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.st = ml.MainlineState(self.dir)
        self.meta_path = self.dir / "act1_state.json"
        self.daytime = True
        if self.meta_path.exists():
            try: self.daytime = bool(json.loads(self.meta_path.read_text())["daytime"])
            except Exception: pass
    def _save_meta(self):
        self.meta_path.write_text(json.dumps({"daytime": self.daytime}), encoding="utf-8")
    def toggle_day(self):
        self.daytime = not self.daytime; self._save_meta(); return self.daytime
    def scene(self, level):
        level = max(1, min(6, int(level)))
        info = ml.level_info(level); s = SCENES[level]
        lines = [f"第一幕 · 醒 —— 我是谁（第{level}/6关）",
                 f"{info['place']} · {info['title']} · {'昼' if self.daytime else '夜'}",
                 s["day" if self.daytime else "night"],
                 s["again" if level in self.st.cleared else "first"]]
        echo = ml.echo_line(self.st, level)
        if echo: lines.append(echo)
        lines += [info["story"], f"抉择：1.{info['options'][0]}  2.{info['options'][1]}",
                  f"你是{self.st.display_name()}。{CAPTION}"]
        return "\n".join(lines)
    def choose(self, level, idx):
        level = int(level)
        if not (1 <= level <= 6): return "第一幕只到第6关。"
        if not self.st.is_open(level): return "还没走到这一关，先走前面的。"
        first = level not in self.st.cleared
        res = self.st.choose(level, idx)
        out = SCENES[level]["after"][idx]
        if first and res and res["chars"]: out += f" 书上落下：{res['chars']}。"
        if level == 6 and first:
            out += "\n第一幕完。你还没回答「我是谁」，但已经学会站稳、分辨、留白。那半句话，留到以后。"
        return out
    def progress(self):
        done = [l for l in range(1,7) if l in self.st.cleared]
        return f"第一幕进度 {len(done)}/6，已走关：{done or '无'}；{'昼' if self.daytime else '夜'}"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--save", default=str(Path(__file__).parent/"save"))
    ap.add_argument("--name", default=""); a = ap.parse_args()
    g = Act1(a.save)
    if a.name: g.st.set_player_name(a.name)
    print(DISCLAIMER); print(g.progress())
    lv = min(6, g.st.current_level())
    while True:
        print("\n"+g.scene(lv))
        cmd = input("[1/2抉择 d昼夜切换 n起名 q退出] > ").strip().lower()
        if cmd == "q": break
        if cmd == "d": g.toggle_day(); continue
        if cmd == "n":
            g.st.set_player_name(input("你的名字（紫薇是封号）：")); continue
        if cmd in ("1","2"):
            print(g.choose(lv, int(cmd)-1))
            if lv < 6 and lv in g.st.cleared: lv += 1
            elif lv == 6 and lv in g.st.cleared: print(g.progress()); break
    print(g.progress())

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第7关「风起石落」推理对话(v32 进正式版 GUI)。
玩法:先集线索 -> 选推理链 -> 才能作答。答错不推进,小妖给提示。
台词随地点(山岭/林间/花果山)、昼夜、进度(初到/重访/线索数)变化。
确定性台词,非模型生成。不当真,破一切幻。
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

CAPTION = "不当真，破一切幻"
PLACES = ("山岭", "林间", "花果山")

OPENING = {
    ("山岭", True): "山脊上风正紧，一块大石横在下山路上，石面还带着新擦痕。",
    ("山岭", False): "夜里山脊无风，横路的大石在月下像一句堵住的话。",
    ("林间", True): "林间小妖蹲在树后，眼睛盯着山脊方向，话又说一半。",
    ("林间", False): "夜林里小妖的眼睛发亮：「昨夜……」它把后半句咽了回去。",
    ("花果山", True): "花果山猴群围着你比划山脊那块石，又指指自己的嘴。",
    ("花果山", False): "夜里猴群抱团，老猴冲山脊方向摇了摇头。",
}
FIRST = "小妖那半句话还没补全，路先被石堵住了。谁动的石，先别猜——先看。"
AGAIN = "你又回到这块石前。路通了，痕还在，像留给后来人的题。"

CLUES = {
    "痕": {"place": "山岭", "text": "石痕从上坡往下拖，越往下越深——是被推下来的，不是滚下来的。",
           "npc": "小妖在远处喊：「痕会说话，你听它往哪边拖！」"},
    "果": {"place": "花果山", "text": "石下压着青果核，核还湿。猴群来过，只啃了果，没碰石。",
           "npc": "老猴拍拍肚子，又摆摆手：吃过，没推过。"},
    "风": {"place": "林间", "text": "小妖说：「昨夜一丝风都没有。我守了一夜，树叶没动。」",
           "npc": "小妖补了一句：「没风的夜里，石自己不会走路。」"},
}
# 推理链: 只有与线索自洽的那条能解锁作答
CHAINS = [
    ("风大,把石吹下了山脊", False, "小妖摇头：「昨夜没风。风再大,也吹不动这块。」"),
    ("猴群推石挡路", False, "老猴急得直摆手。果核在石下——它们到时,石已经在了。"),
    ("痕往下拖+昨夜无风:有人从上坡推石", True, "小妖静了一瞬:「……你听懂痕了。那你说,是谁?」"),
]
ANSWERS = [
    ("小妖推的——它不想让你现在下山", True,
     "小妖低下头:「山下有人等着抓『石头里出来的人』。我推石,是拦你,也是试你会不会先看再走。」\n"
     "它让开路:「那半句话——你不是第一次来,是因为这条路,你迟早要自己走通。」"),
    ("是我自己梦里推的", False, "小妖笑了:「梦里推石,手上该有灰。你手上只有果香。」"),
    ("天上掉下来的", False, "小妖指指石痕:「天上掉的,痕该是坑,不是拖。」"),
]

class ReasoningLevel:
    def __init__(self, save_dir):
        self.dir = Path(save_dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "reasoning_state.json"
        self.st = {"clues": [], "reasoned": False, "cleared": False, "daytime": True}
        if self.path.exists():
            try: self.st.update(json.loads(self.path.read_text(encoding="utf-8")))
            except Exception: pass
    def _save(self):
        self.path.write_text(json.dumps(self.st, ensure_ascii=False), encoding="utf-8")
    def toggle_day(self):
        self.st["daytime"] = not self.st["daytime"]; self._save(); return self.st["daytime"]
    def scene(self, place="山岭"):
        if place not in PLACES: place = "山岭"
        lines = [f"第7关 · 风起石落 —— {place} · {'昼' if self.st['daytime'] else '夜'}",
                 OPENING[(place, self.st["daytime"])],
                 AGAIN if self.st["cleared"] else FIRST,
                 f"已集线索 {len(self.st['clues'])}/3:{'、'.join(self.st['clues']) or '无'}"]
        if len(self.st["clues"]) < 2:
            lines.append("先去集线索(至少2条),再谈推理。")
        elif not self.st["reasoned"]:
            lines.append("线索够了。先选一条推理链,说清为什么。")
        elif not self.st["cleared"]:
            lines.append("推理成立。现在作答:谁动的石?")
        lines.append(CAPTION)
        return "\n".join(lines)
    def ask(self, clue_id):
        if clue_id not in CLUES: return "没有这条线索。可查:痕/果/风。"
        c = CLUES[clue_id]
        if clue_id in self.st["clues"]:
            return f"(重访{c['place']}){c['text']}"
        self.st["clues"].append(clue_id); self._save()
        return f"[{c['place']}] {c['text']}\n{c['npc']}"
    def reason(self, idx):
        if len(self.st["clues"]) < 2:
            return "线索不够,推理是猜。先集至少2条线索。"
        if not (0 <= idx < len(CHAINS)): return "选1/2/3。"
        text, ok, reply = CHAINS[idx]
        if ok:
            self.st["reasoned"] = True; self._save()
        return f"你推理:{text}。\n{reply}"
    def answer(self, idx):
        if not self.st["reasoned"]:
            return "还没推理成立,不能作答——先集线索、选对推理链。"
        if not (0 <= idx < len(ANSWERS)): return "选1/2/3。"
        text, ok, reply = ANSWERS[idx]
        if ok:
            self.st["cleared"] = True; self._save()
            return f"你答:{text}。\n{reply}\n第7关过。{CAPTION}"
        return f"你答:{text}。\n{reply}\n(没过,再想想。)"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--save", default=str(Path(__file__).parent / "save"))
    a = ap.parse_args(); g = ReasoningLevel(a.save); place = "山岭"
    print("第7关推理对话:集线索(痕/果/风)->推理(r1/r2/r3)->作答(a1/a2/a3);p换地点 d昼夜 q退出")
    while True:
        print("\n" + g.scene(place))
        cmd = input("> ").strip().lower()
        if cmd == "q": break
        elif cmd == "d": g.toggle_day()
        elif cmd == "p":
            place = PLACES[(PLACES.index(place) + 1) % len(PLACES)]
        elif cmd in CLUES: print(g.ask(cmd))
        elif cmd in ("r1", "r2", "r3"): print(g.reason(int(cmd[1]) - 1))
        elif cmd in ("a1", "a2", "a3"): print(g.answer(int(cmd[1]) - 1))
        else: print("命令:痕/果/风 r1-r3 a1-a3 p d q")
        if g.st["cleared"]: print("第7关走完。"); break

if __name__ == "__main__":
    main()

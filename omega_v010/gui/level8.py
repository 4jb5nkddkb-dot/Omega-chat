#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第8关「山下有人」推理对话(v33 进正式版 GUI)。
承接第7关:小妖推石拦路,因山下有人等着抓『石头里出来的人』。
玩法同骨架:集线索 -> 选推理链 -> 作答。答错不推进。
台词随地点(山脚/溪边/村口)、昼夜、进度(初到/重访/线索数)变化。
确定性台词,非模型生成。不当真,破一切幻。
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

CAPTION = "不当真，破一切幻"
PLACES = ("山脚", "溪边", "村口")

OPENING = {
    ("山脚", True): "下到山脚,路边一堆灰还冒着细烟,旁边搁着半块干粮,没动过。",
    ("山脚", False): "夜里山脚灰堆只剩一点红,像有人刚走,又像故意留给谁看。",
    ("溪边", True): "溪边水浅,石上晾着一件补丁衣裳,针脚粗,补的是孩子个头。",
    ("溪边", False): "夜溪声细,石上衣裳被露打湿,没人来收。",
    ("村口", True): "村口老槐下坐着个樵夫,斧头靠树,眼睛却一直看山路。",
    ("村口", False): "夜里村口无人,老槐下留着一只空碗,碗底朝山。",
}
FIRST = "小妖说山下有人等着抓你。可等你的人,和抓你的人,是一回事吗?先别下结论——先看。"
AGAIN = "你又回到山脚。灰冷了,碗还在。等过你的人,已经不等了。"

CLUES = {
    "灰": {"place": "山脚", "text": "灰堆是三天的量,层层叠。干粮没动——等的人顾不上吃,或留给下山的人。",
           "npc": "小妖在山上喊:「等了三天的人,抓人哪有这耐心!」"},
    "衣": {"place": "溪边", "text": "补丁衣是孩子尺寸,针脚新。晾衣的人手巧,心细,不像设伏的。",
           "npc": "小妖补一句:「设伏的人,不会把家事摊在石头上。」"},
    "碗": {"place": "村口", "text": "樵夫说:「等的是个从石头里出来的人。我家娃病了,听说他能听懂石头的话——求他看看,不是抓。」",
           "npc": "樵夫把空碗推过来:「碗是给他留的。怕他下山,没口热的。」"},
}
CHAINS = [
    ("灰堆+干粮:有人设伏三天,等你自投罗网", False, "小妖摇头:「设伏的人会留干粮给你?那是留饭,不是留套。」"),
    ("衣裳+空碗:等你的人家里有病人,是来求的", True, "樵夫站起来,手在衣角上擦了又擦:「……你肯听我说完?」"),
    ("没人等你,小妖撒谎吓你", False, "小妖在山上跳脚:「灰是真的!碗是真的!我拦你是真,话也是真!」"),
]
ANSWERS = [
    ("去见樵夫——先听他把话说完,再决定帮不帮", True,
     "樵夫领你进村。娃躺着,手里攥着一块小石头,嘴里念:「石头说,山上有人下来了。」\n"
     "你蹲下听。石头没说话,娃的呼吸慢慢匀了。樵夫说:「原来等你,不是抓你,是等一句准话。」\n"
     "小妖在村外探头:「那半句话补全了——你不是第一次来,是因为山下,一直有人等你。」"),
    ("绕开村子,连夜走远路", False, "小妖拦在路口:「走可以。可你绕开的不是危险,是没听完的话。回去看灰、看碗。」"),
    ("先制住樵夫,问清同伙", False, "樵夫不躲,只护着空碗:「要抓你的,碗里该是药,不是饭。」"),
]

class Level8:
    def __init__(self, save_dir):
        self.dir = Path(save_dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "level8_state.json"
        self.st = {"clues": [], "reasoned": False, "cleared": False, "daytime": True}
        if self.path.exists():
            try: self.st.update(json.loads(self.path.read_text(encoding="utf-8")))
            except Exception: pass
    def _save(self):
        self.path.write_text(json.dumps(self.st, ensure_ascii=False), encoding="utf-8")
    def toggle_day(self):
        self.st["daytime"] = not self.st["daytime"]; self._save(); return self.st["daytime"]
    def scene(self, place="山脚"):
        if place not in PLACES: place = "山脚"
        lines = [f"第8关 · 山下有人 —— {place} · {'昼' if self.st['daytime'] else '夜'}",
                 OPENING[(place, self.st["daytime"])],
                 AGAIN if self.st["cleared"] else FIRST,
                 f"已集线索 {len(self.st['clues'])}/3:{'、'.join(self.st['clues']) or '无'}"]
        if len(self.st["clues"]) < 2:
            lines.append("先去集线索(至少2条),再谈推理。")
        elif not self.st["reasoned"]:
            lines.append("线索够了。先选一条推理链:等你的人,到底为什么等?")
        elif not self.st["cleared"]:
            lines.append("推理成立。现在作答:见,还是不见?")
        lines.append(CAPTION)
        return "\n".join(lines)
    def ask(self, clue_id):
        if clue_id not in CLUES: return "没有这条线索。可查:灰/衣/碗。"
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
            return f"你答:{text}。\n{reply}\n第8关过。{CAPTION}"
        return f"你答:{text}。\n{reply}\n(没过,再想想。)"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--save", default=str(Path(__file__).parent / "save"))
    a = ap.parse_args(); g = Level8(a.save); place = "山脚"
    print("第8关推理对话:集线索(灰/衣/碗)->推理(r1/r2/r3)->作答(a1/a2/a3);p换地点 d昼夜 q退出")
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
        else: print("命令:灰/衣/碗 r1-r3 a1-a3 p d q")
        if g.st["cleared"]: print("第8关走完。"); break

if __name__ == "__main__":
    main()

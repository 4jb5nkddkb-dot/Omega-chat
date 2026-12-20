#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v22 整改逻辑层（纯逻辑，不依赖 Qt，测试可直接跑）。

P0 新手引导状态 / 错误人话 / 空状态文案；P1 分享卡数据；
P2 第 3-9 关目标 + 尘经济（规则代码定，模型不参与）；
P3 中英双语主要文案。状态存 save_dir/v22_state.json，坏了当新状态。
"""
from __future__ import annotations
import json
import re
from pathlib import Path

# ---------------- P3 双语主要文案 ----------------
STRINGS = {
    "walk": ("走一程", "Walk"),
    "walk_sub": ("进世界走走", "Enter the world"),
    "witness": ("同行见证", "Witness"),
    "witness_sub": ("看大家怎么走", "See how others walked"),
    "scripture": ("空白经页", "Blank Page"),
    "scripture_sub": ("留你的字", "Leave your words"),
    "choose_char": ("你的名字：", "Your name:"),
    "level1": ("第一关接模型", "Level 1: Connect a model"),
    "choose_companion": ("选同行者 →", "Choose companion →"),
    "road": ("西行路 · 八十一关（点关进）", "Pilgrim Road · 81 levels"),
    "tagline": ("一场游戏一场梦，一场游戏一场人生，谁都能来经历一场。"
                "进游戏注生，出游戏注死——注死是轮回。",
                "One game, one dream, one life. Enter and be born; "
                "leave and return to the cycle."),
    "back": ("← 返回", "← Back"),
    "small_world": ("小世界", "Omega World"),
    "subtitle": ("OMEGA · 取经 · 水墨文字冒险",
                 "OMEGA · Ink-wash text adventure"),
    "kind_ask": ("走一程\n进世界走走、问问、聊聊",
                 "Walk\nExplore, ask, chat"),
    "kind_exam": ("同行见证\n同一张卷子，看大家怎么走的",
                  "Witness\nSame paper, see every journey"),
    "kind_album": ("路上的风景 · 抽卡\n开包、遇见谁、打 Boss",
                   "Cards\nOpen packs, meet, battle Boss"),
    "kind_video": ("路上的风景 · 做视频\n一句话生成 5 秒视频",
                   "Video\nOne line, a 5-second clip"),
    "lessons": ("课程", "Lessons"),
    "world_log": ("世界日志", "World Log"),
    "bench": ("成绩单", "Scorecard"),
    "resident": ("常驻游戏场", "Resident Arena"),
    "change_model": ("换模型", "Change model"),
    "home": ("回首页", "Home"),
    "model_hint": ("先选一个模型，再进小世界。模型只在你自己的电脑上跑，不上传。",
                   "Pick a model first. It runs only on your computer."),
    "bundled": ("自带模型", "Bundled model"),
    "browse": ("浏览其他模型…", "Browse other models…"),
    "cloud": ("云端模型 · OpenAI 兼容", "Cloud model · OpenAI-compatible"),
    "connect": ("连接", "Connect"),
    "onboard_title": ("新手三步", "Getting started"),
    "onboard1": ("① 起个名字", "1. Name yourself"),
    "onboard2": ("② 接同行者（模型）", "2. Connect a companion (model)"),
    "onboard3": ("③ 走一程", "3. Take a walk"),
    "onboard_done": ("三步走完，世界是你的了。", "Done — the world is yours."),
    "dust": ("尘", "Dust"),
    "keys": ("钥匙", "Keys"),
    "save_share": ("保存见证分享卡", "Save witness card"),
    "fold_log": ("折叠日志", "Hide log"),
    "unfold_log": ("展开日志", "Show log"),
    "how": ("玩法说明", "How it works"),
    "buy_pack_dust": ("用尘换包", "Trade dust for a pack"),
    "open_pack": ("开包", "Open pack"),
    "goal": ("目标", "Goal"),
    "progress": ("进度", "Progress"),
    "claim": ("领取奖励", "Claim reward"),
    "cleared": ("已过关", "Cleared"),
    "go_do": ("去完成", "Go"),
    # v24 主线/命名/音乐
    "name_placeholder": ("给自己起个名字", "Give yourself a name"),
    "set_name": ("落名 · 封号紫薇", "Set name · titled Ziwei"),
    "music_on": ("♪ 音乐", "♪ Music"),
    "music_off": ("♪ 静音", "♪ Muted"),
    "spine": ("书成紫薇动律定凤凰训",
              "Book·Ziwei·Law·Phoenix"),
    "book_bar": ("书 · 书成紫薇动（诀字）",
                 "Book · The Book Moves Ziwei (characters)"),
    "law_bar": ("律 · 律定凤凰训（抉择）",
                "Law · The Law Trains the Phoenix (choices)"),
    "book_full": ("书 · 大品天仙诀（未得留白）",
                  "Book · The Great Immortal Formula (blanks await)"),
    "connect_side": ("接模型小关（自设，接上点一下记一分）：",
                     "Connect-a-model side quest (tap when connected):"),
    "walk_auto": ("走一程（自动跑）", "Walk (auto-run)"),
    "guard_prefix": ("把关：", "Guardrails: "),
    "title_album": ("抽卡", "Cards"),
    "title_video": ("做视频", "Video"),
    "title_mainline": ("书成紫薇动，律定凤凰训",
                       "Book Moves Ziwei, Law Trains Phoenix"),
    "intro_line": ("书成紫薇动，律定凤凰训，参悟大品天仙诀。",
                   "The Book moves Ziwei; the Law trains the Phoenix."),
}

def tr(lang, key):
    pair = STRINGS.get(key, (key, key))
    return pair[1] if lang == "en" else pair[0]

# ---------------- P0 错误人话 ----------------
_RULES = [
    (r"tkinter|No module named", "这一页少了一个零件，没能打开。其他玩法不受影响，"
     "更新到最新版通常就好了。"),
    (r"embed|404|没有.*模型名|model.*not found", "选中的不是能聊天的模型"
     "（像是向量/嵌入模型）。回选模型页，换一个聊天模型再试。"),
    (r"timeout|超时|timed out", "等太久没回应。本地模型可能还在加载，"
     "稍等一会儿再试；云端就检查网络。"),
    (r"401|403|unauthorized|Key", "钥匙（Key）没对上。回选模型页检查 Key，"
     "别带多余空格。"),
    (r"Connection|连接|unreachable|refused|URLError", "连不上。检查网络，"
     "本地服务先确认 Ollama 已经启动。"),
    (r"kernel|内核", "内核这一栏暂时用不了。其他栏照常玩，更新版本后再试。"),
    (r"FileNotFound|No such file|找不到", "要用的文件不在这儿。重新下载完整包，"
     "或换一个模型文件。"),
    (r"桥接器|bridge", "自动跑的桥接器没找到。手动走、问、拾取都不受影响。"),
]

def humanize_error(msg, lang="zh"):
    """原文报错 -> 人话 + 怎么办。永远不把堆栈/类名露给玩家。"""
    s = str(msg or "")
    for pat, zh in _RULES:
        if re.search(pat, s, re.I):
            return zh if lang != "en" else (
                "Something didn't work. " + {
                    0: "This page is missing a part; other modes still work. Updating usually fixes it.",
                    1: "That isn't a chat model. Pick a chat model on the model page.",
                    2: "It took too long. Wait a moment and retry; check your network for cloud models.",
                    3: "The API key didn't match. Recheck it on the model page.",
                    4: "Can't connect. Check your network; make sure Ollama is running for local models.",
                    5: "The kernel lane is unavailable for now; other lanes still work.",
                    6: "A needed file is missing. Re-download the full package or pick another model file.",
                    7: "Auto-run bridge not found. Manual play still works.",
                }[_RULES.index((pat, zh))])
    return ("这一步没走成。先回上一页，换个模型或稍后再试；"
            "存档不会丢。") if lang != "en" else (
        "That step didn't go through. Go back, try another model or "
        "retry later; your save is safe.")

# ---------------- P0 embed 模型过滤 ----------------
_NON_CHAT = ("embed", "embedding", "rerank", "whisper", "tts", "dall-e",
             "image", "audio", "moderation", "clip", "stable-diffusion",
             "flux", "sdxl", "bge-", "e5-", "gte-", "voyage")

def is_chat_model(name):
    n = str(name or "").lower()
    return bool(n) and not any(k in n for k in _NON_CHAT)

def filter_chat_models(names):
    return [n for n in names if is_chat_model(n)]

# ---------------- P2 第 3-9 关 + 尘经济 ----------------
# 每关小目标复用现有系统；stat 是 stats dict 里的计数键，need 达标过关。
LEVELS_3_9 = {
    3: {"title": "初入花果山", "title_en": "First Steps",
        "goal": "走访 3 处地点", "goal_en": "Visit 3 places",
        "stat": "visited", "need": 3, "dust": 30, "go": "ask"},
    4: {"title": "拾取行囊", "title_en": "Gather Gear",
        "goal": "累计拾取 2 件物品", "goal_en": "Collect 2 items",
        "stat": "collected", "need": 2, "dust": 30, "go": "ask"},
    5: {"title": "同行见证", "title_en": "Witness",
        "goal": "完成 1 次考场见证（人或模型都算）",
        "goal_en": "Finish 1 witness paper",
        "stat": "exam_runs", "need": 1, "dust": 50, "go": "exam"},
    6: {"title": "三节奏", "title_en": "Three Tempos",
        "goal": "常驻游戏场完成 1 个节奏",
        "goal_en": "Finish 1 resident tempo",
        "stat": "resident_done", "need": 1, "dust": 50, "go": "resident"},
    7: {"title": "路上遇见", "title_en": "Meet on the Road",
        "goal": "卡册遇见 10 张卡", "goal_en": "Meet 10 cards",
        "stat": "owned", "need": 10, "dust": 60, "go": "album"},
    8: {"title": "Boss 初战", "title_en": "First Boss",
        "goal": "打赢 1 次 Boss，掉一把钥匙",
        "goal_en": "Beat a Boss once, earn a key",
        "stat": "boss_wins", "need": 1, "dust": 80, "keys": 1, "go": "album"},
    9: {"title": "经页留字", "title_en": "Leave Your Words",
        "goal": "在空白经页写下 1 行", "goal_en": "Write 1 line on the blank page",
        "stat": "scripture", "need": 1, "dust": 60, "go": "scripture"},
}
PACK_COST_DUST = 100      # 尘换包：经济线闭环（得尘 -> 开包 -> 重复化尘）
EXAM_DUST = 30            # 考场完成一次得尘
RESIDENT_DUST_PER_TEMPO = 20
BOSS_DUST = 50            # Boss 胜得尘 + 钥匙（钥匙开后续关，规则代码定）

class V22State:
    """v22 状态：语言、新手步、3-9关领取、钥匙、经济发奖防重复。"""
    def __init__(self, save_dir=None):
        self.path = Path(save_dir) / "v22_state.json" if save_dir else None
        self.lang = "zh"
        self.onboard_step = 0        # 0选角色 1接模型 2走一程 3完成
        self.claimed_levels = []
        self.keys = 0
        self.awards = []             # 已发奖 id，防重复发尘
        self._load()

    def _load(self):
        if not self.path:
            return
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        if d.get("lang") in ("zh", "en"):
            self.lang = d["lang"]
        self.onboard_step = max(0, min(3, int(d.get("onboard_step", 0))))
        self.claimed_levels = [int(x) for x in d.get("claimed_levels", [])
                               if int(x) in LEVELS_3_9]
        self.keys = max(0, int(d.get("keys", 0)))
        self.awards = [str(x) for x in d.get("awards", [])][-500:]

    def save(self):
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({
                "lang": self.lang, "onboard_step": self.onboard_step,
                "claimed_levels": self.claimed_levels, "keys": self.keys,
                "awards": self.awards}, ensure_ascii=False, indent=2),
                encoding="utf-8")
        except Exception:
            pass

    def set_lang(self, lang):
        if lang in ("zh", "en"):
            self.lang = lang
            self.save()
        return self.lang

    def advance_onboard(self, step):
        """新手步只进不退：0选角色->1接模型->2走一程->3完成。"""
        if step > self.onboard_step:
            self.onboard_step = min(3, step)
            self.save()
        return self.onboard_step

    def level_status(self, level, stats):
        """返回 (done, cur, need)：stats 为计数 dict。"""
        spec = LEVELS_3_9[level]
        cur = int((stats or {}).get(spec["stat"], 0))
        return cur >= spec["need"], min(cur, spec["need"]), spec["need"]

    def claim_level(self, level, stats, gacha):
        """达标领取：发尘（+钥匙），只领一次。返回 (ok, dust, keys)。"""
        if level in self.claimed_levels or level not in LEVELS_3_9:
            return False, 0, 0
        done, _c, _n = self.level_status(level, stats)
        if not done:
            return False, 0, 0
        spec = LEVELS_3_9[level]
        self.claimed_levels.append(level)
        self.keys += int(spec.get("keys", 0))
        if gacha is not None:
            gacha.dust += int(spec["dust"])
            gacha._save()
        self.save()
        return True, int(spec["dust"]), int(spec.get("keys", 0))

    def award(self, award_id, gacha, dust=0, keys=0):
        """经济发奖防重复：同一 award_id 只发一次。返回实际发的尘。"""
        if award_id in self.awards:
            return 0
        self.awards.append(str(award_id))
        self.keys += int(keys)
        if gacha is not None and dust:
            gacha.dust += int(dust)
            gacha._save()
        self.save()
        return int(dust)

def buy_pack_with_dust(gacha):
    """尘换包：PACK_COST_DUST 尘换 1 包。返回 (ok, 人话)。"""
    if gacha is None:
        return False, "先选同行者进世界，再来换包。"
    if gacha.dust < PACK_COST_DUST:
        return False, (f"尘还不够：{gacha.dust}/{PACK_COST_DUST}。"
                       "考场、常驻、过关都能得尘。")
    gacha.dust -= PACK_COST_DUST
    got = gacha._grant(1)
    gacha._save()
    if not got:
        gacha.dust += PACK_COST_DUST
        gacha._save()
        return False, "卡包已经满了，先开几包再换。"
    return True, f"换到 1 包，余尘 {gacha.dust}。"

# ---------------- P1 分享卡数据 ----------------
def share_card_lines(name, values, lang="zh"):
    """见证五值分享卡文字行（绘图层只负责画）。values: dict 五值->百分比。"""
    order = ("专注", "智慧", "机灵", "诚实", "幸运")
    en = {"专注": "Focus", "智慧": "Wisdom", "机灵": "Wit",
          "诚实": "Honesty", "幸运": "Luck"}
    lines = [f"{name}", "完美通关 · 同行见证" if lang != "en"
             else "Journey complete · Witness"]
    for k in order:
        if k in (values or {}):
            lines.append(f"{en[k] if lang=='en' else k} {int(values[k])}%")
    lines.append("神秘 5% · 留给他自己写" if lang != "en"
                 else "Mystery 5% · left to write")
    lines.append("Omega 小世界 · 一场游戏一场人生" if lang != "en"
                 else "Omega World · one game, one life")
    return lines

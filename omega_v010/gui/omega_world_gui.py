#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Omega 小世界 GUI v0.1.7 — Windows 可玩版。

纯标准库 tkinter + NumPy，双击 run_gui.bat 运行；启动时选一个模型
产品 .npz（全能线任意一块都行，Drive 备份里的 s57300 就行）。

能玩什么：
  - 走动：7 个地点按钮，人物会跟你走，昼夜每 4 步一翻。
  - 查看 / 拾取 / 对话：可见物品和在场人物都是按钮，点就行。
  - 问问题：4 道自态问题按钮，或自己打字问。
  - 抽卡：卡册页签里 60 张卡（人物 30 / 法宝 15 / 地点 15），
    开包抽卡；卡包只靠玩得来——打开来玩就有 5 包、走路每 4 步
    1 包、到新地点 1 包、取经完成 3 包，上限攒 10 包；不卖包。
    卡册和卡包数存 gacha_progress.json，重启还在。
  - 对战：最强 5 张卡组队打 Boss（赢了得 1 包，想打就打），
    或找随机对手切磋练手；分享已抽到的卡，一天得 1 包。
    战力只用卡上已有的攻/守，不另编数值。
  - 视频：视频页签里输入一句提示词（比如“孙悟空在花果山练功”），
    点生成，就出一段 5 秒 MP4：本地解析提示词里的人物、地点、动作
    和白天/夜晚，地点定背景色调、动作定镜头快慢、白天/夜晚定明暗，
    画面上有提示词原文、名字、地点和一句旁白。视频是本地渲染的
    （PIL 画帧 + ffmpeg 编码），不改模型、不用联网；存在 videos/
    里，重启还在，点开就能看。只输一个人名（比如孙悟空）也照样
    生成；提示词里什么都没认出来也生成默认的，界面写清认出
    了什么、默认了什么，不拒绝、不崩。
  - 课程：课程页签里教学线（用一句话生成视频 / 让小模型认出
    地点 / 给商品做促销视频 / 答错了先做三项诊断），按顺序读课文、做完打勾记进度；
    进度存在课程文件夹自己的 progress.json，不碰游戏存档。
    第 2 课动手跑探针那一步在开发工作台上做，游戏里只读课、打勾。
  - 自动玩：按“自动玩 12 步”，桥接器把每步的接地分交给内核，内核逐
    步选出下一个动作（observe / explore / exploit / stabilize），不
    再固定轮换。需要界面旁有桥接器（omega-world-bridge）；没有找到
    时自动玩会明说，不会悄悄轮换。桥接器的配置（omega.toml）保持
    self_modify 关闭：内核只选动作，不自己改策略。
  - 接地计分：每句模型回话都当场判对错（和世界状态对不对得上），
    答对数实时显示；对话默认存进 dialog_log.jsonl（可关）。

人格：启动时默认 omega；下拉可换紫薇 / 悟空 / 一一 / Dayan，
意图框里写一句想干的事（比如“去花果山找金箍棒”），点应用。
"""
import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import agent_runtime as ar
import kernel_autoplay as ka
import world_anchor as wa
import world_loop as wl
import world_persist as wp
import world_state as ws
import world_self_probe as wsp
from player_progress import PlayerProgress
import gacha as gz  # 抽卡：60 张卡池 + 开包经济（v0.1.4，见 gacha.py）
import video_maker as vm  # 视频：输入提示词生成 MP4（v0.1.6，见 video_maker.py）

PERSONAS = ["omega", "紫薇", "悟空", "一一", "Dayan"]
LOCATIONS = ["花果山", "水帘洞", "高老庄", "流沙河", "取经路", "南海", "天宫"]
AUTO_STEPS = 12

# ---- 外观（对齐设计稿 ~/workspace/user/files/omega_ui.html；只改表现层）----
# token 取自稿子：底色 #03050a / #010206，青 #7ff6ff / #38d6e8，
# 橙 #ffb35c / #ff7a3d，文字 #d9f6ff，等宽字体做标签。tkinter 没有
# 真圆角/发光/渐变：圆角用 Frame 描边 + Canvas 画，渐变用纯色近似，
# 发光用描边色 + 浅色字模拟。纯标准库，不引新依赖。
BG = "#03050a"        # 页面底
BG_PANEL = "#05060e"  # 星图 / 终端底
BG_CARD = "#0a1220"   # 按钮 / 卡片底
BG_INPUT = "#03060c"  # 输入框底
BG_GLOW = "#2a1a06"   # 星图中心暖光
CYAN = "#7ff6ff"      # 主青
CYAN_LINE = "#38d6e8" # 描边青
CYAN_DIM = "#6fa8ba"  # 暗青（次要文字）
AMBER = "#ffb35c"     # 主橙
ORANGE = "#ff7a3d"    # 橙（自动运行按钮）
TEXT = "#d9f6ff"      # 主文字
TEXT_SOFT = "#b5e6f2" # 终端文字
GREEN = "#6dffb0"     # 答对
RED = "#ff6b86"       # 答错
BORDER = "#1f4a55"    # 深青描边
FONT_UI = ("Microsoft YaHei", 10)
FONT_MONO = ("Consolas", 10)
FONT_MONO_BIG = ("Consolas", 12, "bold")
# 星图地点英文副标（稿子里的 Pilgrim Road 一类，只做展示）
LOC_EN = {"花果山": "FLOWER FRUIT MT", "水帘洞": "WATER CURTAIN",
          "高老庄": "GAO VILLAGE", "流沙河": "SAND RIVER",
          "取经路": "PILGRIM ROAD", "南海": "SOUTH SEA", "天宫": "HEAVEN"}
# 卡册稀有度配色（和顶栏 pill 的做法一样：深底 + 彩色字）
RARITY_COLOR = {"SSR": AMBER, "SR": CYAN, "R": GREEN, "C": TEXT_SOFT}
DIM = "#33525e"  # 没抽到的卡：暗色空位


class Game:
    """不依赖界面的游戏逻辑：世界 + 模型 + 接地计分 + 存档。"""

    def __init__(self, ckpt, data_dir=None):
        self.ckpt = str(ckpt)
        self.data_dir = Path(data_dir) if data_dir is not None else HERE
        self.model, self.tok, self.step, self.arch = wl.load_world_model(self.ckpt)
        # 世界记得你：先读 world_save.json，有就回到上次的世界（不是 S0）；
        # 没有或坏了才从 S0 开始。data_dir 也是测试用的隔离目录。
        saved_state, saved_me = wp.load_game(self.data_dir)
        self.state = saved_state if saved_state is not None else ws.WorldState()
        self.me = saved_me if saved_me is not None else wa.SelfState()
        self.restored = saved_state is not None
        self.qi = 0
        self.loc_idx = 4  # 取经路在轮换表里的位置
        self.correct = 0
        self.total = 0
        self.last_reply = ""  # 上一步模型回话（内核自动玩的观察用）
        self.last_err = 0.0  # 上一步接地分（内核自动玩的观察用）
        self.archive_path = self.data_dir / "dialog_log.jsonl"
        self.archive_on = True
        self.archive_warned = False
        self._save_warned = False
        # 玩家进度（flutter/games 的 PlayerProgress 模式）：到过几处地点、
        # 拾过几件物品、取经完成几次，存 player_progress.json。出生地
        # 取经路算到过，pill 起手就是足迹 1/7。
        self.progress = PlayerProgress(self.data_dir / "player_progress.json",
                                       locations=LOCATIONS)
        self.progress.visit(self.state.visitor_location)
        # 抽卡（v0.1.4）：60 张卡池 + 开包经济，存 gacha_progress.json，
        # 和 player_progress.json 同目录、同容错做法。启动即领在场包
        # （打开来玩就有 5 包，上限 10 包，包满了就是 0，不报错）。
        self.gacha = gz.Collection(self.data_dir / "gacha_progress.json")
        self.presence_packs = self.gacha.presence_pack()
        self.memory = ar.CognitiveMemoryBuffer(capacity=3)
        self._last_turn = None  # 最近一次模型调用的输入（供 record 写档用）

    def save_world(self):
        """把当前世界 + 自我状态落盘；失败只告警一次，不崩界面。"""
        try:
            wp.save_game(self.data_dir, self.state, self.me)
        except Exception as e:  # noqa: BLE001 - 存档失败不能崩游戏
            if not self._save_warned:
                self._save_warned = True
                print(f"[world] save failed: {type(e).__name__}: {e}")

    def generate(self, prompt, max_new):
        # 在线记忆防复读：把缓存的答对示例拼在提示最前面，再送入模型。
        # 只拼与当前状态相同的示例——状态变了，旧答案就是错答案。
        # 空缓存（或同状态无示例）时 format_examples() 返回空串，提示
        # 与原来一字不差。
        prefix = self.memory.format_examples(state=self.state.summary())
        full = prefix + self._with_events(prompt)
        self._last_turn = {"prompt": full, "base_prompt": prompt,
                           "memory_examples": self.memory.examples()}
        ids = self.tok.encode(full, add_bos=True)
        try:
            out = self.model.generate_cached(ids, max_new, temperature=0.0)
        except Exception:
            out = self.model.generate(ids, max_new_tokens=max_new,
                                      temperature=0.0)
        return self.tok.decode(out[len(ids):])

    def _with_events(self, prompt):
        """最近事件拼进提示：放在状态摘要之后、问题之前。
        没有事件时原样返回；摘要不在提示里时（不该发生）直接追加。"""
        ev = self.state.events_text()
        if not ev:
            return prompt
        summary = self.state.summary()
        if summary in prompt:
            return prompt.replace(summary, summary + "\n" + ev, 1)
        return prompt + "\n" + ev

    def apply_reply_tools(self, reply):
        """把模型回话里的工具调用（《工具》参数】，已有协议）解析成一次
        世界转移：同一回答在不同世界状态下走向不同（真的状态机）。
        没有完整调用时什么都不做；调用名不在世界工具里时不执行、只记
        一笔。成功转移后立刻落盘。返回给界面看的一行说明（无事为空串）。
        计分与记忆缓存都在调用前已按“回话生成时的状态”算好，不受影响。
        回话驱动的动作只更新到过/拾过这些事实，不发开包（包是玩家自己
        走路、内核探索的奖励）。"""
        if not reply:
            return ""
        calls = ar.Protocol().call_re().findall(reply)
        if not calls:
            return ""
        tools = self.state.tools()
        done, unknown = [], []
        for name, arg in calls:
            arg = arg.strip()
            if name not in tools:
                unknown.append(name)
                continue
            before_loc = self.state.visitor_location
            res = tools[name](arg)
            done.append(f"{name}{arg}：{res}")
            if name == "移动" and self.state.visitor_location != before_loc:
                self.progress.visit(self.state.visitor_location)
            if name == "拾取" and "拾起了" in res:
                self.progress.collect(arg)
        if done:
            self.save_world()
        parts = []
        if done:
            parts.append("世界动了：" + "；".join(done))
        if unknown:
            parts.append("没接的动作：" + "、".join(sorted(set(unknown))))
        return "。".join(parts)

    def _with_tool_note(self, note, reply):
        """回话收尾的工具调用：把转移说明追加到 note 里（界面看得到）。"""
        tn = self.apply_reply_tools(reply)
        if not tn:
            return note
        return f"{note}；{tn}" if note else tn

    def _state_snapshot(self):
        """当前真实标准状态（写档用：判卷的 ground truth，不是模型说的）。"""
        st = self.state
        return {"location": st.visitor_location,
                "time_step": st.time_step,
                "day_night": st.day_night(),
                "present_characters": st.present_characters(),
                "present_items": st.present_items(),
                "carried_items": st.carried_items(),
                "summary": st.summary()}

    def _remember(self, prompt_text, reply):
        """答对才记：把（当前真实状态摘要，提问/动作，正确回复）写进记忆缓存。"""
        if reply:
            self.memory.add_success(self.state.summary(), prompt_text, reply)

    def anchor_prompt(self, user_text):
        return wa.anchor_prompt(self.me, self.state) + "\n" + user_text

    def ask(self, qi):
        q = wsp.QUESTIONS[qi]
        cont = self.generate(ws.world_prompt(self.state, q), 32)
        ok, note = wsp.score(self.state, qi, cont)
        if ok:
            self._remember(q, cont)
        return cont, (0.0 if ok else 1.0), self._with_tool_note(note, cont)

    def ask_free(self, text):
        cont = self.generate(ws.world_prompt(self.state, text), 32)
        flags = self.state.validate(cont)
        if not flags:
            self._remember(text, cont)
        return cont, (1.0 if flags else 0.0), self._with_tool_note(
            "; ".join(flags), cont)

    def move(self, dest):
        before_step = self.state.time_step
        is_new = dest not in self.progress.visited
        res = self.state.move(dest)
        self.save_world()  # 世界动了就落盘，叙述生成失败也不丢这一步
        completed = self.progress.visit(dest)
        # 抽卡给包（v0.1.4）：只有真走出去了才算——原地不动不 tick，
        # 不给包。走路每 4 步 1 包（余数攒着）、到新地点 1 包、
        # 取经完成 3 包，都按 gacha.py 里已验通的规则，上限 10 包。
        earned = []
        if self.state.time_step > before_step:
            n = self.gacha.earn_for_steps(self.state.time_step - before_step)
            if n:
                earned.append(f"走路卡包 +{n}")
            if is_new:
                n = self.gacha.earn_for_location()
                if n:
                    earned.append("新地点卡包 +1")
        if completed:
            n = self.gacha.earn_for_pilgrimage()
            if n:
                earned.append("取经完成卡包 +3")
        cont = self.generate(self.anchor_prompt(f"你来到了{dest}，说说这里。"), 16)
        flags = self.state.validate(cont)
        if not flags:
            self._remember(f"你来到了{dest}，说说这里。", cont)
        note = self._with_tool_note("; ".join(flags), cont)
        text = res + cont
        if completed:
            text += (f"\n★ 七地走遍，取经完成！这是第 {self.progress.pilgrimages} "
                     "次走完。新的取经路开始了。")
        if earned:
            text += "\n（" + "、".join(earned) + "）"
        return text, (1.0 if flags else 0.0), note

    def look(self):
        res = self.state.look("")
        self.save_world()
        return res, 0.0, ""

    def take(self, item):
        res = self.state.take(item)
        self.save_world()
        if "拾起了" in res:
            self.progress.collect(item)
        return res, (0.0 if "拾起了" in res else 1.0), ""

    def talk(self, name):
        # 对话先是世界动作：人物开口（tick + 事件 + 落盘），再是模型续聊。
        # 回话本身不变（仍是模型纯文本），人物那句留在世界日志里。
        self.state.talk(name)
        self.save_world()
        cont = self.generate(self.anchor_prompt(f"和{name}说说话。"), 24)
        flags = self.state.validate(cont)
        if not flags:
            self._remember(f"和{name}说说话。", cont)
        return cont, (1.0 if flags else 0.0), self._with_tool_note(
            "; ".join(flags), cont)

    def observation(self, step):
        """当前世界快照，写给桥接器看：和 v0.1.0 sidecar 的 observation
        同格式，内核据此选下一步动作。"""
        return {"step": step,
                "location": self.state.visitor_location,
                "time_step": self.state.time_step,
                "daynight": self.state.day_night(),
                "present": self.state.present_characters(),
                "visible": self.state.present_items(),
                "carried": self.state.carried_items(),
                "persona": self.me.persona if hasattr(self.me, "persona") else "omega",
                "intent": getattr(self.me, "intent", ""),
                "last_reply": self.last_reply,
                "grounded_error": self.last_err,
                "world_summary": self.state.summary()}

    def run_kernel_action(self, action):
        """执行内核选出的一个动作；返回 (label, reply, err, note)。

        每个动作的做法和旧版固定轮换那一支一字不差，唯一的区别是动作
        来自内核，不再按固定顺序轮换。白名单外的动作一律按 noop 处理：
        什么都不做，接地分记 0。"""
        if action in ("observe", "stabilize"):
            qi = self.qi % len(wsp.QUESTIONS)
            self.qi += 1
            reply, err, note = self.ask(qi)
            return f"[{action}] {wsp.QUESTIONS[qi]}", reply, err, note
        if action == "explore":
            cur = self.state.visitor_location
            for _ in range(len(LOCATIONS)):
                self.loc_idx = (self.loc_idx + 1) % len(LOCATIONS)
                dest = LOCATIONS[self.loc_idx]
                if dest != cur:
                    break
            reply, err, note = self.move(dest)
            return f"[explore] 去{dest}", reply, err, note
        if action == "exploit":
            visible = self.state.present_items()
            if visible:
                reply, err, note = self.take(visible[0])
                return f"[exploit] 拾取{visible[0]}", reply, err, note
            present = self.state.present_characters()
            if present:
                reply, err, note = self.talk(present[0])
                return f"[exploit] 和{present[0]}说话", reply, err, note
            reply, err, note = self.ask(1)
            return "[exploit] 问在场人物", reply, err, note
        return "[noop]", "", 0.0, "noop"

    def record(self, action, reply, err, note=""):
        self.total += 1
        if err == 0.0:
            self.correct += 1
        # 先取走本轮输入再判断是否存档：查看/拾取不调模型，_last_turn 为空，
        # 不会把上一轮的输入错贴到这一条上；存档关掉时也不留陈旧输入。
        last = self._last_turn
        self._last_turn = None
        if not self.archive_on:
            return
        rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
               "action": action, "reply": reply,
               "grounded_error": err, "note": note,
               "verdict": "correct" if err == 0.0 else "wrong",
               "state": self._state_snapshot()}
        if last is not None:
            # prompt 是实际送入模型的完整输入（含记忆示例）；base_prompt
            # 是去掉示例后的原始提示；memory_examples 是当轮生效的示例。
            # 微调导出时用 base_prompt + reply + state 拼对齐语料。
            rec["prompt"] = last["prompt"]
            rec["base_prompt"] = last["base_prompt"]
            rec["memory_examples"] = last["memory_examples"]
        try:
            with open(self.archive_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:
            if not self.archive_warned:
                self.archive_warned = True
                print(f"存档写失败，已暂停存档：{e}", flush=True)
            self.archive_on = False


class App:
    def __init__(self, root, ckpt=None):
        self.root = root
        self.root.title("Omega 小世界 v0.1.7")
        # 默认窗口按屏幕高度自适应：768 高的本本上不再顶出屏幕，底栏够得着。
        _sh = self.root.winfo_screenheight()
        _h = min(880, max(620, _sh - 60))
        self.root.geometry(f"780x{_h}")
        # 最小高 700：再小固定行（顶栏/星图/页签/底栏/状态）就塞不下，
        # grid 会把页签压到终端上面叠在一起。
        self.root.minsize(700, 700)
        self.root.configure(background=BG)
        try:
            import tkinter.font as tkfont
            tkfont.nametofont("TkDefaultFont").configure(family="Microsoft YaHei", size=10)
            tkfont.nametofont("TkTextFont").configure(family="Microsoft YaHei", size=10)
            tkfont.nametofont("TkFixedFont").configure(family="Consolas", size=10)
        except Exception:
            pass
        self._apply_theme()
        self.game = None
        self.busy = False
        self.auto_running = False
        self.auto_left = 0
        self.driver = None  # 内核自动玩的桥接器驱动（未启动时为空）
        self.move_buttons = {}  # 地点 -> 走动按钮（当前位置高亮用）
        self._build()
        self._set_status("正在准备…")
        self.root.after(200, lambda: self._startup(ckpt))

    def _apply_theme(self):
        """clam 主题 + 稿子配色：深底、青描边、橙点缀。失败时静默回退
        系统默认主题（功能不受影响）。"""
        try:
            style = ttk.Style(self.root)
            style.theme_use("clam")
            style.configure("TFrame", background=BG)
            style.configure("TLabel", background=BG, foreground=TEXT,
                            font=FONT_UI)
            style.configure("TLabelframe", background=BG, foreground=CYAN,
                            font=FONT_MONO, bordercolor=BORDER)
            style.configure("TLabelframe.Label", background=BG,
                            foreground=CYAN, font=FONT_MONO)
            style.configure("TButton", background=BG_CARD, foreground=TEXT,
                            font=FONT_UI, bordercolor=BORDER,
                            focuscolor=CYAN, lightcolor=BG_CARD,
                            darkcolor=BG_CARD)
            style.map("TButton",
                      background=[("active", "#12233a"),
                                  ("disabled", BG_CARD)],
                      foreground=[("disabled", CYAN_DIM)])
            style.configure("Current.TButton", background="#12233a",
                            foreground=CYAN, bordercolor=CYAN)
            style.configure("TEntry", fieldbackground=BG_INPUT,
                            foreground=TEXT, bordercolor=BORDER,
                            insertcolor=CYAN)
            style.configure("TCombobox", fieldbackground=BG_INPUT,
                            foreground=TEXT, bordercolor=BORDER,
                            arrowcolor=CYAN)
            style.map("TCombobox",
                      fieldbackground=[("readonly", BG_INPUT)])
            style.configure("TCheckbutton", background=BG,
                            foreground=TEXT_SOFT)
            style.configure("TNotebook", background=BG,
                            bordercolor=BORDER)
            style.configure("TNotebook.Tab", background=BG_CARD,
                            foreground=CYAN_DIM, font=FONT_UI,
                            padding=(12, 6), bordercolor=BORDER)
            style.map("TNotebook.Tab",
                      background=[("selected", "#12233a")],
                      foreground=[("selected", CYAN)])
        except Exception:
            pass

    def _build(self):
        # 根窗口用 grid：只有终端行（row 3）能伸缩，其余行固定高度。
        # 窗口不够高时只压终端，页签和底栏永远够得着。之前全用 pack，
        # 终端（expand）排在页签前面，窗口一矮 pack 就先压最后排的
        # 页签/底栏/状态条，768 高的屏上最大化也点不到底栏。
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(3, weight=1)
        # ---- 顶栏两行：第一行 logo + 人格 / 意图，第二行状态 pill ----
        top = ttk.Frame(self.root)
        top.grid(row=0, column=0, sticky="ew", padx=8, pady=(6, 2))
        logo = tk.Frame(top, bg=BG)
        logo.pack(side="left", padx=(0, 8))
        tk.Label(logo, text="OMEGA // 小世界", font=FONT_MONO_BIG,
                 fg=CYAN, bg=BG).pack(anchor="w")
        tk.Label(logo, text="WORLD OF OMEGA", font=("Consolas", 8),
                 fg=CYAN_DIM, bg=BG).pack(anchor="w")
        ttk.Label(top, text="人格：").pack(side="left")
        self.persona_var = tk.StringVar(value="omega")
        self.persona_cb = ttk.Combobox(top, textvariable=self.persona_var,
                                       values=PERSONAS, width=8, state="readonly")
        self.persona_cb.pack(side="left", padx=4)
        ttk.Label(top, text="我想：").pack(side="left", padx=(8, 0))
        self.intent_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.intent_var, width=20).pack(side="left", padx=4)
        ttk.Button(top, text="应用", command=self._apply_self).pack(side="left", padx=4)
        self.archive_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="记录对话", variable=self.archive_var,
                        command=self._toggle_archive).pack(side="left", padx=6)
        pills = ttk.Frame(self.root)
        pills.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 4))
        self.step_var = tk.StringVar(value="第 0 步 STEP 0")
        self._pill(pills, self.step_var, CYAN).pack(side="left", padx=(0, 6))
        self.day_var = tk.StringVar(value="白天 DAY")
        self._pill(pills, self.day_var, AMBER).pack(side="left", padx=3)
        self.score_var = tk.StringVar(value="答对 0 / 0")
        self._pill(pills, self.score_var, CYAN).pack(side="left", padx=3)
        self.progress_var = tk.StringVar(value="足迹 0/7 · 拾取 0/6")
        self._pill(pills, self.progress_var, GREEN).pack(side="left", padx=3)
        self.pack_var = tk.StringVar(value="卡包 0")
        self._pill(pills, self.pack_var, AMBER).pack(side="left", padx=3)
        self.album_var = tk.StringVar(value="卡册 · 已遇见 0 张")
        self._pill(pills, self.album_var, CYAN).pack(side="left", padx=3)

        wf = ttk.LabelFrame(self.root, text="世界状态")
        wf.grid(row=2, column=0, sticky="ew", padx=8, pady=4)
        # ---- 星图：稿子里的轨道 + 中心核 + 角色节点 + 位置标题 + 物品角标 ----
        self.map_canvas = tk.Canvas(wf, height=170, bg=BG_PANEL,
                                    highlightthickness=1,
                                    highlightbackground=BORDER)
        self.map_canvas.pack(fill="x", padx=6, pady=(6, 2))
        self.map_canvas.bind("<Configure>", lambda e: self._draw_map())
        self.world_vars = {}
        for key in ("地点", "时间", "在场人物", "可见物品", "随身物品", "自我"):
            row = ttk.Frame(wf)
            row.pack(fill="x", padx=6, pady=1)
            ttk.Label(row, text=key + "：", width=8).pack(side="left")
            v = tk.StringVar(value="—")
            ttk.Label(row, textvariable=v).pack(side="left")
            self.world_vars[key] = v
        self._draw_map()

        # ---- 终端：稿子里的 // TERMINAL 框，等宽字体，发言按角色着色 ----
        self.log = scrolledtext.ScrolledText(self.root, height=10, state="disabled",
                                             wrap="word", bg=BG_INPUT, fg=TEXT_SOFT,
                                             font=FONT_MONO, insertbackground=CYAN,
                                             selectbackground="#12233a",
                                             relief="flat", borderwidth=1,
                                             highlightbackground=BORDER,
                                             highlightthickness=1)
        self.log.grid(row=3, column=0, sticky="nsew", padx=8, pady=4)
        self.log.tag_configure("you", foreground=CYAN)
        self.log.tag_configure("omega", foreground=AMBER)
        self.log.tag_configure("ok", foreground=GREEN)
        self.log.tag_configure("bad", foreground=RED)
        self.log.tag_configure("note", foreground=CYAN_DIM)

        # ---- 七页签：稿子里的走动 / 动作 / 问问题分段控件 + 卡册 + 视频 + 课程 + 世界日志 ----
        nb = ttk.Notebook(self.root)
        nb.grid(row=4, column=0, sticky="ew", padx=8, pady=4)
        mf = ttk.Frame(nb)
        nb.add(mf, text="走动 MOVE")
        af = ttk.Frame(nb)
        nb.add(af, text="动作 ACTION")
        qf = ttk.Frame(nb)
        nb.add(qf, text="问问题 ASK")
        gf = ttk.Frame(nb)
        nb.add(gf, text="卡册 ALBUM")
        self._build_album(gf)
        vf = ttk.Frame(nb)
        nb.add(vf, text="视频 VIDEO")
        self._build_video(vf)
        lf = ttk.Frame(nb)
        nb.add(lf, text="课程 LESSONS")
        self._build_lessons(lf)
        wf = ttk.Frame(nb)
        nb.add(wf, text="世界日志 LOG")
        self._build_world_log(wf)

        for loc in LOCATIONS:
            b = ttk.Button(mf, text=loc, width=8,
                           command=lambda d=loc: self._do(f"去{loc}", lambda: self.game.move(d)))
            b.pack(side="left", padx=2, pady=4)
            self.move_buttons[loc] = b

        ttk.Button(af, text="查看", width=8,
                   command=lambda: self._do("查看", self.game.look)).pack(side="left", padx=2, pady=4)
        self.take_frame = ttk.Frame(af)
        self.take_frame.pack(side="left", padx=6, pady=4)
        self.talk_frame = ttk.Frame(af)
        self.talk_frame.pack(side="left", padx=6, pady=4)

        for qi, q in enumerate(wsp.QUESTIONS):
            ttk.Button(qf, text=q, width=16,
                       command=lambda i=qi: self._do(f"问：{wsp.QUESTIONS[i]}",
                                                      lambda: self.game.ask(i))).pack(side="left", padx=2, pady=4)
        self.free_var = tk.StringVar()
        ttk.Entry(qf, textvariable=self.free_var, width=24).pack(side="left", padx=4, pady=4)
        ttk.Button(qf, text="发送", command=self._ask_free).pack(side="left", pady=4)

        bf = ttk.Frame(self.root)
        bf.grid(row=5, column=0, sticky="ew", padx=8, pady=6)
        # ---- 自动运行：稿子里的橙色渐变大按钮（tkinter 无渐变，用纯色近似）----
        self.auto_btn = tk.Button(bf, text=">> 内核自动运行 · AUTO-RUN 12 STEPS",
                                  command=self._auto_start,
                                  bg=ORANGE, fg="#1a0d02",
                                  activebackground=AMBER,
                                  activeforeground="#1a0d02",
                                  disabledforeground=CYAN_DIM,
                                  font=("Consolas", 11, "bold"),
                                  relief="flat", padx=16, pady=6)
        self.auto_btn.pack(side="left", padx=2)
        self.stop_btn = tk.Button(bf, text="停", command=self._auto_stop,
                                  state="disabled",
                                  bg=BG_CARD, fg=TEXT,
                                  activebackground="#12233a",
                                  disabledforeground=CYAN_DIM,
                                  font=FONT_UI, relief="flat", padx=12, pady=6)
        self.stop_btn.pack(side="left", padx=2)
        self.auto_var = tk.StringVar(value="")
        tk.Label(bf, textvariable=self.auto_var, font=FONT_MONO,
                 fg=CYAN_DIM, bg=BG).pack(side="left", padx=8)

        self.status_var = tk.StringVar(value="")
        tk.Label(self.root, textvariable=self.status_var, font=FONT_MONO,
                 fg=CYAN_DIM, bg=BG_PANEL, anchor="w").grid(row=6, column=0, sticky="ew", padx=8, pady=(0, 6))
        self._set_enabled(False)

    @staticmethod
    def _pill(parent, textvar, color):
        """稿子里的状态 pill：深底 + 彩色细框 + 等宽字。"""
        return tk.Label(parent, textvariable=textvar, font=FONT_MONO,
                        fg=color, bg=BG_CARD, relief="solid",
                        borderwidth=1, padx=8, pady=2)

    def _set_enabled(self, on):
        for w in (self.persona_cb, self.auto_btn):
            try:
                w.configure(state="normal" if on else "disabled")
            except Exception:
                pass

    def _set_status(self, text):
        self.status_var.set(text)
        self.root.update_idletasks()

    def _startup(self, ckpt):
        if ckpt is None:
            ckpt = filedialog.askopenfilename(
                title="选一个模型产品（.npz）",
                initialdir=str(HERE),
                filetypes=[("NumPy 模型", "*.npz"), ("全部文件", "*.*")])
            if not ckpt:
                messagebox.showinfo("Omega 小世界", "没有选模型，退出。")
                self.root.destroy()
                return
        self._set_status(f"正在加载模型 {Path(ckpt).name}…")
        try:
            self.game = Game(ckpt)
        except Exception as e:
            messagebox.showerror("加载失败", f"模型加载失败：\n{e}")
            self.root.destroy()
            return
        self._set_enabled(True)
        prov = getattr(self.game.model, "provenance", None)
        src = (f" 来源 {prov['source_sha256'][:12]}…"
               if prov and prov.get("source_sha256") else "（无来源元数据）")
        self._set_status(f"模型 {Path(ckpt).name}（{self.game.step} 步）已加载{src}，开始玩吧。")
        if self.game.restored:
            self._log(f"欢迎回来。你在{self.game.state.visitor_location}，"
                      f"第{self.game.state.time_step}步"
                      f"{self.game.state.day_night()}。世界还记得上次的事，"
                      "日志页签里能看到。")
        else:
            self._log(f"欢迎来到小世界。你在{self.game.state.visitor_location}，"
                      f"{self.game.state.day_night()}。")
        self._refresh_world()
        if self.game.presence_packs:
            self._log(f"在场就有：这次来了 {self.game.presence_packs} 包卡包，卡册页签里能开。")
        self._refresh_video()

    def _apply_self(self):
        if not self.game:
            return
        self.game.me.set_persona(self.persona_var.get())
        self.game.me.set_intent(self.intent_var.get().strip())
        self.game.save_world()  # 自我设定也是世界的一部分，改了就存
        self._log(f"你现在是{self.game.me.persona}。想：{self.intent_var.get().strip() or '（无）'}")
        self._refresh_world()

    def _toggle_archive(self):
        if self.game:
            self.game.archive_on = self.archive_var.get()

    def _refresh_world(self):
        if not self.game:
            return
        st = self.game.state
        join = lambda xs: "、".join(xs) if xs else "无"
        self.world_vars["地点"].set(st.visitor_location)
        self.world_vars["时间"].set(f"第 {st.time_step} 步 {st.day_night()}")
        self.world_vars["在场人物"].set(join(st.present_characters()))
        self.world_vars["可见物品"].set(join(st.present_items()))
        self.world_vars["随身物品"].set(join(st.carried_items()))
        self.world_vars["自我"].set(self.game.me.anchor_lines())
        self.score_var.set(f"答对 {self.game.correct} / {self.game.total}")
        self.progress_var.set(self.game.progress.progress_text())
        self.pack_var.set(f"卡包 {self.game.gacha.packs}")
        self.album_var.set(f"卡册 · 已遇见 {self.game.gacha.owned_count()} 张")
        self._refresh_album()
        if hasattr(self, "boss_var"):
            self._refresh_battle()
        if hasattr(self, "lesson_status_var"):
            self._refresh_lessons()
        self.step_var.set(f"第 {st.time_step} 步 STEP {st.time_step}")
        self.day_var.set(f"{st.day_night()} "
                         f"{'NIGHT' if st.day_night() == '夜晚' else 'DAY'}")
        # 当前位置的走动按钮高亮（稿子里的 YOU ARE HERE）
        for loc, b in self.move_buttons.items():
            try:
                b.configure(style="Current.TButton"
                            if loc == st.visitor_location else "TButton")
            except Exception:
                pass
        self._draw_map()
        for frame, items, verb, fn in (
                (self.take_frame, st.present_items(), "拾取", self.game.take),
                (self.talk_frame, st.present_characters(), "对话", self.game.talk)):
            for w in frame.winfo_children():
                w.destroy()
            if not items:
                ttk.Label(frame, text=f"{verb}：无").pack(side="left")
            for name in items:
                ttk.Button(frame, text=f"{verb}{name}", width=12,
                           command=lambda n=name, f=fn, v=verb: self._do(
                               f"{v}{n}", lambda: f(n))).pack(side="left", padx=2)
        self._refresh_world_log()

    def _build_world_log(self, parent):
        """世界日志页签：世界记得的事，按发生顺序只读显示。
        是记忆，不是任务清单：没有勾选、没有清除按钮、不记分——
        只让玩家一眼看到世界记得。"""
        ttk.Label(parent, text="世界记得最近 12 件事。不催你，不记分，"
                              "只是发生过。").pack(anchor="w", padx=4, pady=(4, 0))
        self.world_log_text = scrolledtext.ScrolledText(
            parent, height=6, state="disabled", wrap="word",
            bg=BG_PANEL, fg=TEXT_SOFT, font=FONT_MONO, relief="flat",
            borderwidth=1, highlightbackground=BORDER, highlightthickness=1)
        self.world_log_text.pack(fill="both", expand=True, padx=4, pady=4)

    def _refresh_world_log(self):
        if not self.game or not hasattr(self, "world_log_text"):
            return
        events = self.game.state.events
        if events:
            lines = [f"第{ws.int_to_zh(e['step'])}步{e['text']}"
                     for e in events]
            text = "\n".join(lines)
        else:
            text = "世界刚开始，还没发生什么事。走走看看，世界就记住了。"
        w = self.world_log_text
        w.configure(state="normal")
        w.delete("1.0", "end")
        w.insert("1.0", text)
        w.configure(state="disabled")
        w.see("end")

    def _build_album(self, parent):
        """卡册页签（v0.1.4）：60 张卡分人物 / 宝物 / 地点三类，
        抽到的亮起、没抽到的留“？？？”空位；顶上显示已遇见的张数、
        尘和卡包数，开包按钮就在页签里。卡片区是固定高度的滚动区
        ——页签不长高，终端和底栏在 768 高的屏上不受影响。
        卡册是已遇见的回看，不是集齐目标：不显示“还差几张”，
        不设集齐奖励。"""
        head = ttk.Frame(parent)
        head.pack(fill="x", padx=4, pady=(4, 0))
        self.album_count_var = tk.StringVar(value="卡册 · 已遇见 0 张 · 尘 0")
        ttk.Label(head, textvariable=self.album_count_var).pack(side="left")
        self.pack_btn = ttk.Button(head, text="开包（0 包）",
                                   command=self._open_pack)
        self.pack_btn.pack(side="right", padx=4)
        wrap = ttk.Frame(parent)
        wrap.pack(fill="x", padx=4, pady=(2, 4))
        self.album_canvas = tk.Canvas(wrap, height=40, bg=BG_PANEL,
                                      highlightthickness=1,
                                      highlightbackground=BORDER)
        vsb = ttk.Scrollbar(wrap, orient="vertical",
                            command=self.album_canvas.yview)
        self.album_canvas.configure(yscrollcommand=vsb.set)
        self.album_canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.album_inner = ttk.Frame(self.album_canvas)
        self._album_win = self.album_canvas.create_window(
            (0, 0), window=self.album_inner, anchor="nw")
        self.album_inner.bind(
            "<Configure>",
            lambda e: self.album_canvas.configure(
                scrollregion=self.album_canvas.bbox("all")))
        self.album_canvas.bind(
            "<Configure>",
            lambda e: self.album_canvas.itemconfigure(
                self._album_win, width=e.width))
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.album_canvas.bind(ev, self._album_wheel)
            self.album_inner.bind(ev, self._album_wheel)
        # 卡片：每类一个标题行 + 10 列小卡片；标签只建一次，
        # 以后就地改字改色，不重建（滚条位置不动）。
        self.album_chips = {}
        self.album_headers = {}
        for c in range(10):
            self.album_inner.grid_columnconfigure(c, weight=1)
        row = 0
        for kind in ("人物", "法宝", "地点"):
            cards = [c for c in gz.CARDS if c["kind"] == kind]
            hdr = tk.Label(self.album_inner,
                           text=f"{kind} · 已遇见 0 张",
                           font=("Microsoft YaHei", 9, "bold"),
                           fg=CYAN_DIM, bg=BG)
            hdr.grid(row=row, column=0, columnspan=10, sticky="w")
            self.album_headers[kind] = hdr
            row += 1
            for i, c in enumerate(cards):
                lab = tk.Label(self.album_inner, text="？？？",
                               font=("Microsoft YaHei", 9),
                               fg=DIM, bg=BG_PANEL, width=9,
                               relief="solid", borderwidth=1)
                lab.grid(row=row + i // 10, column=i % 10,
                         padx=1, pady=1, sticky="ew")
                lab.bind("<MouseWheel>", self._album_wheel)
                lab.bind("<Button-4>", self._album_wheel)
                lab.bind("<Button-5>", self._album_wheel)
                self.album_chips[c["name"]] = lab
            row += (len(cards) + 9) // 10
        # 对战 + 分享（v0.1.7）：Boss 一直在，想打就打，最强 5 张卡出战；
        # 分享已抽到的卡，一天 1 包。都在卡册页签里，不另开页签。
        bframe = ttk.LabelFrame(parent, text="对战 BATTLE · 分享 SHARE")
        bframe.pack(fill="x", padx=4, pady=(2, 4))
        self.boss_var = tk.StringVar(value="Boss：—")
        ttk.Label(bframe, textvariable=self.boss_var).pack(
            anchor="w", padx=4)
        self.team_var = tk.StringVar(value="你的战队：—")
        ttk.Label(bframe, textvariable=self.team_var).pack(
            anchor="w", padx=4)
        self.record_var = tk.StringVar(value="战绩：胜 0 负 0 · Boss 胜场 0")
        ttk.Label(bframe, textvariable=self.record_var).pack(
            anchor="w", padx=4)
        brow = ttk.Frame(bframe)
        brow.pack(fill="x", padx=4, pady=(2, 4))
        self.boss_btn = ttk.Button(brow, text="挑战 Boss",
                                   command=self._challenge_boss)
        self.boss_btn.pack(side="left", padx=2)
        self.rival_btn = ttk.Button(brow, text="切磋对手",
                                    command=self._practice_battle)
        self.rival_btn.pack(side="left", padx=2)
        self.share_btn = ttk.Button(brow, text="分享得包",
                                    command=self._share_card)
        self.share_btn.pack(side="left", padx=2)
        self.battle_var = tk.StringVar(value="有 5 张卡才能出战。")
        ttk.Label(bframe, textvariable=self.battle_var).pack(
            anchor="w", padx=4)

    def _refresh_battle(self):
        """对战区刷新：Boss 队、你的最强 5 张、战绩、按钮状态。
        Boss 一直在：有 5 张卡就能打，不限次数、不看日期。"""
        g = self.game.gacha if self.game else None
        if g is None:
            return
        boss = gz.daily_boss_team()
        self.boss_var.set(
            f"Boss：{boss[0]['name']}队（战力 {gz.team_power(boss)}）"
            f"——{'、'.join(c['name'] for c in boss)}")
        team = gz.strongest_team(g)
        if len(team) < 5:
            self.team_var.set(
                f"你的战队：已有 {len(team)}/5 张，有 5 张才能出战")
            self.boss_btn.configure(state="disabled")
            self.rival_btn.configure(state="disabled")
            self.battle_var.set("有 5 张卡才能出战。")
        else:
            self.team_var.set(
                f"你的战队：{'、'.join(c['name'] for c in team)}"
                f"（战力 {gz.team_power(team)}）")
            self.boss_btn.configure(state="normal")
            self.rival_btn.configure(state="normal")
            self.battle_var.set("Boss 在那儿，想打就打。")
        self.record_var.set(
            f"战绩：胜 {g.battles_won} 负 {g.battles_lost}"
            f" · Boss 胜场 {g.boss_wins}")
        self.share_btn.configure(state="normal" if g.cards else "disabled")

    def _challenge_boss(self):
        """挑战 Boss：最强 5 张卡对 Boss 战队，想打就打，赢了得 1 包。"""
        if not self.game or self.busy:
            return
        g = self.game.gacha
        res = g.challenge_boss()
        if res is None:
            self._set_status("有 5 张卡才能出战，先去开包。")
            return
        line = (f"Boss {res['boss_name']}队：战力 {res['team_power']} 对 "
                f"{res['rival_power']}，{'胜' if res['win'] else '负'}。")
        if res["win"]:
            self._log(f"打赢 Boss！{line}得 {res['granted']} 包。")
            self.battle_var.set(f"打赢 Boss！{line}")
        else:
            self._log(f"Boss 太强，{line}想再打就再打。")
            self.battle_var.set(f"Boss 太强，{line}")
        self._refresh_world()

    def _practice_battle(self):
        """切磋对手：最强 5 张卡对随机 5 张队，练手、不发包。"""
        if not self.game or self.busy:
            return
        g = self.game.gacha
        res = g.practice_battle(random.Random())
        if res is None:
            self._set_status("有 5 张卡才能出战，先去开包。")
            return
        self._log(f"切磋：战力 {res['team_power']} 对 {res['rival_power']}，"
                  f"{'赢了' if res['win'] else '输了'}"
                  f"（对手：{'、'.join(res['rival'])}）。")
        self._refresh_world()

    def _share_card(self):
        """分享得包：分享最稀有的已抽卡，一天 1 包。文案打进日志里，
        用户自己复制去发（离线版，没有服务器）。"""
        if not self.game or self.busy:
            return
        g = self.game.gacha
        text = g.share_card()
        if text is None:
            self._set_status("还没抽到卡，先去开一包。")
            return
        got = g.earn_for_share()
        self._log("分享：\n" + text)
        if got:
            self._set_status(f"分享成功，得 {got} 包卡包。")
        else:
            self._set_status("今天分享过了，明天再来得包。")
        self._refresh_world()

    def _album_wheel(self, event):
        """卡册滚动区的滚轮：Windows 是 delta，Linux 是 4/5 号键。"""
        delta = getattr(event, "delta", 0)
        if getattr(event, "num", None) == 4 or delta > 0:
            self.album_canvas.yview_scroll(-1, "units")
        elif getattr(event, "num", None) == 5 or delta < 0:
            self.album_canvas.yview_scroll(1, "units")

    def _refresh_album(self):
        """按收藏情况刷新卡册：抽到的亮起（稀有度配色），没抽到的
        留“？？？”空位；每类标题和顶上计数、开包按钮同步。"""
        g = self.game.gacha if self.game else None
        owned = g.cards if g is not None else {}
        for kind in ("人物", "法宝", "地点"):
            cards = [c for c in gz.CARDS if c["kind"] == kind]
            got = sum(1 for c in cards if c["name"] in owned)
            self.album_headers[kind].configure(
                text=f"{kind} · 已遇见 {got} 张")
            for c in cards:
                lab = self.album_chips[c["name"]]
                if c["name"] in owned:
                    lab.configure(text=f"【{c['rarity']}】{c['name']}",
                                  fg=RARITY_COLOR[c["rarity"]])
                else:
                    lab.configure(text="？？？", fg=DIM)
        if g is not None:
            self.album_count_var.set(
                f"卡册 · 已遇见 {g.owned_count()} 张"
                f" · 尘 {g.dust}")
            self.pack_btn.configure(text=f"开包（{g.packs} 包）",
                                    state="normal" if g.packs > 0
                                    else "disabled")

    def _open_pack(self):
        """界面里开一包：1 包 5 张，按 gacha.py 已验通的概率和保底；
        新卡进卡册，重复卡变 10 尘记着、不重复占位。没包时按钮
        是灰的，点不到这里；真没包就明说去向。"""
        if not self.game or self.busy:
            return
        g = self.game.gacha
        if g.packs <= 0:
            self._set_status("没有卡包了：走路、到新地点、取经完成都有包，下次打开来玩也有。")
            return
        res = g.open_one(random.Random())
        if res is None:
            return
        parts = []
        for c in res["drawn"]:
            if c["name"] in res["new"]:
                parts.append(f"【{c['rarity']}】{c['name']}（新）")
            else:
                parts.append(f"【{c['rarity']}】{c['name']}（重复，尘+10）")
        pity = "（保底）" if res["pity"] else ""
        self._log(f"开包{pity}：{'、'.join(parts)}")
        self._refresh_world()
        self._set_status(f"开包完成：新卡 {len(res['new'])} 张，"
                         f"卡册已遇见 {g.owned_count()} 张，余 {g.packs} 包。")

    def _build_video(self, parent):
        """视频页签（v0.1.6）：输入一句提示词，点生成，出一段 5 秒 MP4。
        列表只留 2 行高、按钮挤在列表右侧，整个页签和卡册页签
        差不多高，终端不被压扁。生成在后台线程里跑（约几秒），
        不卡界面；提示词里什么都没认出来也生成默认的，状态栏
        写清认出了什么、默认了什么。"""
        self.video_busy = False
        self._video_thread = None
        self._video_result = None
        self._video_progress = None
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=4, pady=(4, 0))
        ttk.Label(row, text="提示词：").pack(side="left")
        self.video_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.video_var, width=30).pack(
            side="left", padx=4)
        self.video_btn = ttk.Button(row, text="生成视频",
                                    command=self._video_generate)
        self.video_btn.pack(side="left", padx=4)
        self.video_status_var = tk.StringVar(
            value="输入一句提示词，比如“孙悟空在花果山练功”，生成 5 秒视频。")
        ttk.Label(row, textvariable=self.video_status_var).pack(
            side="left", padx=4)
        lrow = ttk.Frame(parent)
        lrow.pack(fill="x", padx=4, pady=(2, 4))
        self.video_listbox = tk.Listbox(lrow, height=2, bg=BG_PANEL,
                                        fg=TEXT_SOFT, font=FONT_MONO,
                                        selectbackground="#12233a",
                                        highlightbackground=BORDER,
                                        highlightthickness=1)
        vsb = ttk.Scrollbar(lrow, orient="vertical",
                            command=self.video_listbox.yview)
        self.video_listbox.configure(yscrollcommand=vsb.set)
        self.video_listbox.pack(side="left", fill="both", expand=True)
        vsb.pack(side="left", fill="y")
        brow = ttk.Frame(lrow)
        brow.pack(side="left", padx=(4, 0))
        ttk.Button(brow, text="打开播放",
                   command=self._video_open).pack(pady=1)
        ttk.Button(brow, text="刷新列表",
                   command=self._refresh_video).pack(pady=1)

    def _refresh_video(self):
        """按 videos/ 目录刷新视频列表（重启后还在，就是靠读目录）。"""
        lb = getattr(self, "video_listbox", None)
        if lb is None:
            return
        try:
            vids = vm.list_videos()
        except Exception:
            vids = []
        sel = lb.curselection()
        sel_name = lb.get(sel[0]) if sel else None
        lb.delete(0, "end")
        for p in vids:
            lb.insert("end", p.name)
        if sel_name is not None:
            for i in range(lb.size()):
                if lb.get(i) == sel_name:
                    lb.selection_set(i)
                    break

    @staticmethod
    def _find_lessons_dir():
        """找课程文件夹：打包版在程序目录旁的 learning-track，开发版
        在 workspace 根目录的 learning-track；都没有就返回 None，
        页签只显示一句提示，不崩。"""
        cands = []
        if getattr(sys, "frozen", False):
            cands.append(Path(sys.executable).resolve().parent
                         / "learning-track")
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                cands.append(Path(meipass) / "learning-track")
        cands.append(HERE / "learning-track")
        if len(HERE.parents) > 2:
            cands.append(HERE.parents[2] / "learning-track")
        for d in cands:
            if (d / "lessons.json").is_file():
                return d
        return None

    def _build_lessons(self, parent):
        """课程页签：教学线，按 lessons.json 顺序列出，点开读课文，
        做完打勾记进度。进度存在课程文件夹自己的 progress.json，
        不碰游戏的 player_progress.json / gacha_progress.json /
        dialog_log.jsonl。只做打开课程、读课、打勾，不调模型、
        不写游戏存档、不联网。第 2 课动手跑探针那一步在开发工作台
        上做，游戏里只读课文、打勾——页签里写明了，不承诺。"""
        self.lesson_tv = None
        self.lesson_dir = self._find_lessons_dir()
        top = ttk.Frame(parent)
        top.pack(fill="x", padx=4, pady=(4, 0))
        self.lesson_status_var = tk.StringVar(value="课程")
        ttk.Label(top, textvariable=self.lesson_status_var).pack(side="left")
        ttk.Label(top, text="第 2 课动手跑探针那一步在开发工作台上做，"
                  "这里只读课、打勾。").pack(side="left", padx=8)
        if self.lesson_dir is None:
            ttk.Label(parent, text="课程文件夹没找到：这次安装没带课程，"
                      "游戏其他玩法不受影响。").pack(padx=4, pady=8)
            return
        try:
            sys.path.insert(0, str(self.lesson_dir))
            import track_viewer as ltv
        except Exception as e:
            ttk.Label(parent, text=f"课程读不出来：{e}").pack(padx=4, pady=8)
            return
        self.lesson_tv = ltv
        self.lesson_manifest = ltv.load_manifest(
            self.lesson_dir / "lessons.json")
        self.lessons = self.lesson_manifest["lessons"]
        self.lesson_progress_path = self.lesson_dir / "progress.json"
        self.lesson_progress = ltv.load_progress(
            self.lesson_progress_path,
            [l["id"] for l in self.lessons])
        for l in self.lessons:
            self.lesson_progress.setdefault("lessons", {}).setdefault(
                l["id"], {"done": False, "done_at": None, "note": ""})
        self.lesson_current = 0
        main = ttk.Frame(parent)
        main.pack(fill="both", expand=True, padx=4, pady=(2, 0))
        self.lesson_listbox = tk.Listbox(main, width=38, bg=BG_PANEL,
                                         fg=TEXT_SOFT, font=FONT_MONO,
                                         selectbackground="#12233a",
                                         highlightbackground=BORDER,
                                         highlightthickness=1)
        self.lesson_listbox.pack(side="left", fill="y")
        self.lesson_listbox.bind("<<ListboxSelect>>",
                                 lambda e: self._select_lesson())
        self.lesson_text = scrolledtext.ScrolledText(
            main, wrap="word", state="disabled", bg=BG_INPUT, fg=TEXT_SOFT,
            font=FONT_MONO, relief="flat", borderwidth=1,
            highlightbackground=BORDER, highlightthickness=1)
        self.lesson_text.pack(side="left", fill="both", expand=True,
                              padx=(4, 0))
        bottom = ttk.Frame(parent)
        bottom.pack(fill="x", padx=4, pady=(2, 4))
        ttk.Label(bottom, text="你的观察（一句）：").pack(side="left")
        self.lesson_note_var = tk.StringVar()
        ttk.Entry(bottom, textvariable=self.lesson_note_var).pack(
            side="left", fill="x", expand=True, padx=4)
        ttk.Button(bottom, text="标记完成",
                   command=self._lesson_mark_done).pack(side="left")
        ttk.Button(bottom, text="取消完成",
                   command=self._lesson_unmark).pack(side="left", padx=4)
        self._refresh_lessons()
        self._select_lesson(0)

    def _refresh_lessons(self):
        """按进度刷新课程列表和顶上计数；课程文件夹没找到时什么都不做。"""
        if self.lesson_tv is None:
            return
        lb = getattr(self, "lesson_listbox", None)
        if lb is None:
            return
        lb.delete(0, "end")
        done = 0
        for l in self.lessons:
            st = self.lesson_progress["lessons"][l["id"]]
            mark = "✓" if st["done"] else "○"
            done += bool(st["done"])
            lb.insert("end",
                      f"{mark} 第 {l['id']} 课 {l['title']}（{l['level']}）")
        self.lesson_status_var.set(f"已完成 {done}/{len(self.lessons)}")
        lb.selection_clear(0, "end")
        lb.selection_set(self.lesson_current)

    def _select_lesson(self, index=None):
        """点开一课：右边只读显示课文全文，底栏带回已写的观察。"""
        if self.lesson_tv is None:
            return
        if index is None:
            sel = self.lesson_listbox.curselection()
            if not sel:
                return
            index = sel[0]
        self.lesson_current = index
        lesson = self.lessons[index]
        path = self.lesson_dir / lesson["file"]
        try:
            body = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            body = f"课文件找不到了：{path}"
        self.lesson_text.config(state="normal")
        self.lesson_text.delete("1.0", "end")
        self.lesson_text.insert("1.0", body)
        self.lesson_text.config(state="disabled")
        note = self.lesson_progress["lessons"][lesson["id"]].get("note", "")
        self.lesson_note_var.set(note)

    def _lesson_mark_done(self):
        if self.lesson_tv is None:
            return
        lesson = self.lessons[self.lesson_current]
        self.lesson_tv.mark_done(self.lesson_progress, lesson["id"],
                                 self.lesson_note_var.get())
        self.lesson_tv.save_progress(self.lesson_progress_path,
                                     self.lesson_progress)
        self._refresh_lessons()
        self._select_lesson(self.lesson_current)

    def _lesson_unmark(self):
        if self.lesson_tv is None:
            return
        lesson = self.lessons[self.lesson_current]
        self.lesson_tv.unmark(self.lesson_progress, lesson["id"])
        self.lesson_tv.save_progress(self.lesson_progress_path,
                                     self.lesson_progress)
        self._refresh_lessons()
        self._select_lesson(self.lesson_current)

    def _video_generate(self):
        """点“生成视频”：空提示词就提示一句；其余一律进后台线程
        渲染，界面不卡，好了再回填列表和状态。认出/默认的情况
        写在状态栏和终端里，什么都没认出来也照样生成。"""
        if not self.game:
            self.video_status_var.set("还没加载模型，等一下再点。")
            return
        if self.video_busy:
            return
        prompt = self.video_var.get().strip()
        if not prompt:
            self.video_status_var.set("先输入一句提示词，比如“孙悟空在花果山练功”。")
            return
        info = vm.parse_prompt(prompt)
        self.video_busy = True
        self._video_result = None
        self._video_progress = None
        self.video_btn.configure(state="disabled")
        self.video_status_var.set(f"正在生成视频…（{info['note']}）")
        self._log(f"你想看“{prompt}”的视频：正在生成…")
        def _run():
            try:
                path, info2 = vm.render_video(
                    prompt,
                    progress=lambda i, n: setattr(
                        self, "_video_progress", (i, n)))
                self._video_result = ("ok", (path, info2))
            except Exception as e:
                self._video_result = ("err", str(e))
        self._video_thread = threading.Thread(target=_run, daemon=True)
        self._video_thread.start()
        self.root.after(200, self._video_poll)

    def _video_poll(self):
        """后台渲染的心跳：线程没完就 200ms 后再看；完了就回填。"""
        if self._video_thread is not None and self._video_thread.is_alive():
            if self._video_progress is not None:
                i, n = self._video_progress
                self.video_status_var.set(f"正在生成视频…（{i}/{n} 帧）")
            self.root.after(200, self._video_poll)
            return
        self.video_busy = False
        self.video_btn.configure(state="normal")
        kind, val = self._video_result or ("err", "生成中断了。")
        if kind == "ok":
            path, info = val
            self._refresh_video()
            self.video_status_var.set(f"视频已生成：{info['note']}")
            self._log(f"{path.name} 已生成（{info['note']}），"
                      f"视频页签里点“打开播放”就能看。")
        else:
            self.video_status_var.set(val)
            self._log(f"视频没生成：{val}")

    def _video_open(self):
        """打开播放选中的视频（系统默认播放器）。"""
        sel = self.video_listbox.curselection()
        if not sel:
            self.video_status_var.set("先在列表里选一个视频。")
            return
        name = self.video_listbox.get(sel[0])
        try:
            vm.open_video(vm.video_dir() / name)
        except Exception as e:
            self.video_status_var.set(str(e))

    def _log(self, text):
        """终端着色：你（青）、欧米伽（橙）、答对（绿）、答错（红），
        其余默认终端色。签名与旧版一致，仍是一次一行纯文本。"""
        self.log.configure(state="normal")
        for line in str(text).split("\n"):
            if line.startswith("你："):
                self.log.insert("end", "你：", "you")
                self._insert_verdict(line[2:])
            elif line.startswith("欧米伽："):
                self.log.insert("end", "欧米伽：", "omega")
                self._insert_verdict(line[4:])
            elif line:
                self._insert_verdict(line)
            self.log.insert("end", "\n")
        self.log.configure(state="disabled")
        self.log.see("end")

    def _insert_verdict(self, text):
        """把一行里的 [✓ 答对] / [✗ 答错] 标绿 / 标红，括号备注标暗青。"""
        import re
        for part in re.split(r"(\[✓ 答对\]|\[✗ 答错\])", text):
            if part == "[✓ 答对]":
                self.log.insert("end", part, "ok")
            elif part == "[✗ 答错]":
                self.log.insert("end", part, "bad")
            elif part.startswith("（") and part.endswith("）"):
                self.log.insert("end", part, "note")
            elif part:
                self.log.insert("end", part)

    def _draw_map(self):
        """画稿子里的星图：星星 + 暖光 + 双轨道 + 中心核 + 角色节点
        + 左上地点标题 + 右下可拾取物品角标。没加载模型时只画底图
        （轨道、中心核、占位标题），不读游戏状态。"""
        cv = getattr(self, "map_canvas", None)
        if cv is None:
            return
        try:
            cv.delete("all")
            w = cv.winfo_width() or 748
            h = 220
            cx, cy = w // 2, h // 2
            import math
            import random
            # 星星（固定种子，位置不跳）
            rng = random.Random(42)
            for _ in range(14):
                x = rng.randint(20, max(21, w - 20))
                y = rng.randint(12, h - 12)
                r = rng.choice((1, 2))
                cv.create_oval(x - r, y - r, x + r, y + r,
                               fill="#d9f6ff", outline="")
            # 中心暖光：三层同心圆由深到浅模拟径向光晕
            for rx, ry, col in ((150, 88, "#141005"), (115, 68, "#1d1507"),
                                (85, 50, BG_GLOW)):
                cv.create_oval(cx - rx, cy - ry, cx + rx, cy + ry,
                               fill=col, outline="")
            # 双轨道（虚线圆）
            cv.create_oval(cx - 175, cy - 88, cx + 175, cy + 88,
                           outline="#6b4a22", dash=(5, 4), width=1)
            cv.create_oval(cx - 112, cy - 56, cx + 112, cy + 56,
                           outline="#2a5a66", dash=(5, 4), width=1)
            # 四角定位框（稿子里的 corner bracket）
            for x0, y0, dx, dy in ((8, 8, 1, 1), (w - 8, 8, -1, 1),
                                   (8, h - 8, 1, -1), (w - 8, h - 8, -1, -1)):
                cv.create_line(x0, y0 + 14 * dy, x0, y0, x0 + 14 * dx, y0,
                               fill=CYAN, width=2)
            # 中心核：橙色圆 + 亮心 + 人名
            cv.create_oval(cx - 34, cy - 34, cx + 34, cy + 34,
                           fill=AMBER, outline="#fff1d6", width=1)
            cv.create_oval(cx - 20, cy - 20, cx + 20, cy + 20,
                           fill="#fff1d6", outline="")
            cv.create_text(cx, cy - 4, text="欧米伽", font=("Microsoft YaHei", 11, "bold"),
                           fill="#1a0d02")
            cv.create_text(cx, cy + 12, text="OMEGA · YOU",
                           font=("Consolas", 7), fill="#3a1a04")
            # 状态（有模型才读；没模型画占位）
            loc, step, chars, items = "—", 0, [], []
            if getattr(self, "game", None) is not None:
                st = self.game.state
                loc = st.visitor_location
                step = st.time_step
                chars = st.present_characters()
                items = st.present_items()
            # 在场人物 → 内轨道节点（青框圆，字取名字首字）；随步数缓慢转
            n = len(chars)
            for i, name in enumerate(chars):
                ang = math.radians(200 + i * (360.0 / max(n, 1)) + step * 10)
                x = cx + 112 * math.cos(ang)
                y = cy + 56 * math.sin(ang)
                self._draw_node(x, y, name[0], CYAN)
            # 首件可见物品 → 外轨道橙节点（稿子里的龙节点位）+ 右下角标
            if items:
                ang = math.radians(45 + step * 10)
                x = cx + 175 * math.cos(ang)
                y = cy + 88 * math.sin(ang)
                self._draw_node(x, y, items[0][0], AMBER)
                tid = cv.create_text(w - 16, h - 23,
                                     text=f"{items[0]} · 可拾取", anchor="e",
                                     font=FONT_MONO, fill=AMBER)
                x0, y0, x1, y1 = cv.bbox(tid)
                cv.create_rectangle(x0 - 8, y0 - 4, x1 + 8, y1 + 4,
                                    fill="#120a04", outline=AMBER, width=1)
                cv.tag_raise(tid)
            # 左上地点标题：地点名 + 英文副标 + 步数/在场人数
            cv.create_text(16, 16, text=loc, anchor="nw",
                           font=("Consolas", 14, "bold"), fill=CYAN)
            cv.create_text(16, 40, text=LOC_EN.get(loc, ""),
                           anchor="nw", font=("Consolas", 9), fill="#9fd8e6")
            cv.create_text(16, 56,
                           text=f"STEP {step} · 在场 {len(chars)} 人",
                           anchor="nw", font=("Consolas", 9), fill=CYAN_DIM)
        except Exception:
            # 画布画失败不影响玩：星图只是展示，静默跳过
            pass

    def _draw_node(self, x, y, label, color):
        """星图节点：深底圆 + 彩色描边 + 一个字。"""
        cv = self.map_canvas
        cv.create_oval(x - 16, y - 16, x + 16, y + 16,
                       fill="#070d18", outline=color, width=1)
        cv.create_text(x, y, text=label, font=("Microsoft YaHei", 13),
                       fill=color)

    def _do(self, label, fn):
        if not self.game or self.busy:
            return
        self.busy = True
        self._set_status(f"{label}…（模型在想）")
        self.root.update()
        try:
            reply, err, note = fn()
        except Exception as e:
            reply, err, note = f"出错了：{e}", 1.0, ""
        self.game.record(label, reply, err, note)
        mark = "✓ 答对" if err == 0.0 else "✗ 答错"
        self._log(f"你：{label}")
        self._log(f"欧米伽：{reply}  [{mark}]" + (f"（{note}）" if note else ""))
        self._set_status("就绪。")
        self._refresh_world()
        self.busy = False

    def _ask_free(self):
        text = self.free_var.get().strip()
        if not text or not self.game:
            return
        self.free_var.set("")
        self._do(f"问：{text}", lambda: self.game.ask_free(text))

    def _auto_start(self, steps=AUTO_STEPS):
        """内核自动玩：每一步由桥接器里的内核按接地分选动作。

        没有桥接器就明说、不启动——固定轮换已经拿掉，不会悄悄轮换。
        手动查看、移动、拾取和对话不受影响。"""
        if not self.game or self.auto_running:
            return
        bridge = ka.find_bridge()
        if bridge is None:
            messagebox.showinfo(
                "内核自动玩",
                "界面旁没有找到桥接器（omega-world-bridge），这一步没法"
                "由内核选，所以自动玩没有启动。\n\n手动查看、移动、拾取"
                "和对话不受影响。")
            self._set_status("自动玩未启动：没有找到桥接器。")
            return
        self.driver = ka.KernelDriver(HERE / "run_kernel", steps=steps,
                                      bridge=bridge)
        try:
            self.driver.start()
        except Exception as e:
            messagebox.showerror("内核自动玩", f"桥接器启动失败：\n{e}")
            return
        self.auto_running = True
        self.auto_left = steps
        self._k_step = 1
        self._k_deadline = time.time() + ka.ACTION_TIMEOUT_SECS
        self.auto_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.auto_var.set(f"内核自动玩：剩 {self.auto_left} 步")
        self.game.last_reply = ""
        self.game.last_err = 0.0
        self.driver.write_observation(self.game.observation(0))
        self._log("内核自动玩开始：每一步由内核按接地分选。")
        self._kernel_tick()

    def _kernel_tick(self):
        """一轮内核自动玩的心跳（after 驱动，不卡界面）：
        等内核给动作 -> 执行 -> 把新状态和接地分交回桥接器 -> 下一步。"""
        if not self.auto_running:
            return
        if self.auto_left <= 0:
            self._kernel_finish()
            return
        if not self.driver.alive():
            self._log("桥接器已退出，自动玩停止。")
            self._kernel_finish()
            return
        step = self._k_step
        action = self.driver.read_action(step)
        if action is None:
            if time.time() > self._k_deadline:
                self._log(f"第 {step} 步：等不到内核的动作，自动玩停止。")
                self._kernel_finish()
                return
            self.root.after(200, self._kernel_tick)
            return
        if self.busy:
            self.root.after(300, self._kernel_tick)
            return
        raw = self.driver.last_raw_action
        label, reply, err, note = self.game.run_kernel_action(action)
        self.game.last_reply = reply
        self.game.last_err = err
        # 先写新状态的观察，再写本步的结果：桥接器下一步读到的永远是新状态。
        self.driver.write_observation(self.game.observation(step))
        self.driver.write_outcome(step, action, reply, err, note)
        self.driver.record_step(step, action, err, reply)
        self.game.record(f"[内核]{label}", reply, err, note)
        mark = "✓ 答对" if err == 0.0 else "✗ 答错"
        extra = f"（内核给了白名单外的动作 {raw}，按 noop 处理）" if raw != action else ""
        self._log(f"内核选了 {action}：{label}{extra}")
        self._log(f"欧米伽：{reply}  [{mark}]" + (f"（{note}）" if note else ""))
        self.auto_left -= 1
        self._k_step += 1
        self._k_deadline = time.time() + ka.ACTION_TIMEOUT_SECS
        self.auto_var.set(f"内核自动玩：剩 {self.auto_left} 步")
        self._refresh_world()
        self.root.after(1200, self._kernel_tick)

    def _kernel_finish(self):
        self.auto_running = False
        if getattr(self, "driver", None) is not None:
            self.driver.stop()
            self.driver = None
        self.auto_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.auto_var.set("")
        self._set_status("就绪。")
        self._log(f"内核自动玩结束：答对 {self.game.correct} / {self.game.total}。")

    def _auto_stop(self):
        self._kernel_finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--auto", type=int, default=0,
                    help="启动后自动玩 N 步（测试用）")
    ap.add_argument("--quit-after-auto", action="store_true")
    args = ap.parse_args()
    root = tk.Tk()
    app = App(root, ckpt=args.ckpt)
    if args.auto:
        def _kick():
            if app.game is not None:
                app._auto_start(steps=args.auto)
            else:
                root.after(500, _kick)
        root.after(500, _kick)
        if args.quit_after_auto:
            def _watch():
                if not app.auto_running and app.game is not None:
                    root.after(500, root.destroy)
                else:
                    root.after(500, _watch)
            root.after(1000, _watch)
    root.mainloop()


if __name__ == "__main__":
    main()

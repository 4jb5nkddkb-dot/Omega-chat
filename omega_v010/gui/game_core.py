#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Omega 小世界游戏逻辑：世界 + 模型 + 接地计分 + 存档（不依赖界面）。

从 omega_world_gui.py 原样抽出：Game 类一字未改，tkinter 外壳和 Qt 外壳
共用这一个逻辑层。表现层（tk / Qt）只调 Game 的方法，不碰内部状态。
存档格式（world_save.json、player_progress.json、gacha_progress.json、
dialog_log.jsonl）都在各自模块里，不在这里改。
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import agent_runtime as ar
import kernel_slot as ks  # 内核槽位兜底：纯读状态代码答，因果交模型
import world_state as ws  # 先于 world_anchor/world_loop 导入：那两个模块在
# 导入时都会把 ~/workspace/omega-chat（旧镜像）插到 sys.path 最前面，
# 后导入 world_state 会读到旧镜像里没有 events/to_dict 的版本。
# HERE 已在 sys.path[0]，先导入就锁定本目录的 world_state。
import world_anchor as wa
import world_loop as wl
import world_persist as wp
import world_self_probe as wsp
from player_progress import PlayerProgress
import gacha as gz  # 抽卡：60 张卡池 + 开包经济（v0.1.4，见 gacha.py）

# 走动轮换表的地点顺序（和旧 tkinter 文件里的 LOCATIONS 一致）。
LOCATIONS = list(ws.LOCATIONS)


class Game:
    """不依赖界面的游戏逻辑：世界 + 模型 + 接地计分 + 存档。"""

    def __init__(self, ckpt, data_dir=None, provider=None):
        """provider：外挂的文本生成提供方（例如 Ollama）。
        给了就用它，不加载 .npz 权重；不给走原来的 NumPy 推理老路，
        行为一字不改。"""
        self.ckpt = str(ckpt) if ckpt is not None else None
        self.provider = provider
        self.data_dir = Path(data_dir) if data_dir is not None else HERE
        if provider is not None:
            self.model, self.tok, self.step, self.arch = (
                None, None, 0, getattr(provider, "kind", "ollama"))
        else:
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
        # 内核槽位兜底开关：游戏问答默认系统模式（纯读状态内核答，
        # 玩家拿到的是对的枚举）；关掉则全走模型。考场不走这里，
        # 考场默认兜底关（exam.run_paper slot_fallback=False），
        # 测模型本身。两边口径都标注，不混分。
        self.slot_fallback = True
        self.last_route = None  # 上一答 route：kernel / model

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
        if self.provider is None:
            # 自带模型训练窗 seq=128：提示超窗时昼夜等状态词落在
            # 训练没见过的位置（2026-12-16 三臂消融实证），截尾
            # 回窗内。外挂提供方不受此限，原样发送。
            full = full[-128:]
        self._last_turn = {"prompt": full, "base_prompt": prompt,
                           "memory_examples": self.memory.examples()}
        if self.provider is not None:
            # 外挂提供方（Ollama）：整段提示原样发过去，system 里的协议
            # 教学由提供方自己带；失败抛异常，外壳接住后 plain 报错。
            return self.provider.generate(full, max_new)
        ids = self.tok.encode(full, add_bos=True)
        try:
            out = self.model.generate_cached(ids, max_new, temperature=0.0)
        except Exception:
            out = self.model.generate(ids, max_new_tokens=max_new,
                                      temperature=0.0)
        return self.tok.decode(out[len(ids):])

    def generate_clean(self, prompt, max_new):
        """考场专用：不拼记忆示例、不拼世界事件，提示原样送模型。
        走当前提供方（Ollama）或 .npz 老路。考的是模型读当前状态
        的本事，不该让上一局的记忆示例和事件混进卷子。"""
        if self.provider is not None:
            return self.provider.generate(prompt, max_new)
        ids = self.tok.encode(prompt, add_bos=True)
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
        # 空白经页上的字也进世界：模型知道有人在这里留过字。
        try:
            import json as _json
            entries = _json.loads(
                (self.data_dir / "scripture_page.json")
                .read_text(encoding="utf-8"))
            lines = [e["line"] for e in entries
                     if isinstance(e, dict) and e.get("line")][-2:]
            if lines:
                ev = (ev + "\n" if ev else "") + "经页留字：" + "；".join(lines)
        except Exception:  # noqa: BLE001 - 经页读不到不挡路
            pass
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

    def _slot_answer(self, text):
        """兜底开且纯读状态问题 -> 内核槽位答（route='kernel'）；
        否则 None 交模型。因果/为什么类 kernel_slot 已路由回模型。"""
        if not self.slot_fallback:
            return None
        route, reply = ks.answer_state(self.state, text)
        return reply if route == "kernel" else None

    def ask(self, qi):
        q = wsp.QUESTIONS[qi]
        cont = self._slot_answer(q)
        if cont is not None:
            self.last_route = "kernel"
            self._last_turn = None  # 没调模型，不贴旧输入进存档
            ok, note = wsp.score(self.state, qi, cont)
            tag = "内核槽位兜底·系统模式"
            return cont, (0.0 if ok else 1.0), (
                f"{note}；{tag}" if note else tag)
        self.last_route = "model"
        cont = self.generate(ws.world_prompt(self.state, q), 32)
        ok, note = wsp.score(self.state, qi, cont)
        if ok:
            self._remember(q, cont)
        return cont, (0.0 if ok else 1.0), self._with_tool_note(note, cont)

    def ask_free(self, text):
        cont = self._slot_answer(text)
        if cont is not None:
            self.last_route = "kernel"
            self._last_turn = None
            return cont, 0.0, "内核槽位兜底·系统模式"
        self.last_route = "model"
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
               "route": self.last_route,
               "mode": ks.mode_label(self.slot_fallback),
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


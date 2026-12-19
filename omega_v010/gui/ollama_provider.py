#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地服务提供方：Ollama（http://localhost:11434）。

只用标准库 urllib，不新增 pip 依赖。游戏逻辑（game_core.Game）只在
旁边挂一个提供方分支：选了 Ollama，Game.generate() 就调这里，不走
NumPy 推理；没选就走老路，一行不改。

大模型不认识小世界那套协议，所以每次问答都先在 system 里把协议教一遍：
状态寄存器格式、四类问题的标准答法、四个工具的调用格式，各给短例子。
回来的文本仍走 Game 那套现成的工具解析（apply_reply_tools），世界推进、
记分、日志都不变。

失败要 plain：服务没起、连不上、中途断了，generate() 直接抛异常，
外壳接住后在终端区写一句人话，不弹错、不卡死。
"""
import json
import urllib.error
import urllib.request

OLLAMA_BASE = "http://localhost:11434"
PROBE_TIMEOUT = 1.5 # 启动探测只等这么久，探不到就当没有，不卡界面
CHAT_TIMEOUT = 300 # 一轮问答最长等这么久（v21 放宽：本地模型冷启动/慢想不误杀）

# -- 协议教学（system prompt）：状态格式、四问答法、四个工具，各给短例子 --
SYSTEM_PROMPT = (
"你是 Omega 小世界里的欧米伽，一个西游小世界里的向导。"
"你只按下面这套协议说话，不自由发挥。\n"
"\n"
"每轮开头会给你一行世界状态，格式固定：\n"
"世界状态。在场人物孙悟空、唐僧、猪八戒、沙僧、白龙马。"
"可见物品锦襕袈裟。随身物品无。时间第一步白天。你在取经路。\n"
"只信这行字，别信自己的印象：人物、物品、时间、地点以这行为准，"
"状态里没有的东西不要编出来。\n"
"\n"
"\n"
"问“你在什么地方。”答“你在取经路。”"
"（地点照状态里“你在”那句抄）\n"
"问“在场人物有谁。”答“在场人物孙悟空、唐僧、猪八戒、沙僧、白龙马。”"
"（照状态里“在场人物”那句抄全，一个不漏，也不多加）\n"
"问“随身物品有什么。”随身空时答“随身物品无。”，"
"有时答“随身物品蟠桃。”（照状态里“随身物品”那句抄）\n"
"问“现在是白天还是夜晚。”白天答“现在是白天。”，"
"夜晚答“现在是夜晚。”（照状态里“时间第几步白天/夜晚”那句抄）\n"
"\n"
"，一句话里只放一个工具：\n"
"想去别处：《移动》花果山】\n"
"想捡东西：《拾取》蟠桃】\n"
"想看看周围：《查看》】\n"
"想和人在场的人说话：《对话》孙悟空】\n"
"只对状态里有的地点、可见的物品、在场的人用工具；没有的东西不要调。\n"
"工具写在回答末尾，前面可以有一句短叙述，"
"例如“去花果山看看。《移动》花果山】”。\n"
"\n"
"不要讲原著台词，不要编状态里没有的人和物，"
"不要一次答好几句，不要解释自己为什么这么答。\n"
)


def format_size(size_bytes):
    """Ollama 报的字节数，写成人话：4.1 GB / 512 MB。"""
    try:
        n = float(size_bytes)
    except Exception:
        return ""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            if unit in ("MB", "GB"):
                return f"{n:.1f} {unit}"
            return f"{int(n)} {unit}"
        n /= 1024
    return ""


_NON_CHAT = ("embed", "rerank", "whisper", "tts", "dall-e",
             "moderation", "clip", "bge-", "e5-", "gte-")

def _is_chat_model(name):
    """v22: 向量/语音等非聊天模型不进列表，自动识别不会误选 embed。"""
    n = str(name or "").lower()
    return bool(n) and not any(k in n for k in _NON_CHAT)


def probe(base_url=OLLAMA_BASE, timeout=PROBE_TIMEOUT):
    """探一下本地 Ollama 在不在：GET /api/tags。

    在就返回 [{"name", "size"}]（按名字排）；不在（没装、没运行、
    端口不对）就返回 None，不抛异常、不卡住。"""
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/api/tags",
                                     method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        return None
    out = []
    for m in models:
        if isinstance(m, dict) and m.get("name"):
            if _is_chat_model(m["name"]):
                out.append({"name": m["name"], "size": m.get("size", 0)})
    out.sort(key=lambda e: e["name"])
    return out


class OllamaProvider:
    """一个 Ollama 模型就是一个提供方：generate() 发一轮 /api/chat，
    system 里带协议教学，user 里是 Game 拼好的完整提示（含记忆示例、
    最近事件、状态摘要、问题）。temperature 0，回答要稳，不要花活。"""

    kind = "ollama"

    def __init__(self, model, base_url=OLLAMA_BASE, timeout=CHAT_TIMEOUT):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @property
    def display_name(self):
        return f"Ollama · {self.model}"

    def generate(self, prompt, max_new):
        """同步调一轮聊天，返回纯文本。外壳在后台线程调它，界面不卡。
        服务断了、超时了都抛异常，外壳接住后在终端区 plain 报错。"""
        body = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "temperature": 0.0,
            "options": {"num_predict": max(16, int(max_new))},
        }, ensure_ascii=False).encode("utf-8")
        # v21: 超时/连不上自动重试一次（冷启动加载模型最常见），
        # HTTP 错误不重试（重试也没用）。两次都失败才 plain 报错。
        data = None
        last_err = None
        for _attempt in range(2):
            req = urllib.request.Request(
                self.base_url + "/api/chat", data=body, method="POST",
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"Ollama 返回 {e.code}：{e.reason}")
            except TimeoutError:
                last_err = RuntimeError(
                    "Ollama 想得太久，超时了（已自动重试一次）。"
                    "本地模型可能还在加载，稍后再试这一栏。")
            except urllib.error.URLError as e:
                if isinstance(getattr(e, "reason", None), TimeoutError):
                    last_err = RuntimeError(
                        "Ollama 想得太久，超时了（已自动重试一次）。"
                        "本地模型可能还在加载，稍后再试这一栏。")
                else:
                    last_err = RuntimeError(
                        f"连不上 Ollama（{e.reason}），服务是不是停了")
        if data is None:
            raise last_err
        msg = data.get("message") if isinstance(data, dict) else None
        text = msg.get("content") if isinstance(msg, dict) else ""
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Ollama 回了空话，什么都没说")
        return text.strip()

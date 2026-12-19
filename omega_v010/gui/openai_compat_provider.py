#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""云端模型提供方：OpenAI 兼容接口（/chat/completions）。

只用标准库 urllib，不新增 pip 依赖。地址、模型名、Key 由界面层
（omega_qt_gui.py 第一页“云端模型”区）收，用户自己填：
地址和模型名存在本机 openai_config.json，Key 单独存在本机
openai_key.txt——Key 绝不进仓库、不进测试、不进成绩
（benchmark_results.json）、不打进任何日志（分工见
omega_qt_gui.py 里 load/save_openai_config、load/save_openai_key
的注释）。

协议教学复用 ollama_provider.SYSTEM_PROMPT：同一套世界协议，
三种提供方（.npz 自带走 NumPy、Ollama 走本地服务、云端走 HTTP）
问的是同一套话，考的也是同一张卷子。

失败要 plain：地址错、网不通、Key 不对、回空话，generate() 直接抛
RuntimeError 人话，外壳接住后在终端区写一句，不弹错、不卡死。
probe() 只返回模型名列表或 None（连不上/鉴权失败都返回 None，
不抛）；界面想给一句准一点的人话，用 probe_reason() 拿原因。
"""
import json
import time
import urllib.error
import urllib.request

from ollama_provider import SYSTEM_PROMPT

DEFAULT_BASE_URL = "https://api.openai.com/v1"
PROBE_TIMEOUT = 5.0  # 云端探测要过网，比本地探测多等一会
CHAT_TIMEOUT = 120  # 一轮问答最长等这么久（云端大模型慢慢想也够了）
# max_tokens 的下限：考场给的 max_new 只有几十（够自带小模型答一句），
# 但云端有先想后说的推理型模型（如 Kimi K 系列），思考本身就要几百上千
# token；额度太小它光想就用完了，content 回空（2026-12-11 真机证据：
# moonshotai/kimi-k3.1-pro 回了空话）。答案本身很短，下限抬到 2048
# 让它想完再说，计分只读 content，不受思考过程影响。
MIN_MAX_TOKENS = 4096
# 限流重试的等待秒数：免费云端接口限流很紧（2026-12-11 真机证据：
# NVIDIA 免费接口考到第 5 题回 429），考场连着发几十个请求必撞。
# 撞上 429/503 就等一会再发，最多重试这么多次；等的时候界面在后台
# 线程里，不卡。测试里会把这个元组改成极小值，不真等。
RETRY_DELAYS = (5, 10, 20, 40)


def _headers(api_key):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    return headers


def _is_timeout(exc):
    """urllib 的超时有两种模样：裸 TimeoutError，或包在 URLError 里
    的 reason。两种都算超时，外壳好给一句准话。"""
    if isinstance(exc, TimeoutError):
        return True
    reason = getattr(exc, "reason", None)
    return isinstance(reason, TimeoutError)


_NON_CHAT = ("embed", "rerank", "whisper", "tts", "dall-e",
             "moderation", "clip", "bge-", "e5-", "gte-")

def _is_chat_model(name):
    """v22: 向量/语音等非聊天模型不进列表，自动识别不会误选 embed。"""
    n = str(name or "").lower()
    return bool(n) and not any(k in n for k in _NON_CHAT)


def probe_reason(base_url=DEFAULT_BASE_URL, api_key=None,
                 timeout=PROBE_TIMEOUT):
    """探一下云端服务在不在、Key 对不对：GET {base}/models。

    返回 (models, reason)：在就 ([{"name", ...}] 按名字排, None)；
    不在就 (None, 原因)，原因只取这几个值：
    "unauthorized"（401/403，Key 不对）、"unreachable"（连不上）、
    "timeout"（超时）、"http <状态码>"、"error"（别的毛病）。
    不抛异常，界面拿原因写人话。"""
    url = (base_url or DEFAULT_BASE_URL).rstrip("/") + "/models"
    req = urllib.request.Request(url, method="GET",
                                 headers=_headers(api_key))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            return None, "unauthorized"
        return None, f"http {e.code}"
    except urllib.error.URLError as e:
        if _is_timeout(e):
            return None, "timeout"
        return None, "unreachable"
    except TimeoutError:
        return None, "timeout"
    except Exception:
        return None, "error"
    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return None, "error"
    out = []
    for m in items:
        if isinstance(m, dict) and m.get("id"):
            if _is_chat_model(m["id"]):
                out.append({"name": m["id"]})
    out.sort(key=lambda e: e["name"])
    return out, None


def probe(base_url=DEFAULT_BASE_URL, api_key=None, timeout=PROBE_TIMEOUT):
    """探一下云端服务：GET {base}/models，带 Authorization: Bearer。

    在就返回 [{"name", ...}]（按名字排）；连不上、鉴权失败、返回的
    不是模型列表，都返回 None，不抛异常、不卡住。"""
    models, _reason = probe_reason(base_url, api_key, timeout)
    return models


class OpenAICompatProvider:
    """一个云端模型就是一个提供方：generate() 发一轮 /chat/completions，
    system 里带协议教学，user 里是 Game 拼好的完整提示（含记忆示例、
    最近事件、状态摘要、问题）。temperature 0，回答要稳，不要花活。"""

    kind = "openai"

    def __init__(self, model, base_url=DEFAULT_BASE_URL, api_key=None,
                 timeout=CHAT_TIMEOUT):
        self.model = model
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    @property
    def display_name(self):
        return f"云端 · {self.model}"

    def generate(self, prompt, max_new):
        """同步调一轮聊天，返回纯文本。外壳在后台线程调它，界面不卡。
        地址错、Key 不对、超时了都抛异常，外壳接住后在终端区 plain 报错。"""
        return self._generate_with_limit(
            prompt, max(MIN_MAX_TOKENS, int(max_new)), allow_expand=True)

    def _generate_with_limit(self, prompt, limit, allow_expand=True):
        body = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": limit,
        }, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=body, method="POST",
            headers=_headers(self.api_key))
        data = None
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                with urllib.request.urlopen(req,
                                            timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    raise RuntimeError(
                        "Key 不对（云端返回 401），检查一下 Key 是不是填错了")
                if e.code == 404:
                    raise RuntimeError(
                        f"这个地址上没有「{self.model}」这个模型名"
                        "（云端返回 404），回第一页核对模型名，"
                        "或清空模型名点“连接”自动识别。")
                if e.code in (429, 503) and attempt < len(RETRY_DELAYS):
                    # 限流/服务忙：等一会再发同一请求。服务给了
                    # Retry-After 就听它的（封顶 60 秒），没给就按
                    # RETRY_DELAYS 递增等。
                    wait = RETRY_DELAYS[attempt]
                    retry_after = e.headers.get("Retry-After") \
                        if e.headers else None
                    try:
                        wait = min(60.0, max(wait, float(retry_after)))
                    except (TypeError, ValueError):
                        pass
                    time.sleep(wait)
                    continue
                if e.code == 429:
                    raise RuntimeError(
                        "云端限流了（429），等一会再试，"
                        "或换个模型")
                raise RuntimeError(f"云端返回 {e.code}：{e.reason}")
            except urllib.error.URLError as e:
                if _is_timeout(e):
                    raise RuntimeError("云端模型一轮想得太久，超时了")
                raise RuntimeError(
                    f"连不上云端模型（{e.reason}），地址对不对、网通不通")
            except TimeoutError:
                raise RuntimeError("云端模型一轮想得太久，超时了")
        choices = data.get("choices") if isinstance(data, dict) else None
        msg = None
        if isinstance(choices, list) and choices:
            first = choices[0]
            msg = first.get("message") if isinstance(first, dict) else None
        text = msg.get("content") if isinstance(msg, dict) else ""
        if not isinstance(text, str) or not text.strip():
            # 推理型模型思考放在 reasoning_content 里；只有思考、
            # 没有正文，说明额度被思考用完了，不是真回空话。
            reasoning = msg.get("reasoning_content") \
                if isinstance(msg, dict) else ""
            if isinstance(reasoning, str) and reasoning.strip():
                if allow_expand and limit < 8192:
                    return self._generate_with_limit(
                        prompt, 8192, allow_expand=False)
                raise RuntimeError(
                    "云端模型只想了没说话（思考把额度用完了），"
                    "再试一次或换个模型")
            raise RuntimeError("云端模型回了空话，什么都没说")
        return text.strip()

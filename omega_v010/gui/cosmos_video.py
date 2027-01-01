#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cosmos3-Nano 云端出视频通道（v34 进正式版）。

契约（build.nvidia.com/nvidia/cosmos3-nano 模型卡/API 参考，2026-12-30 核）：
  POST https://ai.api.nvidia.com/v1/cosmos/nvidia/cosmos3-nano
  Authorization: Bearer <游戏里已存的云端 Key>（只在本机读，不进日志）
  请求体必须带 model_mode="text2video" 与非空 prompt，
  模式外字段会被拒，所以只发这两个 + resolution/num_frames/fps
  （num_frames 默认 1，不写只出一帧）。
  成功返回 JSON，b64_video 是 base64 编码的 MP4 字节，严格解码落盘。
  返回的 MP4 视频轨可能是 VP9，多数播放器/游戏内嵌播放不认，
  落盘后用 ffmpeg 转成 H.264 yuv420p + faststart 再交界面播放；
  本来就是 H.264 就原样保留。转码失败明说，不交打不开的文件冒充成功。

之前走不通的原因：游戏视频页只走本地模板渲染（video_maker.py），
云端模型只接了 /chat/completions 问答，选了 cosmos3-nano 也从没
按 text2video 形状发过请求。
"""
import base64
import binascii
import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINT = "https://ai.api.nvidia.com/v1/cosmos/nvidia/cosmos3-nano"
DEFAULT_RESOLUTION = "480_16_9"  # 快；要清晰改 720_16_9
TIMEOUT = 600  # 生成慢，给足；超时原样报

# 提示词示例（与实测请求形状一致：非空 prompt 一句，
# 写清主体+地点+动作+镜头；英文更稳，中文也能发）。
PROMPT_EXAMPLES = [
    "孙悟空在花果山瀑布前练功，金箍棒舞动，镜头缓慢推近，水墨风格",
    "A monkey king practicing staff forms before a waterfall on "
    "Flower Fruit Mountain, ink-wash style, slow camera push-in",
    "唐僧师徒在取经路上西行，夕阳，镜头横移跟拍，水墨风格",
    "观音在南海莲台上讲经，海浪轻涌，镜头固定，水墨风格",
]


class CosmosVideoError(Exception):
    """通道失败：原样给界面显示，含接口错误原文。"""


def build_request(prompt, resolution=DEFAULT_RESOLUTION):
    prompt = (prompt or "").strip()
    if not prompt:
        raise CosmosVideoError("提示词不能为空。")
    return {"model_mode": "text2video", "prompt": prompt,
            "resolution": resolution, "num_frames": 121, "fps": 24}


def decode_b64_video(payload):
    """从返回 JSON 里严格解码 b64_video，缺失/坏了明说。"""
    if not isinstance(payload, dict):
        raise CosmosVideoError(f"接口返回不是 JSON 对象：{str(payload)[:200]}")
    b64 = payload.get("b64_video")
    if not b64:
        err = payload.get("error") or payload
        raise CosmosVideoError(f"接口没返回 b64_video：{str(err)[:500]}")
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise CosmosVideoError(f"b64_video 解码失败：{e}")
    if not raw:
        raise CosmosVideoError("b64_video 解码后为空。")
    return raw


def probe_codec(path):
    """ffprobe 看视频轨编码，拿不到返回 ''。"""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,width,height",
             "-show_entries", "format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30)
        data = json.loads(out.stdout or "{}")
        stream = (data.get("streams") or [{}])[0]
        return {"codec": stream.get("codec_name", ""),
                "width": stream.get("width"),
                "height": stream.get("height"),
                "duration": float((data.get("format") or {})
                                  .get("duration") or 0)}
    except Exception:
        return {"codec": "", "width": None, "height": None, "duration": 0}


def ensure_playable(path, ffmpeg=None):
    if ffmpeg is None:
        # 包内 ffmpeg 优先（系统那份可能库冲突一跑就死）
        from video_maker import find_ffmpeg
        ffmpeg = find_ffmpeg() or "ffmpeg"
    """VP9 等非 H.264 轨转 H.264 yuv420p；已是 H.264 原样返回。

    返回 (最终路径, probe 信息)。转码失败抛错，不留半成品。"""
    path = Path(path)
    info = probe_codec(path)
    if info["codec"] == "h264":
        return path, info
    out = path.with_name(path.stem + "_h264.mp4")
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(path),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "veryfast", "-c:a", "aac",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        raise CosmosVideoError(
            f"VP9 转 H.264 失败（ffmpeg 退出码 {proc.returncode}）："
            f"{(proc.stderr or '')[-500:]}")
    info2 = probe_codec(out)
    if info2["codec"] != "h264":
        raise CosmosVideoError(f"转码后编码仍是 {info2['codec']}，不交。")
    return out, info2


def generate(prompt, api_key, out_path, resolution=DEFAULT_RESOLUTION,
             endpoint=ENDPOINT, timeout=TIMEOUT):
    """真实请求出一段视频，返回 (可播路径, probe 信息)。

    api_key 只进 Authorization 头，不写日志、不进异常信息。"""
    if not (api_key or "").strip():
        raise CosmosVideoError(
            "没有可用的云端 Key：先在游戏里连上云端模型再出视频。")
    body = json.dumps(build_request(prompt, resolution)).encode("utf-8")
    req = urllib.request.Request(
        endpoint, data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Accept": "application/json",
                 "Authorization": f"Bearer {api_key.strip()}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:800]
        raise CosmosVideoError(f"接口拒绝（HTTP {e.code}）：{detail}")
    except Exception as e:  # 超时/断网原样报
        raise CosmosVideoError(f"请求没走通：{type(e).__name__}: {e}")
    raw = decode_b64_video(payload)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    return ensure_playable(out_path)

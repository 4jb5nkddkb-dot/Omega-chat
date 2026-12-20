#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""程序合成水墨环境乐（无版权风险：全部音色/旋律由本脚本生成）。

设计（A 方向，用户 2026-12-20 选定「旋律明显」）：箫吹成句的
主旋律（乐句+呼吸，五声音阶音级序列）+ 古琴拨弦疏伴奏（句首
轻点缀、低音散音托底）+ 环境底噪（粉噪风声），FFT 卷积合成
混响。整轨在环形缓冲上作曲（音符尾巴绕回开头），循环无缝。
三纪变调：
  青阳（过去·补地，青绿） D宫，清亮，乐句稍快；
  红阳（现在·补人，朱红） G宫低一截，稍暖；
  白阳（未来·补天，素白） A羽，乐句放慢、混响长。
音量克制：峰值约 -13 dBFS，环境乐不抢戏。

输出 gui/assets/music_{qingyang,hongyang,baiyang}.ogg
（Vorbis，96 秒循环）。需要 ffmpeg 编码 ogg；没有 ffmpeg 时
退回写 .wav（music.py 两种都认）。
运行：python3 make_music.py
"""
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 32000
DUR = 96.0
N = int(SR * DUR)
HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "gui" / "assets"

# 五声音阶半音（宫调式 宫商角徵羽 / 羽调式 羽宫商角徵）
GONG = [0, 2, 4, 7, 9]
YU = [0, 3, 5, 7, 10]

ERAS = {
    # 文件名: (根音Hz, 音阶, 种子, 音符间隔s范围, 谐波衰减指数,
    #          箫间隔s, 泛音概率, 混响秒, 底噪增益, 拨弦增益)
    "qingyang": (293.66, GONG, 20261220, (2.0, 3.4), 1.2, 26.0, 0.18,
                 2.2, 0.012, 0.16),
    "hongyang": (196.00, GONG, 20261221, (2.6, 4.2), 1.7, 20.0, 0.10,
                 2.8, 0.016, 0.17),
    "baiyang": (220.00, YU, 20261222, (3.6, 6.0), 1.0, 24.0, 0.35,
                4.0, 0.008, 0.14),
}


def add_circular(buf, sig, start):
    """把 sig 加到环形缓冲 buf（立体声）start 处，尾巴绕回开头。"""
    idx = (start + np.arange(len(sig))) % N
    np.add.at(buf, idx, sig)


def pluck(freq, seconds, bright, rng):
    """古琴式拨弦：谐波加法合成，高次谐波衰减更快，带指甲瞬态。"""
    t = np.arange(int(SR * seconds)) / SR
    sig = np.zeros_like(t)
    for k in range(1, 9):
        amp = 1.0 / (k ** bright)
        tau = seconds / (2.2 + 0.9 * k)          # 高次谐波先消失
        # 轻微非谐性（弦的刚性），别太电子
        f = freq * k * (1.0 + 0.0004 * k * k)
        sig += amp * np.exp(-t / tau) * np.sin(2 * np.pi * f * t
                                               + rng.uniform(0, 0.3))
    # 指甲触弦的短噪声
    click = rng.standard_normal(int(SR * 0.012)) * np.exp(
        -np.arange(int(SR * 0.012)) / (SR * 0.003))
    sig[:len(click)] += 0.25 * click
    # 起音 3ms 淡入防爆音
    fade = int(SR * 0.003)
    sig[:fade] *= np.linspace(0, 1, fade)
    return sig


def harmonic_tone(freq, seconds):
    """泛音：纯正弦高次谐波，极慢衰减，像琴上轻点。"""
    t = np.arange(int(SR * seconds)) / SR
    env = np.exp(-t / (seconds / 2.5)) * (1 - np.exp(-t / 0.01))
    return env * (np.sin(2 * np.pi * freq * t)
                  + 0.3 * np.sin(2 * np.pi * freq * 2 * t))


def xiao_tone(freq, seconds, rng):
    """箫式长音：正弦基音+弱二次谐波+气声，慢起慢收，尾段颤音。"""
    t = np.arange(int(SR * seconds)) / SR
    vib = 1.0 + 0.003 * np.sin(2 * np.pi * 5.0 * t) * np.clip(
        (t - 1.0) / 2.0, 0, 1)
    phase = 2 * np.pi * freq * np.cumsum(vib) / SR
    tone = np.sin(phase) + 0.18 * np.sin(2 * phase)
    # 气声：带通噪声（FFT 塑形，中心约 2.5kHz）
    noise = rng.standard_normal(len(t))
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(len(t), 1 / SR)
    band = np.exp(-((freqs - 2500) / 900) ** 2)
    breath = np.fft.irfft(spec * band, len(t))
    breath /= (np.max(np.abs(breath)) + 1e-9)
    env = (1 - np.exp(-t / 0.9)) * np.exp(
        -np.clip(t - seconds * 0.55, 0, None) / (seconds * 0.22))
    return env * (tone + 0.10 * breath)


def pink_bed(rng, gain):
    """环境底噪：粉噪低通 + 极慢呼吸 LFO（风过松林）。环形无缝。"""
    out = np.zeros((N, 2))
    freqs = np.fft.rfftfreq(N, 1 / SR)
    shape = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    shape *= np.exp(-freqs / 700.0)              # 只留低频风声
    shape[0] = 0
    t = np.arange(N) / SR
    for ch in range(2):
        spec = (rng.standard_normal(len(freqs))
                + 1j * rng.standard_normal(len(freqs))) * shape
        sig = np.fft.irfft(spec, N)
        sig /= (np.max(np.abs(sig)) + 1e-9)
        lfo = 0.65 + 0.35 * np.sin(2 * np.pi * t / 37.0 + ch * 1.7)
        out[:, ch] = gain * sig * lfo
    return out


def reverb(buf, seconds, rng):
    """合成混响：指数衰减噪声脉冲响应，FFT 环形卷积（无缝循环）。"""
    ir_len = int(SR * seconds)
    t = np.arange(ir_len) / SR
    wet = np.zeros_like(buf)
    for ch in range(2):
        ir = rng.standard_normal(ir_len) * np.exp(-t / (seconds / 3.2))
        # 混响尾巴压暗：频域倾斜
        spec = np.fft.rfft(ir, N)
        freqs = np.fft.rfftfreq(N, 1 / SR)
        spec *= np.exp(-freqs / 2600.0)
        conv = np.fft.irfft(np.fft.rfft(buf[:, ch]) * spec, N)
        wet[:, ch] = conv
    wet /= (np.max(np.abs(wet)) + 1e-9)
    peak = np.max(np.abs(buf)) + 1e-9
    return buf + wet * peak * 0.35


# A 方向乐句库：音级偏移序列（相对中音区 mid，None=休止呼吸）
PHRASES = [
    [0, 1, 2, 1, 0, -1, 0, None, 2, 1, 0, -1, 0],
    [2, 3, 2, 1, 2, None, 1, 0, -1, 0, None],
    [0, -1, 0, 1, 2, 2, 1, 0, None, -1, 0],
    [3, 2, 1, 2, 0, 1, -1, 0, None, 0],
    [-1, 0, 1, 0, -1, -2, -1, 0, None, 1, 0],
    [2, 1, 0, 1, 2, 3, 2, 1, None, 0, -1, 0],
]
# 每纪单音时长（秒）：青阳稍快、白阳放慢
NOTE_DUR = {"qingyang": 1.10, "hongyang": 1.20, "baiyang": 1.45}


def compose(name, cfg):
    root, scale, seed, gap, bright, xiao_every, harm_p, rev_s, \
        bed_gain, pluck_gain = cfg
    rng = np.random.default_rng(seed)
    buf = pink_bed(rng, bed_gain * 0.85)
    # 音高池：根音上下两个八度的五声音阶
    degrees = [root * 2 ** ((s + 12 * o) / 12)
               for o in (-1, 0, 1) for s in scale]
    mid = len(degrees) // 2
    nd = NOTE_DUR[name]
    # 箫主旋律成句：乐句轮换（种子决定顺序与移调），句间呼吸；
    # 拨弦只在句首/偶尔同音轻点缀，低音散音托底句首。
    order = list(rng.permutation(len(PHRASES)))
    pos, pi = 0.8, 0
    while pos < DUR - 4:
        notes = PHRASES[order[pi % len(order)]]
        shift = int(rng.choice([0, 0, 0, 1, -1])) if pi else 0
        first = True
        for n in notes:
            if n is not None:
                deg = int(np.clip(mid + n + shift, 2, len(degrees) - 3))
                sig = xiao_tone(degrees[deg], nd * 1.9, rng)
                pan = rng.uniform(0.45, 0.55)
                add_circular(buf, np.column_stack(
                    [sig * (1 - pan), sig * pan]) * 0.16 * 2,
                    int(pos * SR))
                # 拨弦同音低八度轻点缀（句首必点，其余偶尔）
                if first or rng.random() < 0.30:
                    low = pluck(degrees[deg] / 2, 4.0, bright, rng)
                    add_circular(buf, np.column_stack([low, low])
                                 * 0.07, int(pos * SR))
                # 泛音偶尔洒在句尾音上（白阳多些）
                if rng.random() < harm_p * 0.5:
                    harm = harmonic_tone(
                        degrees[deg] * rng.choice([2, 3]), 5.0)
                    add_circular(buf, np.column_stack([harm, harm])
                                 * pluck_gain * 0.18, int(pos * SR))
                first = False
            pos += nd * rng.uniform(0.96, 1.05)
        # 低音散音托底下一句句首
        low = pluck(root / 2, 7.0, bright + 0.4, rng)
        add_circular(buf, np.column_stack([low, low]) * 0.09,
                     int(pos * SR))
        pos += rng.uniform(0.5, 0.9)          # 呼吸
        pi += 1
    buf = reverb(buf, rev_s, rng)
    # 克制音量：峰值 -13 dBFS
    buf *= 0.22 / (np.max(np.abs(buf)) + 1e-9)
    return buf


def write_track(name, buf):
    ASSETS.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(buf, -1, 1)
    wav_path = ASSETS / f"music_{name}.wav"
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((pcm * 32767).astype("<i2").tobytes())
    ogg_path = ASSETS / f"music_{name}.ogg"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path),
             "-c:a", "libvorbis", "-q:a", "4", str(ogg_path)],
            check=True, timeout=120)
        wav_path.unlink()
        return ogg_path
    except Exception:
        return wav_path          # 没 ffmpeg 就留 wav，music.py 都认


def main():
    for name, cfg in ERAS.items():
        buf = compose(name, cfg)
        path = write_track(name, buf)
        rms = float(np.sqrt(np.mean(buf ** 2)))
        print(f"{path.name}: {path.stat().st_size/1024:.0f} KB, "
              f"peak {np.max(np.abs(buf)):.3f}, rms {rms:.4f}")


if __name__ == "__main__":
    main()

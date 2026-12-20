#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""水墨环境乐播放（程序合成，见 packaging/make_music.py，无版权风险）。

三纪三轨：青阳 D宫清亮 / 红阳 G宫稍暖 / 白阳 A羽空灵，
96 秒无缝循环，音量克制。首页/主线常驻播放，走到哪一纪
放哪一纪的调，换纪淡入淡出。静音开关持久化到
save_dir/music_state.json。

播放走 QtMultimedia（QMediaPlayer 循环）；QtMultimedia 不在
（旧包/精简环境）时退到 paplay 循环子进程；都没有就静默，
绝不因音乐崩游戏。环境变量 OMEGA_NO_MUSIC=1 彻底关（测试用）。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK_FILES = {
    "青阳": "music_qingyang",
    "红阳": "music_hongyang",
    "白阳": "music_baiyang",
}
VOLUME = 0.55          # QAudioOutput 音量（轨本身峰值已压到 -13dB）


def find_track(era):
    """找某纪的音乐文件：gui/assets、打包后的 assets/、exe 旁。"""
    stem = TRACK_FILES.get(era)
    if not stem:
        return None
    roots = [HERE / "assets", HERE, HERE.parent / "assets"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots += [Path(meipass) / "assets", Path(meipass)]
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        roots += [exe_dir / "assets", exe_dir / "_internal" / "assets",
                  exe_dir]
    for root in roots:
        for ext in (".ogg", ".wav"):
            p = root / (stem + ext)
            if p.is_file():
                return p
    return None


class MusicPlayer:
    """环境乐播放器：play_era(纪名) / set_muted(bool) / stop()。"""

    def __init__(self, save_dir=None):
        self.save_dir = Path(save_dir) if save_dir else HERE
        self.muted = self._load_muted()
        self.era = None
        self._player = None
        self._audio = None
        self._fade_timer = None
        self._proc = None            # paplay 退路子进程
        self._disabled = bool(os.environ.get("OMEGA_NO_MUSIC"))

    # ---- 静音持久化 ----
    def _state_path(self):
        return self.save_dir / "music_state.json"

    def _load_muted(self):
        try:
            d = json.loads(self._state_path().read_text(encoding="utf-8"))
            return bool(d.get("muted", False))
        except Exception:
            return False

    def set_muted(self, muted):
        self.muted = bool(muted)
        try:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            self._state_path().write_text(
                json.dumps({"muted": self.muted}), encoding="utf-8")
        except Exception:
            pass
        if self.muted:
            self._halt()
        elif self.era:
            era, self.era = self.era, None
            self.play_era(era)
        return self.muted

    # ---- 播放 ----
    def play_era(self, era):
        """放某纪的调；同纪重复调用是空操作，换纪淡入淡出。"""
        if self._disabled or era not in TRACK_FILES or era == self.era:
            if era in TRACK_FILES:
                self.era = era
            return
        self.era = era
        if self.muted:
            return
        path = find_track(era)
        if path is None:
            return
        if self._qt_ready():
            self._qt_switch(path)
        else:
            self._proc_switch(path)

    def stop(self):
        self._halt()
        self.era = None

    def _halt(self):
        try:
            if self._fade_timer is not None:
                self._fade_timer.stop()
            if self._player is not None:
                self._player.stop()
        except Exception:
            pass
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None

    # ---- QtMultimedia 主路 ----
    def _qt_ready(self):
        if self._player is not None:
            return True
        try:
            from PySide6.QtCore import QTimer
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
            self._audio = QAudioOutput()
            self._audio.setVolume(VOLUME)
            self._player = QMediaPlayer()
            self._player.setAudioOutput(self._audio)
            self._player.setLoops(QMediaPlayer.Loops.Infinite)
            self._fade_timer = QTimer()
            self._fade_timer.setInterval(50)
            self._fade_timer.timeout.connect(self._fade_tick)
            self._fade_target = VOLUME
            self._pending = None
            return True
        except Exception:
            self._player = None
            return False

    def _qt_switch(self, path):
        from PySide6.QtCore import QUrl
        try:
            if self._player.playbackState().name == "PlayingState":
                # 先淡出，到底再换轨淡入（见 _fade_tick）
                self._pending = QUrl.fromLocalFile(str(path))
                self._fade_target = 0.0
                self._fade_timer.start()
            else:
                self._player.setSource(QUrl.fromLocalFile(str(path)))
                self._audio.setVolume(0.0)
                self._player.play()
                self._fade_target = VOLUME
                self._fade_timer.start()
        except Exception:
            pass

    def _fade_tick(self):
        try:
            vol = self._audio.volume()
            step = 0.04
            if vol < self._fade_target:
                self._audio.setVolume(min(self._fade_target, vol + step))
            elif vol > self._fade_target:
                self._audio.setVolume(max(self._fade_target, vol - step))
            if abs(self._audio.volume() - self._fade_target) < 1e-6:
                if self._pending is not None:
                    self._player.setSource(self._pending)
                    self._pending = None
                    self._player.play()
                    self._fade_target = VOLUME
                else:
                    self._fade_timer.stop()
        except Exception:
            self._fade_timer.stop()

    # ---- paplay 退路（Linux 无 QtMultimedia 时）----
    def _proc_switch(self, path):
        self._halt()
        paplay = shutil.which("paplay")
        if not paplay:
            return
        try:
            # paplay 无循环参数，靠 shell 循环；静音/换纪时 terminate
            self._proc = subprocess.Popen(
                ["sh", "-c",
                 f'while :; do "{paplay}" --volume=20000 "{path}"; done'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            self._proc = None

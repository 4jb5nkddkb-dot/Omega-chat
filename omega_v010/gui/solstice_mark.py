#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""冬至刻度：小世界第一个真实节气刻度（v15）。

2026 年冬至时刻 2026-12-21 20:50 UTC（15:50 EST）。
干支经计算核对：丙午年 庚子月 己巳日（农历冬月十三）。
时钟与规则由确定性代码掌握；模型只读状态作答，不改规则。
经页落行只在时刻当下（冬至后一小时内打开经页）发生，只落一次；
错过窗口不补记冒充当下记录。
"""
from datetime import datetime, timedelta, timezone

SOLSTICE_UTC = datetime(2026, 12, 21, 20, 50, tzinfo=timezone.utc)
GANZHI = "丙午年庚子月己巳日"
MARK_LINE = "冬至到了。丙午年庚子月己巳日。夜最长的一天，阳气从这里回头。"
INSCRIBE_WINDOW = timedelta(hours=1)


def _utc(now=None):
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def is_solstice_day(now=None):
    """真实时钟是否落在冬至日（UTC 12 月 21 日）。"""
    n = _utc(now)
    return (n.year, n.month, n.day) == (2026, 12, 21)


def state_segment(now=None):
    """世界状态里的节气段；非冬至日为空串，不改变原摘要格式。"""
    if is_solstice_day(now):
        return f"节气冬至。{GANZHI}。"
    return ""


def real_day_night(now=None):
    """真实时钟昼夜（EST 7-19 点为白天），与冬至刻度共用同一时间源。"""
    est = _utc(now) - timedelta(hours=5)
    return "白天" if 7 <= est.hour < 19 else "夜晚"


def maybe_inscribe(save_dir, now=None):
    """到刻落一行经页记录，只落一次。返回状态字符串：
    inscribed（刚落行）/ already（已有）/ early（未到刻）/ missed（错过窗口，不补记）。
    """
    import exam as ex
    n = _utc(now)
    entries = ex.load_scripture(save_dir)
    if any(MARK_LINE in (e.get("line") or "") for e in entries):
        return "already"
    if n < SOLSTICE_UTC:
        return "early"
    if n > SOLSTICE_UTC + INSCRIBE_WINDOW:
        return "missed"
    stamp = (n - timedelta(hours=5)).strftime("%Y-%m-%d %H:%M")
    ex.append_scripture(save_dir, MARK_LINE, when=stamp, actor="小世界")
    return "inscribed"

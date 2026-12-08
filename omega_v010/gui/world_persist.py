"""世界存档 v2：世界状态 + 自我状态并排落盘（world_anchor 设想的存档 v2）。

文件 world_save.json（与 player_progress.json、gacha_progress.json 同目录）：
  {"version": 1, "world": WorldState.to_dict(), "self": SelfState.to_dict()}

原子写（tmp + os.replace，写一半断电也不会留坏文件）；读不到、坏了、
字段不合法，都当新局（返回 None），绝不抛错、不崩界面。
v0.1.7 的旧存档（player_progress.json、gacha_progress.json、dialog_log.jsonl）
是另外的文件，不动它们。
"""

import json
import os
from pathlib import Path

import world_anchor as wa
import world_state as ws

SAVE_NAME = "world_save.json"


def save_game(data_dir, state, self_state):
    """把世界 + 自我状态落盘。data_dir 是存档目录（默认与界面同目录）。"""
    path = Path(data_dir) / SAVE_NAME
    tmp = str(path) + ".tmp"
    payload = {"version": 1,
               "world": state.to_dict(),
               "self": self_state.to_dict()}
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp, path)


def load_game(data_dir):
    """读存档，返回 (WorldState, SelfState)。

    没有存档文件、文件坏了、不是 dict，一律返回 (None, None)，
    调用方用全新 S0 世界。世界坏了但自我能读时，世界回 S0、自我保留。
    """
    try:
        data = json.loads((Path(data_dir) / SAVE_NAME).read_text(
            encoding="utf-8"))
    except Exception:
        return None, None
    if not isinstance(data, dict):
        return None, None
    try:
        state = ws.WorldState.from_dict(data.get("world") or {})
    except Exception:
        state = None
    try:
        me = wa.SelfState.from_dict(data.get("self") or {})
    except Exception:
        me = None
    if state is None and me is None:
        return None, None
    return state, me

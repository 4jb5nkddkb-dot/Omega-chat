#!/usr/bin/env python3
"""Shared-file sync: src/omega_chat/ is the source, omega_v010/gui/ the copy.

The game ships flat (gui/), the package lives in src/omega_chat/. These three
modules exist in both places and must stay byte-identical. Edit the src copy,
then run this script to refresh the gui copy. `--check` only verifies.
"""
import filecmp
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED = ["dual_transformer_numpy.py", "agent_runtime.py", "world_state.py"]


def main() -> int:
    check = "--check" in sys.argv
    bad = []
    for name in SHARED:
        src = ROOT / "src" / "omega_chat" / name
        dst = ROOT / "omega_v010" / "gui" / name
        if filecmp.cmp(src, dst, shallow=False):
            print(f"ok      {name}")
        elif check:
            bad.append(name)
            print(f"DIFF    {name} (src/omega_chat vs omega_v010/gui)")
        else:
            shutil.copyfile(src, dst)
            print(f"synced  {name} -> omega_v010/gui/")
    if bad:
        print("run: python3 tools/sync_shared.py")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

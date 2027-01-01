# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Omega small-world GUI (Windows, onedir).

Build on windows-latest via .github/workflows/build-windows.yml.
Entry: omega_v010/gui/omega_qt_gui.py (PySide6 Qt shell, ink-wash theme;
the old tkinter omega_world_gui.py stays in the repo until the Qt build
is verified on the Dell, but it is no longer the entry).
Model bundling is conditional: set OMEGA_BUNDLE_MODEL=1 and place the
.npz next to this spec (as generalist2_s5100.npz) before running
PyInstaller; otherwise the bundle ships without a model and the GUI
opens its file picker on first run.
The Rust bridge (omega-world-bridge.exe) is built by cargo first and
bundled beside the exe; kernel_autoplay finds it next to the GUI.
Cover art (datas): the formal 600x800 ink cover and the 630x500 itch
landscape go to the onedir root; find_cover_image()/find_cover_wide()
in the Qt shell look there when frozen. gui/assets/ files are local
dev-only (untracked) and are added only when present.
"""
import os
from pathlib import Path

HERE = Path(SPECPATH)
GUI = HERE.parent / "gui"
import sys as _sys
BRIDGE = HERE.parent / "target" / "release" / (
    "omega-world-bridge.exe" if _sys.platform.startswith("win")
    else "omega-world-bridge")
MODEL = HERE / os.environ.get("OMEGA_MODEL_FILE", "generalist2_s5100.npz")
BUNDLE_MODEL = os.environ.get("OMEGA_BUNDLE_MODEL") == "1"
if BUNDLE_MODEL and not MODEL.is_file():
    raise SystemExit(f"OMEGA_BUNDLE_MODEL=1 but model file missing: {MODEL}")
# ffmpeg (bundled on all platforms per user decision 2026-12-27): CI
# downloads a pinned, sha256-verified static build (GPLv3) to
# omega_v010/packaging/ffmpeg[.exe] before running PyInstaller;
# OMEGA_FFMPEG_EXE overrides the filename, OMEGA_REQUIRE_FFMPEG=1 makes
# a missing binary/NOTICE a hard build failure (no silent no-video pack).
# video_maker.find_ffmpeg() looks beside the frozen exe, so the binary
# must land in the onedir root (binaries do that).
FFMPEG = HERE / os.environ.get(
    "OMEGA_FFMPEG_EXE",
    "ffmpeg.exe" if _sys.platform.startswith("win") else "ffmpeg")
FFMPEG_NOTICE = HERE / "ffmpeg-NOTICE.txt"
if os.environ.get("OMEGA_REQUIRE_FFMPEG") == "1":
    if not FFMPEG.is_file():
        raise SystemExit(f"OMEGA_REQUIRE_FFMPEG=1 but ffmpeg missing: {FFMPEG}")
    if not FFMPEG_NOTICE.is_file():
        raise SystemExit(f"ffmpeg present but GPL NOTICE missing: {FFMPEG_NOTICE}")

datas = [(str(GUI / "omega.toml"), "."),
         # v23 本地 agent 入口源码随包（本机调用，见 agent_entry.py 头注释）
         (str(GUI / "agent_entry.py"), "."),
         # v26 MCP 座位源码随包（本机 agent 标准工具接口，见 mcp_seat.py 头注释）
         (str(GUI / "mcp_seat.py"), "."),
         # v27 炼丹炉源码随包（第3关；也可单独复制出去跑）
         (str(GUI / "liandanlu.py"), ".")]
# 水墨封面：正式 600x800（视觉锚）+ itch 横版（地图淡底）进 onedir 根；
# gui/assets 是本地未追踪的底子图，有才带。
for _cover in ("omega_cover_600x800.png", "omega_cover_itch_630x500.png"):
    if (HERE / _cover).is_file():
        datas.append((str(HERE / _cover), "."))
for _asset in ("cover_ink_600x800.png", "cover_ink_wide.png"):
    if (GUI / "assets" / _asset).is_file():
        datas.append((str(GUI / "assets" / _asset), "assets"))
# 水墨环境乐（程序合成三纪变调，music.py 播放）：随包进 assets/
# 炼丹炉内置样例料（论语节选，维基文库公版）：随包进 assets/
if (GUI / "assets" / "sample_liao.txt").is_file():
    datas.append((str(GUI / "assets" / "sample_liao.txt"), "assets"))
for _track in ("music_qingyang.ogg", "music_hongyang.ogg",
               "music_baiyang.ogg", "music_qingyang.wav",
               "music_hongyang.wav", "music_baiyang.wav"):
    if (GUI / "assets" / _track).is_file():
        datas.append((str(GUI / "assets" / _track), "assets"))
# 考场题库（2026-12-08）：卷子 paper-v1-24 的 24 道题；打进安装包的
# data/ 里，find_exam_bank() 在 exe 目录和 _internal 下都找得到。
# 游戏里找不到题库文件时，考场页只显示一句提示，不崩。
for _bank in ("exam_bank.jsonl", "exam_bank_v2.jsonl", "exam_bank_v3.jsonl"):
    BANK = HERE.parent / "data" / _bank
    if not BANK.is_file():
        raise SystemExit(f"exam bank missing (critical piece): {BANK}")
    datas.append((str(BANK), "data"))
# 课程（omega-learning-track，2026-12-01）：三课教学线打进安装包；
# 仓库布局里它在仓库根目录，不在 omega_v010 里，所以只在
# 文件夹存在时才带——CI 检出里没有它时不报错。游戏里找不到课程
# 文件夹时，课程页签只显示一句提示，不崩。
TRACK = HERE.parents[1] / "learning-track"
if TRACK.is_dir():
    datas.append((str(TRACK), "learning-track"))
# NOTICE only ships when the ffmpeg binary itself ships (no orphan notice).
if FFMPEG.is_file() and FFMPEG_NOTICE.is_file():
    datas.append((str(FFMPEG_NOTICE), "."))
binaries = []
try:
    from PyInstaller.utils.hooks import collect_dynamic_libs
    binaries += collect_dynamic_libs("omega_cognitive_kernel_python")
except Exception:
    pass  # source tree without kernel installed: guard degrades gracefully
if os.environ.get("OMEGA_REQUIRE_BRIDGE") == "1" and not BRIDGE.is_file():
    raise SystemExit(f"OMEGA_REQUIRE_BRIDGE=1 but bridge missing: {BRIDGE}")
if BRIDGE.is_file():
    binaries.append((str(BRIDGE), "."))
if FFMPEG.is_file():
    binaries.append((str(FFMPEG), "."))
if BUNDLE_MODEL and MODEL.is_file():
    datas.append((str(MODEL), "."))

a = Analysis(
    [str(GUI / "omega_qt_gui.py")],
    pathex=[str(GUI)],
    binaries=binaries,
    datas=datas,
    # PIL is imported inside video_maker functions (deferred imports);
    # list it explicitly so the frozen bundle always carries it.
    # PySide6 is picked up by PyInstaller's own hook (Qt plugins incl.);
    # CI installs PySide6-Essentials before this step.
    # omega_cognitive_kernel_python is a native (Rust) extension imported
    # via try/except in kernel_exam_guard; PyInstaller misses try-imports,
    # so list it (and its native submodule) explicitly. v21: kernel ships
    # inside the bundle; players must not need pip.
    hiddenimports=["PIL", "PIL.Image", "PIL.ImageDraw", "PIL.ImageFont",
                   "PIL.ImageEnhance",
                   "omega_cognitive_kernel_python",
                   "omega_cognitive_kernel_python.omega_cognitive_kernel_python",
                   "agent_entry", "mcp_seat", "liandanlu", "music", "act1", "reasoning_level", "level8", "cosmos_video", "PySide6.QtMultimedia"],
    hookspath=[],
    runtime_hooks=[],
    # v29 Ubuntu 死包根因 (2026-12-29 实机双击无反应): CI 环境的
    # setuptools 被 PyInstaller 收进包, 其 pkg_resources runtime hook
    # 在启动时 import jaraco.context -> backports (未收集) 直接崩,
    # console=False 下双击静默无窗口。游戏代码不用 pkg_resources/
    # setuptools, 明确排除, 杜绝 rthook 注入。三平台同规矩。
    excludes=["pkg_resources", "setuptools", "_distutils_hack"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OmegaWorld",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="OmegaWorld",
)

# -*- mode: python ; coding: utf-8 -*-
# 炼丹炉 v1.0 PyInstaller 打包（Win/Mac/Ubuntu 通用，在目标系统上运行）
import os
ROOT = os.path.abspath(os.path.dirname(SPEC)) if 'SPEC' in globals() else os.getcwd()

a = Analysis(
    [os.path.join(ROOT, 'liandanlu_app.py')],
    pathex=[ROOT],
    binaries=[],
    datas=[(os.path.join(ROOT, 'samples'), 'samples')],
    hiddenimports=['liandanlu_core'],
    hookspath=[], hooksconfig={}, runtime_hooks=[],
    excludes=['tkinter', 'matplotlib', 'scipy', 'pandas',
              'PySide6.QtQml', 'PySide6.QtQuick', 'PySide6.QtQuickWidgets',
              'PySide6.QtPdf', 'PySide6.QtPdfWidgets', 'PySide6.QtNetwork',
              'PySide6.QtSvg', 'PySide6.QtSvgWidgets', 'PySide6.QtOpenGL',
              'PySide6.QtOpenGLWidgets', 'PySide6.QtMultimedia',
              'PySide6.QtWebEngineCore', 'PySide6.QtWebEngineWidgets',
              'PySide6.Qt3DCore', 'PySide6.QtCharts', 'PySide6.QtSql',
              'PySide6.QtTest', 'PySide6.QtDesigner', 'PySide6.QtHelp'],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name='Liandanlu',
    debug=False, bootloader_ignore_signals=False, strip=False, upx=False,
    console=False,  # 双击开窗口；--selftest 输出在终端运行时可见（Linux/Mac）
    disable_windowed_traceback=False,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='Liandanlu')

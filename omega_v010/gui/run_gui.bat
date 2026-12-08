@echo off
chcp 65001 >nul
REM Omega World — Qt 外壳（PySide6，水墨）。需要先装 PySide6：
REM   pip install PySide6-Essentials
REM 旧 tkinter 界面（omega_world_gui.py）还在，Qt 版在 Dell 上验过之前先别删。
python omega_qt_gui.py
if errorlevel 1 (
  echo.
  echo 启动失败：如果是 "No module named 'PySide6'"，先执行 pip install PySide6-Essentials
)
pause

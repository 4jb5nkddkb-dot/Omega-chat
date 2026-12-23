@echo off
rem 炼丹炉 v1.0 打包（Windows，在 Windows 上运行）
cd /d %~dp0
py -m pip install --upgrade pyinstaller PySide6 numpy
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
py -m PyInstaller --noconfirm liandanlu.spec
echo 包在 dist\Liandanlu\ ，双击 Liandanlu.exe 启动

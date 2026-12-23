# 炼丹炉 Liandanlu v1.0

普通人训练模型太专业？咱们给你造了个炉子。

把文字拖进来——日记、小说、歌词、聊天记录、古籍——选火候，点火。几分钟后，你得到一个只属于你的小模型（丹），学会了你文字的用词和句式味道。

- 双击打开，不用装 Python、不用显卡、不用联网，文字不出你的电脑
- 内置三份样本：论语、唐诗三百首、英文日记（Pepys），没材料也能先炼
- 炉子自动备料、去重、留一成验证集（不参与训练，专看有没有真学会）
- 进度条 + loss 曲线实时看；开炉前 / 出丹后样例对照
- 出丹导出：`dan.npz`（模型）+ `danfang.md/json`（丹方：料统计、loss 曲线、样例）
- 分享图 PNG：一张图带曲线和样例，发出去报喜

老实话：它学的是味道，不是知识。语义会胡说，格式和腔调是真的像。料越集中、越干净，味道越像。

这炉子是游戏《Omega World》第 3 关的真家伙——游戏里训练模型过关，炉子就是那台机器。

## 用法

1. 备料：拖 `.txt` 文件进窗口，或粘贴文字，或点内置样本
2. 选火候：小火 800 步（几分钟）/ 中火 1500 步 / 大火 2500 步，点「点火开炉」
3. 出丹后试吃、导出丹 + 丹方、导出分享图

## 从源码跑

```bash
pip install PySide6 numpy
python3 liandanlu_app.py
python3 liandanlu_app.py --selftest   # 无界面炼一小炉验证
```

命令行版（纯 numpy）：`python3 liandanlu_core.py --text 你的文字.txt --fire small`

## 打包

- Ubuntu / macOS：`bash build_unix.sh` → `dist/Liandanlu/`
- Windows：双击或运行 `build_windows.bat` → `dist\Liandanlu\Liandanlu.exe`
- PyInstaller 不能跨系统打包，三个平台各在自己系统上打（或用 CI 三平台流水线）

## 样本来源（公版）

- 论语：维基文库《論語》转录
- 唐诗三百首：Project Gutenberg #52323（清·孙洙编）
- 英文日记：Samuel Pepys Diary 1660，Project Gutenberg #4125

## 版本

- v1.0.0（2026-12-22）：基线产品。PySide6 GUI、三样本、三火候、loss 曲线、导出丹/丹方/分享图、PyInstaller 打包。

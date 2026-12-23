# Omega-chat（全能线 · 本地小模型考场与防呆护栏）

> **炼丹炉 v1.0**（普通人在自己电脑上训小模型，Win/Mac/Ubuntu 三平台包，免费）：
> [Gumroad](https://howlwind56411.gumroad.com/l/liandanlu) · [itch.io](https://4jb5nkddkb-dot.itch.io/liandanlu)
> **Omega World** 游戏：[Gumroad](https://howlwind56411.gumroad.com/l/omega-world) · [itch.io](https://4jb5nkddkb-dot.itch.io/omega-world)
> X：[@JIA71363](https://x.com/JIA71363)

Omega 是能住进小世界的本地小模型——纯 NumPy 双头 Transformer（通才路线，广而不专）当脑子、Rust 认知内核（[omega-cognitive-kernel](https://github.com/4jb5nkddkb-dot/omega-cognitive-kernel)，PyPI `>=3.2.1`）当认知与防呆护栏、《西游记》小世界当体检考场；离线运行、不联网、不订阅；Windows 双击即玩；语料为《西游记》《儒林外史》《幼学琼林》（公版）及维基百科简介（CC BY-SA 4.0）。

## 考场体检与 Omega 内核 v3.2.1 护栏对照（快速演示）

在本地（普通笔记本 + Ollama `qwen2.5:1.5b` 或其他小模型）即可直观对比**“裸模型”**与**“模型 + Omega 内核”**在幻觉防护、工具调用与多步因果上的差距：

1. **安装内核绑定与运行测试**

   ```bash
   pip install -U "omega-cognitive-kernel>=3.2.1"
   python3 tests/exam_v2_test.py
   python3 tests/kernel_exam_guard_test.py
   ```

2. **启动界面同卷三方 PK**
   - 在考场页面选择 `paper-v2`（30 道题：Q0-Q3 基线 + Q4 多步因果 + Q5 工具调用 + Q6 防编，含单字段变体复测）。
   - 先点 **`开始测评（模型）`** 测裸模型基线；再点 **`开始测评（模型 + Omega 内核）`** 启用 `ClosedLoopSession` 前置事实安检（违规时拦截并闭环重答 1 次，全程写入 `AuditLog`）。
   - 也可直接点 **`一键四方同考`**（v0.1.8+）：后台并发跑完「本地 Ollama / 模型 + Omega 内核 / 云端大模型 / 我自己的 `.npz` 模型」，并在下方一次亮出四方 + 人类成绩对照。

3. **人机对照展示模板**

   ```text
   人机对照（卷子 paper-v2）：
     裸模型 Ollama·qwen2.5:1.5b · YYYY-MM-DD HH:MM：总分 9/30，Q0 1/3、Q1 3/3、Q2 3/3、Q3 0/3、Q4 1/6、Q5 1/6、Q6 0/6，变体失效 2 道
     模型 + Omega 内核 Ollama·qwen2.5:1.5b · YYYY-MM-DD HH:MM：总分 XX/30，...｜拦截 N 次，救回 M 道，审计 K 条
     人 · YYYY-MM-DD HH:MM：总分 XX/30，...
   ```

## 现在的状态（2026-12-23）

- 炼丹炉 v1.0 三平台包已上架（链接见顶部），源码在 `liandanlu/`。
- Omega World 游戏 v27（暗夜星图 + MCP 座位 + 炼丹炉第 3 关），商店页见顶部。
- 85M 门控双头模型训到 chunk 31（s424500b），产品模型 s394500。
- 0.5B 双门控线（486M，BPE 32768）第 5 块在 Modal 上跑（s45000→s55000）。
- 训练侧不设验收门禁，只训模型；治理侧（授权、审计）原样不动。

## 布局

- `generalist/`：全能线训练管线——训练器、通用词表（4622）、语料、
  设计稿与盘点、常识域出处。
- `omega_v010/`：v0.1.0 小世界闭环——Rust 桥接器（内核↔世界）、
  Python sidecar（世界＋模型）、一键运行脚本、demo 报告、考场与内核护栏（`gui/kernel_exam_guard.py`）。
- `src/omega_chat/`：方法库——dual 模型（NumPy 实现）、治理层
  （ToolGate/MemoryGate）、精简内核、世界状态。
- `tests/`、`tools/`：治理与世界测试、考场与内核护栏测试、工具数据生成。
- `data/Xiyouji.txt`：经典域语料（公版）。

## 混合配比（采样权重）

经典 25 / 代码 20 / 对话 20 / 常识 15 / 推理 10 / 世界 10。
常识域：中文维基百科条目导言（CC BY-SA 4.0，见
`generalist/generalist_corpus/knowledge_provenance.md`）＋
《幼学琼林》（Project Gutenberg #52269，公有领域）；
两者均按冻结的 4622 词表整句过滤，含词表外字的句子整句丢弃。

## 训练方式

300 步一块，每块存自己的产品，下一块用 `--init` 只取参数热启动
（优化器与学习率曲线全新）；被重启杀掉时用 `--resume` 从 25 步断点
续跑。产品是 195 MB 的 `.npz`，不进仓库，只留在工作台。

## 旧线

2026-10-30 已全部作废：旧权重已从磁盘物理删除，仓库里的旧权重
分片也在这次重建中删除；git 历史里的 blob 保留，不重写历史。
工作台是 live 运行时，仓库是快照记录；训练器里的绝对路径指向工作台。

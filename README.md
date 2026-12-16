# 学习状态分析 Agent

一个面向个人工位的本地实验项目。打开浏览器摄像头或上传短视频，查看在岗比例、头部姿态、闭眼和表情分布。程序先计算窗口统计，再让本地 Qwen3 生成状态解释与建议。看板提供时间轴、历史问答和 Markdown 日报。

推荐先用合成数据体验，再决定是否启用摄像头。只处理本人或经明确同意的视频。表情与姿态是观察信号，不能证明真实情绪、专注程度或学习成效。请勿将结果用于考核、惩罚或医疗判断。
## 🎬 项目演示

一分钟了解学习状态分析 Agent 的核心功能。

https://github.com/user-attachments/assets/efe5cfb0-e17e-4c2b-a1f3-6a8e2fd68286

> 演示包含实时视觉识别、本地LLM融合推理、
> 学习状态看板、个性化日报及历史 RAG 问答。
> 视频使用授权素材，历史记录为合成演示数据。

## 快速开始

下载仓库 ZIP 并解压，或用 Git 克隆仓库。以下命令均在包含 `pyproject.toml` 的项目根目录运行。推荐 64 位 Python 3.12。首次安装需要联网，模型和依赖建议至少预留 10 GB 空间。实测平台为 Apple Silicon macOS，Windows 和 Linux 入口尚需在对应设备验证。

### 1. 创建环境并安装

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
```

使用已有 conda 环境时激活该环境后执行 `python -m pip install -e .` 即可。请保留整个源码目录，运行时需读取其中的配置、网页和 SQL。

### 2. 下载模型

```bash
# macOS / Linux，或已激活环境的 Windows
python scripts/download_models.py --all
```

Windows 未激活虚拟环境时运行 `.\.venv\Scripts\python.exe scripts\download_models.py --all`。下载内容包括 YuNet、MediaPipe Face Landmarker、HSEmotion、BGE 中文嵌入模型和 Qwen3-1.7B。脚本校验三份视觉文件的 SHA-256。BGE 使用当前用户的 Hugging Face 缓存。Qwen 存放在 `models/Qwen/Qwen3-1.7B/`。

已有 Qwen 权重时只运行 `python scripts/download_models.py --embedding` 下载视觉模型并缓存 BGE，再设置 `QWEN_MODEL_PATH` 指向完整权重目录。可选 8B 的下载和切换方法见[部署说明](docs/DEPLOY.md)。

### 3. 一键启动

|系统|启动方式|
|---|---|
|macOS|双击 `start.command` 或运行 `bash run.sh`|
|Linux|运行 `bash run.sh`|
|Windows|双击 `start.cmd` 或运行 `.\run.ps1`|
|已激活任意环境|运行 `python scripts/launch.py`|

启动器先检查依赖、配置、权重分片和缓存，再启动单进程服务与定时日报。看到 Uvicorn 已启动后打开 [实时分析](http://127.0.0.1:8000/live) 或 [学习看板](http://127.0.0.1:8000/)。终端保持开启，按 Ctrl+C 停止。默认仅允许本机连接，运行时默认启用 Hugging Face 离线模式。首次触发分析才加载大模型，CPU 上可能需要较长时间。

仅检查环境可运行 `python scripts/launch.py doctor`。端口被占用可运行 `python scripts/launch.py serve --port 8010`。如遇下载超时、模型缺失或浏览器权限问题，请查看[故障排除](docs/DEPLOY.md#故障排除)。

## 不开摄像头试用

用已激活环境的 Python 依次执行下面两条命令。Windows 未激活时将 python 换成 `.\.venv\Scripts\python.exe`。

```bash
python scripts/seed_demo.py --days 4 --reset
python scripts/launch.py demo
```

打开看板，选择昨天，查看时间轴、点击生成日报，再问“昨天在岗多久？有没有类似的疲劳时段？”。演示数据包含当天完整模拟日程，可能包含当前时刻之后的窗口。演示使用 `data/demo/`，重置仅清除演示库和演示索引，默认不启动定时任务。体验后停止服务，用普通启动方式切回自己的数据库。不要在演示实例写入正式数据。

## 实际使用

- **实时**　点击开启摄像头，允许浏览器使用相机。默认每秒取一帧、60 秒一个窗口，首窗触发分析。随后按变化与周期触发，未触发的窗口只记录证据。关闭连接时尚未完成的实时窗口不保存。
- **上传**　每个视频最多 500 MiB、4 小时、约 4K 像素。最多两个并行任务。原视频临时文件在任务结束时删除，服务异常退出后应检查 uploads 目录。网页默认按当前时间减片长定位，若与已有窗口重叠，使用 CLI 指定真实起点。
- **日报**　服务默认在配置时区 21:00 为当前实例生成当天报告。需要保持服务运行。当天继续写入新记录会让旧报告失效，可在看板重新生成。看板与日报复用统计函数。
- **指标**　在岗时长按在岗比例加权。在岗达标窗口时长累加在岗比例达到阈值的整窗，可能大于在岗时长。状态时长仅统计已分析窗口。闭眼均值按已结束的连续闭眼段统计。
- **隐私**　摄像头帧发往所连接的服务，默认服务在本机。SQLite 保存证据、模型结果、问题和工具运行记录。Chroma 保存事件摘要和日报文本。数据默认不加密，请妥善管理本机文件权限。

```bash
python scripts/launch.py analyze --source path/to/video.mp4 --start-time 2026-12-01T09:00:00
python scripts/launch.py analyze --source 0 --max-seconds 120 --no-llm
python scripts/launch.py chat "昨天我在岗多久？"
python scripts/launch.py report --date yesterday
python scripts/launch.py --help
```

## 工作流程

```text
文件 / 摄像头 / RTSP / WebSocket
  → 人脸检测和对齐 → 地标、EAR、头姿、单帧表情 → 窗口证据 → SQLite
  → 触发判定 → 长离岗规则或 LangGraph 分析
  → 统计 + 个人基线 + 历史检索 → Qwen3 → 校验、重试或降级
  → 状态和事件 → 历史问答 / 日报
```

默认模型为 Qwen3-1.7B。分析工具由程序按序调用，问答用模型生成 ToolPlan，程序限制可执行的查询。检索用 BGE 与 Chroma，按学习者与截止时间筛选事件，再回查 SQLite。图中有 18 个业务节点和含入口的 5 处条件路由。详见[提示词与输出结构](docs/PROMPTS.md)。

项目面向单人单工位，每个 Web 实例只服务一个配置的学习者。多人同时入镜可能选错脸。模型可能误判，无法解析或校验不通过时会重试一次，再回退到 uncertain 或模板日报。字段检查仍不能证明自然语言解释正确。

## 测试与评测

```bash
python -m pip install -e ".[tests]"
python -m pytest -o addopts='' -q
python -m pyflakes src scripts tests
# 先创建上述演示数据，再用本地模型逐类抽样
python scripts/eval.py --samples 3
```

单元测试不需要真实模型。离线评测只把视觉证据复制到临时库，隔离伪标签，不写回预测，不启用 RAG。输出位于 `data/demo/eval_report.json`。报告分开列出规则和模型窗口，区分首轮 JSON 对象、最终字段路径匹配和状态一致率。伪标签由合成配置产生，不能作为真实场景准确率。实测范围与局限见[验证记录](docs/VALIDATION.md)。

## 许可

源码使用 [MIT](LICENSE)。仓库不附带模型权重、视频和个人数据。第三方代码、权重及其训练数据各有独立条款，下载、使用或分发前请阅读[模型来源](docs/DEPLOY.md#模型来源)。请勿将整个本地工作目录连同数据和模型直接上传。

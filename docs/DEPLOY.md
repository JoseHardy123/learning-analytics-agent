# 从源码部署

请先按 [README](../README.md) 安装环境。本项目使用源码目录中的网页、配置和模型，推荐以可编辑形式安装。不要将单个 wheel 移走后单独启动。前端无需 Node 构建。建议 64 位 Python 3.12、16 GB 内存起步，实际需求取决于权重、设备和上下文。

## 启动入口

|命令|作用|
|---|---|
|`python scripts/launch.py`|检查环境，启动 HTTP、WebSocket 与默认定时任务|
|`python scripts/launch.py doctor`|验证导入、检查必要文件与权重分片头、检查 BGE 缓存标志。不会运行真实推理|
|`python scripts/launch.py serve --no-schedule`|只启动 Web 服务|
|`python scripts/launch.py demo`|使用 data/demo 下的演示库并关闭定时任务|
|`python scripts/launch.py --config configs/me.local.yaml serve`|指定 YAML，参数放在子命令前|
|`python scripts/launch.py schedule --once --date yesterday`|立即生成昨天的报告|

macOS 和 Linux 的 run.sh、Windows 的 run.ps1 优先使用 LEARNING_AGENT_PYTHON 指定的解释器，其次寻找项目 .venv，最后使用 PATH 中的 Python。Windows 双击 start.cmd 会优先寻找项目 .venv。若使用其他 Python，请确认安装与启动指向同一解释器。用 `python -c "import sys; print(sys.executable)"` 查看路径。macOS 下载 ZIP 后若没有可执行位，可直接运行 `bash run.sh`。

### 模型来源

|组件|存放位置与上游|
|---|---|
|Qwen3|[1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) 或 [8B](https://huggingface.co/Qwen/Qwen3-8B)，放入 models/Qwen/Qwen3-1.7B 或对应目录|
|句向量|[BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)，默认 Hugging Face 本地缓存|
|检测器|[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)，models/yunet/face_detection_yunet_2023mar.onnx|
|关键点|[MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)，models/mediapipe/face_landmarker.task|
|表情|[HSEmotion](https://github.com/HSE-asavchenko/face-emotion-recognition)，models/expression/enet_b0_8_best_afew.onnx|
|可选|[InsightFace](https://github.com/deepinsight/insightface)，额外选项 --buffalo 下载 SCRFD 与 ArcFace。使用前检查权重用途限制，ArcFace 未接入自动身份切换|

下载脚本 `--all` 默认不下载 buffalo。detector 设为 auto 时，已存在的 SCRFD 优先于 YuNet。需要固定选择时，在本地 YAML 指定 detector。更换 Qwen 时必须使用兼容 Transformers 聊天模板的完整 safetensors 模型目录，含 tokenizer、配置及全部分片。没有 GGUF、Ollama 或远程 API 后端。

```bash
python scripts/download_models.py --qwen 8B
# macOS / Linux
export QWEN_MODEL_PATH=models/Qwen/Qwen3-8B
bash run.sh
```

PowerShell 使用 `$env:QWEN_MODEL_PATH="models/Qwen/Qwen3-8B"` 后运行 `.\run.ps1`。8B 未实测，启动前自行确认内存。首次下载与后续启动应由同一用户使用同一缓存目录，离线机器需要同时搬运 BGE 缓存，或在 llm.embedding_model 中指定完整本地 BGE 目录。更换嵌入模型时同时切换 memory.collection，并重新索引。真实模型加载失败会明确记录日志并停用语义检索，不会混入测试哈希向量。

## 配置与数据

复制 configs/default.yaml 到 configs/me.local.yaml，修改副本，避免公开个人路径和标识。可通过 LEARNING_AGENT_CONFIG 指定副本。配置中的相对数据路径、视觉权重和 Qwen 目录按项目根目录解析。

- LEARNING_AGENT_DEVICE 可设为 auto、cuda、mps 或 cpu。auto 优先 CUDA，其次 MPS，最后 CPU。CPU 默认把 fp16 提升为 fp32。
- LEARNING_AGENT_STUDENT_ID 设置当前实例的唯一学习者。命令行可用 --student 选择记录。网页传入其他 ID 会被拒绝。不同使用者应采用独立的数据目录、端口和密码。
- LEARNING_AGENT_DB 仅覆盖 SQLite 路径，另行设置 memory.chroma_path 以隔离向量目录。演示模式固定使用 data/demo，不复用正式库。不要把该目录重定向至正式数据。
- app.timezone 控制定时调度，窗口使用本机本地时间。将操作系统与调度时区配置一致。文件默认按处理时间倒推，重放旧视频请传不带时区偏移的本地 --start-time。服务与独立 schedule 进程不要重复启动。
- 日报查询使用 GET /api/report，生成使用 POST /api/report?date=yesterday。空数据不会生成记录。GET /api/health 可查看是否正常及当前学习者的窗口数。
- WebSocket 使用 /ws/live，发 start 控制消息后发送 JPEG 二进制帧。默认网页每秒一帧。手动调整帧率影响小动作覆盖，低采样率下短暂闭眼可能漏报。

### 旧版本升级

停止服务，先备份整个 data 和本地配置。代码不会自动清空旧版数据，也不会尝试恢复已被覆盖的身份或修改错误的历史标签。旧版种子库可能含重叠的一小时窗口。建议为新版配置新的 SQLite 与 Chroma 路径，原库留作只读复核。重新导入原始视频时指定正确起点。

新事件标识包括学习者、起始时间和事件类型，同日内只有相邻同状态窗口才合并。新历史检索只召回结束时间不晚于查询截止点的事件，SQLite 再核对学生和摘要。旧向量缺少 end_ts 时不会参与事件召回。仅对已核实的历史库运行 `python scripts/launch.py reindex --days 30` 以更新事件元数据。该命令不修正旧标签，也不删除历史数据。

### 访问边界

默认监听 127.0.0.1，本机同一系统上的进程可以访问。可选设置 LEARNING_AGENT_PASSWORD 后使用 HTTP Basic，用户名为 agent，密码从进程环境读取。启动器不自动加载 .env。非回环监听需要密码。请勿通过明文 HTTP 传输口令、视频或个人记录。需要跨设备使用时配置 HTTPS 和同源 WebSocket，反向代理示例见 [nginx](../deploy/nginx.conf.example)。不要把本服务直接暴露到公网。共享密码不提供多租户授权。

后台任务和近期结果缓存只存在进程内，运行单个服务进程。视觉锁与推理锁只约束当前进程。上传使用临时随机文件名，解码失败或任务结束会清理原视频。意外退出可能遗留文件，请停服后检查上传目录。需要备份时先停服，一起保存 SQLite、WAL 文件和 Chroma 目录。日志、问答、向量摘要及学习记录可能含敏感信息，按实际需要设置访问与保留策略。

## 故障排除

|现象|检查方法|
|---|---|
|安装超时或提示找不到 PyYAML 等包|检查 Python 版本、包索引及网络，使用 `python -m pip install --timeout 120 --retries 5 -e .`。请勿关闭证书验证|
|缺少 cv2、libGL 或相机支持|确认使用同一虚拟环境。Linux 需安装对应系统图形库，Ubuntu 常用 libgl1 与 libglib2.0-0。避免在同一环境混装多个 OpenCV 发行包|
|视觉模型校验失败|核对上游来源与网络，确认下载到二进制权重后使用 `python scripts/download_models.py --force` 重新下载默认视觉文件|
|BGE 缓存缺失|确认下载时没有设置离线模式，激活对应环境后运行 `python scripts/download_models.py --embedding`|
|无权重或分片缺失|检查路径及符号链接，确认该目录下有 config.json、tokenizer_config.json、tokenizer 文件和全部 safetensors 分片|
|相机黑屏或无法连接|使用 localhost、127.0.0.1 或可信 HTTPS 地址，授权浏览器相机。检查代理的 Host 和 WebSocket Upgrade 头|
|上传失败或时间冲突|确认文件可完整解码，使用服务支持的格式，重叠时改用命令行指定实际录制时间|
|分析排队、内存不足或返回模板|查看终端日志，减少并行任务，检查模型目录和设备配置，必要时用 1.7B。检查成功不保证推理显存充足|
|服务能打开但没有当天报告|检查所选日期、演示模式、计划时间以及当天是否有新窗口。新记录会使已缓存的日报失效|

## 发布前

运行 `python scripts/package.py` 生成仅含代码的 ZIP，不要附加 --with-models。提交 Git 前人工核查待提交文件，确保不存在个人视频、数据库、令牌、本机路径或权重。工作流 .github/workflows/test.yml 在推送和拉取请求时安装依赖并运行无模型测试，不会下载学习模型。不要将此工作流视为 GPU、摄像头或生产安全认证。

# Learning State Analysis Agent

English | [中文](README_CN.md)

A local-first experimental project for a single study workstation. Open your browser camera or upload a short video to see presence ratio, head pose, eye closure, and expression distribution. The program computes window statistics first, then has a local Qwen3 model produce state explanations and suggestions. The dashboard offers a timeline, history Q&A, and Markdown daily reports.

We recommend trying synthetic data first, and only then deciding whether to enable the camera. Only process video of yourself or video you have explicit consent to use. Expressions and pose are observational signals; they cannot prove real emotions, focus, or learning outcomes. Do not use the results for assessment, punishment, or medical judgement.

## 🎬 Demo

A one-minute tour of the core features of the Learning State Analysis Agent.

https://github.com/user-attachments/assets/efe5cfb0-e17e-4c2b-a1f3-6a8e2fd68286

> The demo covers live visual recognition, local LLM fusion reasoning,
> the learning dashboard, personalized daily reports, and history RAG Q&A.
> The video uses licensed footage; history records are synthetic demo data.

## Quick start

Download the repository ZIP and extract it, or clone with Git. Run all commands below from the project root that contains `pyproject.toml`. 64-bit Python 3.12 is recommended. The first install needs network access; reserve at least 10 GB of disk space for models and dependencies. The tested platform is Apple Silicon macOS; the Windows and Linux entry points have not yet been verified on those devices.

### 1. Create an environment and install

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

With an existing conda environment, activate it and run `python -m pip install -e .`. Keep the whole source tree: the runtime reads the configuration, web assets, and SQL files from it.

### 2. Download models

```bash
# macOS / Linux, or Windows with the environment activated
python scripts/download_models.py --all
```

On Windows without an activated environment, run `.\.venv\Scripts\python.exe scripts\download_models.py --all`. This downloads YuNet, the MediaPipe Face Landmarker, HSEmotion, the BGE Chinese embedding model, and Qwen3-1.7B. The script verifies the SHA-256 of the three vision files. BGE uses the current user's Hugging Face cache. Qwen is stored under `models/Qwen/Qwen3-1.7B/`.

If you already have Qwen weights, run `python scripts/download_models.py --embedding` to download the vision models and cache BGE, then set `QWEN_MODEL_PATH` to the full weight directory. See [deployment notes](docs/DEPLOY.md) for downloading and switching to the optional 8B model.

### 3. Launch

| Platform | How to start |
|---|---|
| macOS | double-click `start.command` or run `bash run.sh` |
| Linux | run `bash run.sh` |
| Windows | double-click `start.cmd` or run `.\run.ps1` |
| Any activated environment | run `python scripts/launch.py` |

The launcher first checks dependencies, configuration, weight shards, and caches, then starts the single-process service and the scheduled daily report. Once Uvicorn is running, open [Live analysis](http://127.0.0.1:8000/live) or the [Dashboard](http://127.0.0.1:8000/). Keep the terminal open; press Ctrl+C to stop. By default only local connections are allowed, and Hugging Face offline mode is enabled at runtime. The large model is loaded only when the first analysis is triggered; on CPU this may take a while.

If macOS clears the executable bit after you download the ZIP, run `bash run.sh` directly instead of double-clicking.

To check the environment only, run `python scripts/launch.py doctor`. If the port is taken, run `python scripts/launch.py serve --port 8010`. For download timeouts, missing models, or browser permission problems, see the troubleshooting section (`故障排除`) in [deployment notes](docs/DEPLOY.md).

## Try it without a camera

Run the following two commands with the Python of an activated environment. On Windows without an activated environment, replace `python` with `.\.venv\Scripts\python.exe`.

```bash
python scripts/seed_demo.py --days 4 --reset
python scripts/launch.py demo
```

Open the dashboard, choose yesterday, look at the timeline, click to generate a daily report, then ask "昨天在岗多久？有没有类似的疲劳时段？" ("How long was I present yesterday? Were there similar fatigue periods?"). The demo data contains a complete simulated schedule for the day, so it may include windows later than the current time. The demo uses `data/demo/`; resetting clears only the demo database and demo index, and the scheduler is not started by default. When you are done, stop the service and switch back to your own database with the normal launch command. Do not write real data into the demo instance.

## Using it

- **Live** Click to start the camera and allow the browser to use it. By default one frame per second, 60-second windows, and the first window triggers an analysis. Later analyses are triggered by state changes and by a periodic fallback; untriggered windows only record evidence. A live window that is still open when the connection closes is not saved.
- **Upload** Each video is limited to 500 MiB, 4 hours, and about 4K pixels (3840×2160). At most two jobs run in parallel. Temporary copies of uploaded videos are deleted when the job ends; after an abnormal shutdown, check the uploads directory. The web page maps a video to "current time minus duration" by default; if it overlaps an existing window, use the CLI to specify the real start time.
- **Daily report** By default the service generates the current instance's report at 21:00 in the configured timezone. The service must stay running. New records written later in the day invalidate an older report; regenerate it from the dashboard. The dashboard and the report share the same statistics functions.
- **Metrics** Presence minutes are weighted by the presence ratio. Effective study minutes sum the full window length for windows whose presence ratio reaches the threshold, so they may be larger than presence minutes. State minutes count analysed windows only. Mean eye closure is computed over completed continuous-closure runs.
- **Privacy** Camera frames are sent to the connected service, which is local by default. SQLite stores evidence, model results, questions, and tool-run records. Chroma stores event summaries and report text. Data is not encrypted by default; manage local file permissions accordingly.

```bash
python scripts/launch.py analyze --source path/to/video.mp4 --start-time 2026-12-01T09:00:00
python scripts/launch.py analyze --source 0 --max-seconds 120 --no-llm
python scripts/launch.py chat "昨天我在岗多久？"
python scripts/launch.py report --date yesterday
python scripts/launch.py --help
```

## How it works

```text
file / camera / RTSP / WebSocket
  → face detection and alignment → landmarks, EAR, head pose, per-frame expression → window evidence → SQLite
  → trigger decision → long-absence rule or LangGraph analysis
  → statistics + personal baseline + history retrieval → Qwen3 → validation, retry, or fallback
  → state and events → history Q&A / daily report
```

The default model is Qwen3-1.7B. The analysis tools are called in a fixed order by the program; for Q&A the model produces a ToolPlan and the program restricts which queries may run. Retrieval uses BGE and Chroma, filters events by learner and cutoff time, then looks up SQLite. The graph has 18 business nodes and 5 conditional routes including the entry. See [prompts and output schema](docs/PROMPTS.md) for details.

The project targets a single person at a single workstation; each web instance serves one configured learner. Multiple people in frame may be matched to the wrong face. The model can misjudge; when output cannot be parsed or fails validation it retries once, then falls back to `uncertain` or a template report. Field checks still cannot prove that the natural-language explanation is correct.

## Tests and evaluation

```bash
python -m pip install -e ".[tests]"
python -m pytest -o addopts='' -q
python -m pyflakes src scripts tests
# Create the demo data above first, then sample each class with the local model
python scripts/eval.py --samples 3
```

Unit tests need no real model weights. The offline evaluation copies visual evidence into a temporary database, isolates the pseudo-labels, writes no predictions back, and disables RAG. Output is written to `data/demo/eval_report.json`. The report lists rule-decided and model-decided windows separately, and distinguishes the first-round JSON object, final field-path matching, and state agreement. Pseudo-labels come from the synthetic schedule and are not real-world accuracy. See the [validation record](docs/VALIDATION.md) for scope and limitations.

## License

The source code is [MIT](LICENSE). The repository ships no model weights, videos, or personal data. Third-party code, weights, and their training data have their own terms; read [model sources](docs/DEPLOY.md) before downloading, using, or redistributing them. Do not upload a whole local working directory together with data and models.

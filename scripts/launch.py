"""Portable source-checkout entry point, no automatic network writes."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


def preflight(config):
    missing = []
    pc = config.perception
    llm = config.resolve_path(config.llm.model_path)
    files = [config.resolve_path(pc.mediapipe_task), ROOT / "web/live.html",
             ROOT / "web/index.html", llm / "config.json", llm / "tokenizer_config.json"]
    if pc.expression_backend == "hsemotion":
        files.append(config.resolve_path(pc.expression_onnx))
    elif pc.expression_backend != "stub":
        raise ValueError("expression_backend 只支持 hsemotion 或 stub")
    scrfd, yunet = map(config.resolve_path, (pc.detector_onnx, pc.yunet_onnx))
    files.append(scrfd if pc.detector == "scrfd" or (pc.detector == "auto" and scrfd.exists()) else yunet)
    if pc.detector == "auto" and scrfd.exists():
        print("检测到 SCRFD，自动选择该权重。如需 YuNet 请设置 perception.detector=yunet。")
    if not (llm / "tokenizer.json").is_file():
        files += [llm / "vocab.json", llm / "merges.txt"]
    index = llm / "model.safetensors.index.json"
    if index.exists():
        shards = set(json.loads(index.read_text(encoding="utf8"))["weight_map"].values())
        if not shards:
            raise ValueError("模型索引为空")
        files.extend(llm / name for name in shards)
    else:
        files.append(llm / "model.safetensors")
    for path in files:
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(str(path))
    if missing:
        raise FileNotFoundError("缺少文件或文件为空\n" + "\n".join(missing) +
                                "\n请运行 python scripts/download_models.py --all 或检查模型路径")
    from safetensors import safe_open
    for path in files:
        if path.suffix == ".safetensors":
            with safe_open(path, framework="pt", device="cpu") as weights:
                if not weights.keys():
                    raise ValueError(f"权重分片为空 {path.name}")
    import importlib
    for module in ("cv2", "mediapipe", "onnxruntime", "torch", "transformers",
                   "langgraph.graph", "langchain_core", "chromadb", "sentence_transformers",
                   "apscheduler", "websockets", "fastapi", "uvicorn", "multipart"):
        importlib.import_module(module)
    name = config.llm.embedding_model
    if name not in {"hash", "none", "stub"} and not Path(name).is_dir():
        from huggingface_hub import try_to_load_from_cache
        if not isinstance(try_to_load_from_cache(name, "config.json"), str):
            raise FileNotFoundError("缺少嵌入模型缓存，请运行 python scripts/download_models.py --embedding")
    print(f"环境检查通过 · {sys.executable} · {llm.name} · {files[0].name}", flush=True)


def main():
    os.chdir(ROOT)
    args = sys.argv[1:] or ["serve"]
    if args[0] == "demo":
        os.environ["LEARNING_AGENT_DEMO"] = "1"
        args = ["serve", "--no-schedule", *args[1:]]
    from learning_agent.config import load_config
    from learning_agent.cli import build_parser
    if args[0] == "doctor" or "serve" in args:
        parsed = build_parser().parse_args(["serve"] if args[0] == "doctor" else args)
        cfg = load_config(parsed.config)
        preflight(cfg)
        if args[0] == "doctor":
            return 0
        port = parsed.port or cfg.server.port
        print(f"服务启动成功后打开 http://127.0.0.1:{port}/live ，按 Ctrl+C 退出", flush=True)
    from learning_agent.cli import main as cli
    return cli(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ImportError as exc:
        raise SystemExit(f"依赖加载失败 {exc}\n请在当前环境执行 python -m pip install -e .") from exc
    except Exception as exc:
        raise SystemExit(f"启动失败 {exc}") from exc

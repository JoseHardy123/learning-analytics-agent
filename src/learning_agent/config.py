"""Typed configuration loaded from YAML with environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class AppConfigSection(BaseModel):
    student_id: str = "student_001"
    timezone: str = "Asia/Shanghai"
    log_level: str = "INFO"


class LLMConfig(BaseModel):
    backend: Literal["transformers"] = "transformers"
    model_path: str = "models/Qwen/Qwen3-1.7B"
    dtype: Literal["float16", "float32", "bfloat16"] = "float16"
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    temperature: float = 0.2
    top_p: float = 0.8
    max_new_tokens: int = Field(1024, ge=1)
    context_length: int = Field(16384, ge=1024)
    enable_thinking: bool = False
    # embedding (RAG)
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_device: str = "cpu"


class PerceptionConfig(BaseModel):
    detect_fps: float = 5.0
    expression_fps: float = 2.0
    window_seconds: float = Field(60.0, ge=1, le=3600)
    face_conf_threshold: float = 0.5
    min_face_size: int = 48
    # eye state (EAR)
    eye_closed_ear: float = 0.17
    long_closure_seconds: float = 1.5
    # head pose thresholds (degrees)
    head_down_pitch: float = 20.0
    head_away_yaw: float = 30.0
    presence_threshold: float = 0.5
    # models
    detector: Literal["auto", "scrfd", "yunet"] = "auto"  # auto | scrfd | yunet
    detector_onnx: str = "models/scrfd/det_10g.onnx"
    yunet_onnx: str = "models/yunet/face_detection_yunet_2023mar.onnx"
    mediapipe_task: str = "models/mediapipe/face_landmarker.task"
    expression_backend: str = "hsemotion"  # hsemotion | s2d | stub
    expression_onnx: str = "models/expression/enet_b0_8_best_afew.onnx"
    identity_enabled: bool = False
    arcface_onnx: str = "models/arcface/w600k_r50.onnx"
    identity_threshold: float = 0.35
    # long-session bookkeeping
    study_gap_minutes: float = 5.0


class TriggerConfig(BaseModel):
    baseline_days: int = 7
    eye_closed_zscore: float = 1.5
    head_down_ratio_delta: float = 0.20
    continuous_study_minutes: float = 90.0
    periodic_minutes: float = 10.0
    cooldown_minutes: float = 5.0
    absence_minutes_for_absent: float = 5.0


class MemoryConfig(BaseModel):
    sqlite_path: str = "data/learning_agent.db"
    chroma_path: str = "data/chroma"
    collection: str = "state_memory"
    top_k: int = 3
    similarity_threshold: float = 0.35
    event_min_duration_minutes: float = 3.0


class ReportConfig(BaseModel):
    daily_time: str = "21:00"
    baseline_days: int = 7


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000


class AppConfig(BaseModel):
    app: AppConfigSection = Field(default_factory=AppConfigSection)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    perception: PerceptionConfig = Field(default_factory=PerceptionConfig)
    trigger: TriggerConfig = Field(default_factory=TriggerConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    def resolve_path(self, p: str) -> Path:
        """Resolve a config path relative to the project root."""
        path = Path(p).expanduser()
        return path if path.is_absolute() else (PROJECT_ROOT / path)

    def ensure_dirs(self) -> None:
        for key in ("sqlite_path", "chroma_path"):
            path = self.resolve_path(getattr(self.memory, key))
            target = path.parent if path.suffix else path
            target.mkdir(parents=True, exist_ok=True)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


_ENV_OVERRIDES: dict[str, tuple[str, str]] = {
    "QWEN_MODEL_PATH": ("llm", "model_path"),
    "LEARNING_AGENT_DEVICE": ("llm", "device"),
    "LEARNING_AGENT_LLM_BACKEND": ("llm", "backend"),
    "LEARNING_AGENT_STUDENT_ID": ("app", "student_id"),
    "LEARNING_AGENT_DB": ("memory", "sqlite_path"),
    "LEARNING_AGENT_LOG_LEVEL": ("app", "log_level"),
}


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load defaults + user YAML + environment overrides."""
    config_path = Path(
        path or os.environ.get("LEARNING_AGENT_CONFIG") or DEFAULT_CONFIG_PATH
    )
    raw: dict[str, Any] = {}
    if not config_path.exists():
        raise FileNotFoundError(f"找不到配置文件 {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    for env_key, (section, field) in _ENV_OVERRIDES.items():
        value = os.environ.get(env_key)
        if value:
            raw = _deep_merge(raw, {section: {field: value}})

    config = AppConfig.model_validate(raw)
    if config.llm.context_length <= config.llm.max_new_tokens:
        raise ValueError("context_length 必须大于 max_new_tokens")
    if os.getenv("LEARNING_AGENT_DEMO") == "1":
        config.memory.sqlite_path = "data/demo/learning_agent.db"
        config.memory.chroma_path = "data/demo/chroma"
    config.ensure_dirs()
    return config

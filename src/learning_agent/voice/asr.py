"""Voice input placeholder.

The design doc includes speech interaction; this release ships the perception
and reasoning path only. The protocol below is what an ASR backend should
implement so ``LearningAgent.ask`` can consume transcripts unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


class SpeechRecognizer(Protocol):
    """Implement with funasr / faster-whisper / SenseVoice later."""

    name: str

    def transcribe(self, audio_path: str | Path) -> str:
        """Return plain-text Chinese transcript for one utterance."""
        ...


class DisabledRecognizer:
    name = "disabled"

    def transcribe(self, audio_path: str | Path) -> str:
        raise NotImplementedError(
            "语音输入未启用：本版本只提供文本交互。"
            "接入 ASR（funasr / faster-whisper）后实现 SpeechRecognizer.transcribe。"
        )


def build_recognizer(name: str = "disabled") -> SpeechRecognizer:
    if name in ("", "disabled", "none"):
        return DisabledRecognizer()
    raise ValueError(
        f"unknown ASR backend {name!r}; implement it against the SpeechRecognizer protocol"
    )
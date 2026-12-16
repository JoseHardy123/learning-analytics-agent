"""Local Qwen chat model for LangChain/LangGraph (transformers + MPS)."""

from __future__ import annotations

import threading
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict, PrivateAttr

from ..logging import get_logger
from .json_utils import parse_tool_calls

log = get_logger("llm.local_qwen")

_RESOURCE_CACHE: dict[tuple[str, str, str], Any] = {}
_CACHE_LOCK = threading.Lock()
_GENERATE_LOCK = threading.Lock()


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in ("text", "input_text"):
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


class LocalQwenChatModel(BaseChatModel):
    """Chat wrapper around a local causal LM.

    The model is loaded once per (path, device, dtype) and shared between
    instances, so LangGraph nodes can create models cheaply.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_path: str
    device: str = "auto"
    dtype: str = "float16"
    temperature: float = 0.2
    top_p: float = 0.8
    max_new_tokens: int = 1024
    context_length: int = 16384
    enable_thinking: bool = False
    tool_schemas: list[dict[str, Any]] = []

    _tok: Any = PrivateAttr(default=None)
    _model: Any = PrivateAttr(default=None)
    _device_resolved: str = PrivateAttr(default="cpu")

    # ------------------------------------------------------------------ load
    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = self.device
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        torch_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }.get(self.dtype, torch.float16)
        if device == "cpu" and torch_dtype == torch.float16:
            torch_dtype = torch.float32

        key = (self.model_path, device, str(torch_dtype))
        with _CACHE_LOCK:
            if key not in _RESOURCE_CACHE:
                log.info("loading %s on %s (%s)", self.model_path, device, torch_dtype)
                tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                )
                model.to(device).eval()
                _RESOURCE_CACHE[key] = (tokenizer, model)
            self._tok, self._model = _RESOURCE_CACHE[key]
            self._device_resolved = device
        if self._tok.pad_token_id is None:
            self._tok.pad_token_id = self._tok.eos_token_id

    # ------------------------------------------------------------------ tools
    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "LocalQwenChatModel":
        from langchain_core.utils.function_calling import convert_to_openai_tool

        schemas: list[dict[str, Any]] = []
        for tool in tools:
            if isinstance(tool, dict):
                schemas.append(tool)
                continue
            try:
                schemas.append(convert_to_openai_tool(tool))
            except Exception as exc:  # pragma: no cover - defensive
                log.warning("cannot convert tool %r: %s", tool, exc)
        return self.model_copy(update={"tool_schemas": schemas})

    # ---------------------------------------------------------------- prompt
    def _build_prompt(self, messages: Sequence[BaseMessage]) -> str:
        self._load()
        converted: list[dict[str, Any]] = []
        for message in messages:
            if isinstance(message, SystemMessage):
                converted.append({"role": "system", "content": _text(message.content)})
            elif isinstance(message, AIMessage):
                entry: dict[str, Any] = {"role": "assistant", "content": _text(message.content)}
                if message.tool_calls:
                    entry["tool_calls"] = [
                        {"name": call.get("name"), "arguments": call.get("args", {})}
                        for call in message.tool_calls
                    ]
                converted.append(entry)
            elif isinstance(message, ToolMessage):
                converted.append({"role": "tool", "content": _text(message.content)})
            else:
                converted.append({"role": "user", "content": _text(message.content)})

        return self._tok.apply_chat_template(
            converted,
            tools=self.tool_schemas or None,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )

    # -------------------------------------------------------------- generate
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        import torch

        self._load()
        prompt = self._build_prompt(messages)
        inputs = self._tok(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"]

        keep = max(32, self.context_length - self.max_new_tokens)
        if input_ids.shape[1] > keep:
            # Never drop the system prompt: keep its tokens plus the tail of the
            # user payload (schema + allowed refs live at the end).
            system_text = next(
                (_text(m.content) for m in messages if isinstance(m, SystemMessage)),
                "",
            )
            prefix = 0
            if system_text:
                prefix = len(self._tok(system_text, add_special_tokens=False)["input_ids"]) + 32
            prefix = min(prefix, keep // 2)
            input_ids = torch.cat(
                [input_ids[:, :prefix], input_ids[:, -(keep - prefix) :]], dim=1
            )
            log.warning(
                "prompt truncated: kept system prefix %d + tail %d tokens",
                prefix,
                keep - prefix,
            )
        inputs["input_ids"] = input_ids
        if "attention_mask" in inputs:
            inputs["attention_mask"] = inputs["attention_mask"][:, -input_ids.shape[1] :]
        inputs = {k: v.to(self._device_resolved) for k, v in inputs.items()}

        do_sample = self.temperature and self.temperature > 0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": bool(do_sample),
            "pad_token_id": self._tok.pad_token_id,
        }
        if do_sample:
            gen_kwargs.update(temperature=self.temperature, top_p=self.top_p)
        if stop:
            gen_kwargs["stop_strings"] = stop
            gen_kwargs["tokenizer"] = self._tok

        with _GENERATE_LOCK, torch.inference_mode():
            output = self._model.generate(**inputs, **gen_kwargs)
        new_tokens = output[0][input_ids.shape[1] :]
        text = self._tok.decode(new_tokens, skip_special_tokens=True)

        tool_calls, content = parse_tool_calls(text)
        message = AIMessage(
            content=content,
            tool_calls=tool_calls,
            response_metadata={
                "raw": text,
                "model": self.model_path,
                "device": self._device_resolved,
            },
            usage_metadata={
                "input_tokens": int(input_ids.shape[1]),
                "output_tokens": int(new_tokens.shape[0]),
                "total_tokens": int(input_ids.shape[1] + new_tokens.shape[0]),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    @property
    def _llm_type(self) -> str:
        return "local_qwen"

    # -------------------------------------------------------------- helpers
    def complete(
        self,
        system: str,
        user: str,
        max_new_tokens: int | None = None,
        tools: Sequence[Any] | None = None,
    ) -> AIMessage:
        """One-shot call used by structured generation and the report node."""
        model = self
        if tools:
            model = self.bind_tools(tools)
        if max_new_tokens is not None:
            model = model.model_copy(update={"max_new_tokens": max_new_tokens})
        return model.invoke([SystemMessage(content=system), HumanMessage(content=user)])

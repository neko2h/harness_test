"""Сообщения агента и HTTP-клиент DeepSeek."""

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Protocol
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .usage import TokenUsage


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: object

    @property
    def reason(self) -> str:
        value = self.arguments.get("reason") if isinstance(self.arguments, dict) else None
        return " ".join(value.split()) if isinstance(value, str) else ""

    @property
    def tool_arguments(self) -> dict | None:
        if not isinstance(self.arguments, dict):
            return None
        return {key: value for key, value in self.arguments.items() if key != "reason"}


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end"
    reasoning_content: str | None = None
    usage: TokenUsage | None = None

    def as_message(self) -> dict:
        message: dict = {"role": "assistant", "content": self.text}
        if self.reasoning_content is not None:
            message["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            message["content"] = self.text or None
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)},
                }
                for call in self.tool_calls
            ]
        return message


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    def complete(self, system: str, messages: list[dict], tools: list[dict] | None = None,
                 max_tokens: int = 1024) -> Reply: ...


def complete_with_usage(
    llm: LLM, system: str, messages: list[dict], *, tools: list[dict] | None, max_tokens: int,
    on_usage: Callable[[TokenUsage | None], None] | None,
) -> Reply:
    usage = None
    try:
        reply = llm.complete(system, messages, tools=tools, max_tokens=max_tokens)
        usage = reply.usage
        return reply
    finally:
        if on_usage is not None:
            on_usage(usage)


class DeepSeekLLM:
    model = "deepseek-flash"
    endpoint = "https://api.deepseek.com/chat/completions"

    def __init__(self, api_key: str):
        self._api_key = api_key

    def _open(self, system: str, messages: list[dict], max_tokens: int,
              tools: list[dict] | None = None, *, stream: bool = False):
        history = [{"role": "system", "content": system}] if system else []
        body = {
            "model": self.model, "messages": [*history, *messages], "max_tokens": max_tokens,
            "thinking": {"type": "enabled"}, "stream": stream,
        }
        if tools:
            body["tools"] = [{"type": "function", "function": schema} for schema in tools]
        request = Request(
            self.endpoint,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"},
            method="POST",
        )
        try:
            return urlopen(request, timeout=120)
        except HTTPError as exc:
            with exc:
                detail = exc.read(500).decode("utf-8", errors="replace")
            raise LLMError(f"DeepSeek HTTP {exc.code}: {detail}") from exc

    def complete(self, system, messages, tools=None, max_tokens=1024) -> Reply:
        with self._open(system, messages, max_tokens, tools) as response:
            try:
                data = json.load(response)
                choice = data["choices"][0]
                message = choice["message"]
                calls = [self._parse_call(call) for call in message.get("tool_calls") or []]
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                raise LLMError("Не удалось разобрать ответ DeepSeek.") from exc
        return Reply(
            text=message.get("content") or "",
            tool_calls=calls,
            stop_reason=choice.get("finish_reason") or "end",
            reasoning_content=message.get("reasoning_content"),
            usage=self._parse_usage(data.get("usage")),
        )

    @staticmethod
    def _parse_usage(usage: object) -> TokenUsage | None:
        if not isinstance(usage, dict):
            return None
        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")
        if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
            return None
        cached = usage.get("prompt_cache_hit_tokens")
        if not isinstance(cached, int):
            details = usage.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
        if not isinstance(cached, int):
            uncached = usage.get("prompt_cache_miss_tokens")
            cached = input_tokens - uncached if isinstance(uncached, int) else None
        cache_count = cached if isinstance(cached, int) and 0 <= cached <= input_tokens else None
        return TokenUsage(input_tokens, output_tokens, cache_count)

    @staticmethod
    def _parse_call(call: dict) -> ToolCall:
        function = call["function"]
        try:
            arguments = json.loads(function.get("arguments", ""))
        except (ValueError, TypeError):
            arguments = None
        return ToolCall(call["id"], function["name"], arguments)

    def stream_text(self, system: str, messages: list[dict], max_tokens: int = 1024) -> Iterator[str]:
        with self._open(system, messages, max_tokens, stream=True) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    return
                try:
                    choices = json.loads(payload).get("choices") or []
                    if choices:
                        text = choices[0].get("delta", {}).get("content")
                        if text:
                            yield text
                except (ValueError, TypeError, AttributeError) as exc:
                    raise LLMError("Не удалось разобрать потоковый ответ DeepSeek.") from exc
        raise LLMError("Поток DeepSeek завершился раньше итогового сигнала.")


class ScriptedLLM:
    def __init__(self, script: list[Reply] | Callable[[str, list[dict], list[dict] | None], Reply]):
        self._script = script if callable(script) else iter(script)

    def complete(self, system, messages, tools=None, max_tokens=1024) -> Reply:
        try:
            return self._script(system, messages, tools) if callable(self._script) else next(self._script)
        except StopIteration as exc:
            raise LLMError("Сценарий демо закончился.") from exc

    def stream_text(self, system: str, messages: list[dict], max_tokens: int = 1024) -> Iterator[str]:
        reply = self.complete(system, messages, max_tokens=max_tokens)
        for word in reply.text.split():
            yield word + " "

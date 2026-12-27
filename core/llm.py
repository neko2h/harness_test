"""Agent messages and the DeepSeek HTTP client."""

import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from typing import Protocol, runtime_checkable
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .localization import tr
from .model_settings import DEFAULT_MODEL, ModelSettings
from .reasoning_settings import ReasoningSettings
from .trace import TurnTrace
from .usage import TokenUsage


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: object

    @classmethod
    def from_message(cls, call: dict) -> "ToolCall":
        function = call["function"]
        try:
            arguments = json.loads(function.get("arguments", ""))
        except (ValueError, TypeError):
            arguments = None
        return cls(call["id"], function["name"], arguments)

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


@runtime_checkable
class StreamingLLM(Protocol):
    def stream_reply(
        self, system: str, messages: list[dict], *, tools: list[dict] | None, max_tokens: int,
        on_text_delta: Callable[[str], None], is_cancelled: Callable[[], bool] | None,
    ) -> Reply: ...


def complete_with_usage(
    llm: LLM, system: str, messages: list[dict], *, tools: list[dict] | None, max_tokens: int,
    on_usage: Callable[[TokenUsage | None], None] | None,
    on_text_delta: Callable[[str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    trace: TurnTrace | None = None,
) -> Reply:
    usage = None
    try:
        streaming = on_text_delta is not None and isinstance(llm, StreamingLLM)
        with trace.span("model", streaming=streaming) if trace is not None else nullcontext({}) as event:
            if on_text_delta is not None and isinstance(llm, StreamingLLM):
                reply = llm.stream_reply(
                    system, messages, tools=tools, max_tokens=max_tokens,
                    on_text_delta=on_text_delta, is_cancelled=is_cancelled,
                )
            else:
                reply = llm.complete(system, messages, tools=tools, max_tokens=max_tokens)
            usage = reply.usage
            event["usage"] = asdict(usage) if usage is not None else None
            event["stop_reason"] = reply.stop_reason
        return reply
    finally:
        if on_usage is not None:
            on_usage(usage)


class DeepSeekLLM:
    endpoint = "https://api.deepseek.com/chat/completions"

    def __init__(
        self, api_key: str, *, reasoning: ReasoningSettings | None = None,
        model_settings: ModelSettings | None = None,
    ):
        self._api_key = api_key
        self.reasoning = reasoning
        self.model_settings = model_settings

    @property
    def model(self) -> str:
        return self.model_settings.model if self.model_settings is not None else DEFAULT_MODEL

    def _open(self, system: str, messages: list[dict], max_tokens: int,
              tools: list[dict] | None = None, *, stream: bool = False):
        history = [{"role": "system", "content": system}] if system else []
        thinking = self.reasoning is None or self.reasoning.enabled
        if thinking and tools:
            # Replies saved with thinking disabled have no reasoning_content field.
            messages = [
                {"reasoning_content": "", **message} if message["role"] == "assistant" else message
                for message in messages
            ]
        elif not thinking:
            messages = [
                {key: value for key, value in message.items() if key != "reasoning_content"}
                for message in messages
            ]
        body = {
            "model": self.model, "messages": [*history, *messages], "max_tokens": max_tokens,
            "thinking": {"type": "enabled" if thinking else "disabled"}, "stream": stream,
        }
        if thinking and self.reasoning is not None:
            body["reasoning_effort"] = self.reasoning.effort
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
                raise LLMError(tr(
                    "Не удалось разобрать ответ DeepSeek.",
                    "Could not parse the DeepSeek response.",
                )) from exc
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
        return ToolCall.from_message(call)

    @staticmethod
    def _stream_events(
        response: Iterable[bytes], is_cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[dict]:
        for line in response:
            if is_cancelled is not None and is_cancelled():
                raise KeyboardInterrupt
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                return
            try:
                data = json.loads(payload)
            except ValueError as exc:
                raise LLMError(tr(
                    "Не удалось разобрать потоковый ответ DeepSeek.",
                    "Could not parse the DeepSeek streaming response.",
                )) from exc
            if not isinstance(data, dict):
                raise LLMError(tr(
                    "Не удалось разобрать потоковый ответ DeepSeek.",
                    "Could not parse the DeepSeek streaming response.",
                ))
            if "error" in data:
                raise LLMError(tr(
                    "DeepSeek вернул ошибку во время передачи ответа.",
                    "DeepSeek returned an error while streaming the response.",
                ))
            yield data
        raise LLMError(tr(
            "Поток DeepSeek завершился раньше итогового сигнала.",
            "The DeepSeek stream ended before its completion signal.",
        ))

    def stream_reply(
        self, system: str, messages: list[dict], *, tools: list[dict] | None, max_tokens: int,
        on_text_delta: Callable[[str], None], is_cancelled: Callable[[], bool] | None,
    ) -> Reply:
        texts: list[str] = []
        reasoning: list[str] = []
        calls: dict[int, dict] = {}
        stop_reason = None
        usage = None
        with self._open(system, messages, max_tokens, tools, stream=True) as response:
            for event in self._stream_events(response, is_cancelled):
                usage = self._parse_usage(event.get("usage")) or usage
                choices = event.get("choices") or []
                if not choices:
                    continue
                try:
                    choice = choices[0]
                    stop_reason = choice.get("finish_reason") or stop_reason
                    delta = choice.get("delta") or {}
                    text = delta.get("content")
                    thought = delta.get("reasoning_content")
                    if isinstance(thought, str):
                        reasoning.append(thought)
                    for part in delta.get("tool_calls") or []:
                        call = calls.setdefault(part["index"], {"id": "", "function": {"name": "", "arguments": ""}})
                        call["id"] = part.get("id") or call["id"]
                        function = part.get("function") or {}
                        call["function"]["name"] += function.get("name") or ""
                        call["function"]["arguments"] += function.get("arguments") or ""
                except (KeyError, IndexError, TypeError, AttributeError) as exc:
                    raise LLMError(tr(
                        "Не удалось собрать потоковый ответ DeepSeek.",
                        "Could not assemble the DeepSeek streaming response.",
                    )) from exc
                if isinstance(text, str) and text:
                    texts.append(text)
                    on_text_delta(text)

        if not stop_reason:
            raise LLMError(tr(
                "DeepSeek не сообщил, чем завершился поток.",
                "DeepSeek did not report how the stream ended.",
            ))
        if calls or stop_reason == "tool_calls":
            if stop_reason != "tool_calls" or not calls or not all(
                call["id"] and call["function"]["name"] for call in calls.values()
            ):
                raise LLMError(tr(
                    "DeepSeek не завершил передачу вызовов инструментов.",
                    "DeepSeek did not finish streaming the tool calls.",
                ))
        return Reply(
            text="".join(texts),
            tool_calls=[self._parse_call(calls[index]) for index in sorted(calls)],
            stop_reason=stop_reason,
            reasoning_content="".join(reasoning) if reasoning else None,
            usage=usage,
        )

    def stream_text(self, system: str, messages: list[dict], max_tokens: int = 1024) -> Iterator[str]:
        with self._open(system, messages, max_tokens, stream=True) as response:
            for event in self._stream_events(response):
                choices = event.get("choices") or []
                if choices and (text := (choices[0].get("delta") or {}).get("content")):
                    yield text


class ScriptedLLM:
    def __init__(self, script: list[Reply] | Callable[[str, list[dict], list[dict] | None], Reply]):
        self._script = script if callable(script) else iter(script)

    def complete(self, system, messages, tools=None, max_tokens=1024) -> Reply:
        try:
            return self._script(system, messages, tools) if callable(self._script) else next(self._script)
        except StopIteration as exc:
            raise LLMError(tr("Сценарий демо закончился.", "The demo script has no replies left.")) from exc

    def stream_text(self, system: str, messages: list[dict], max_tokens: int = 1024) -> Iterator[str]:
        reply = self.complete(system, messages, max_tokens=max_tokens)
        for word in reply.text.split():
            yield word + " "

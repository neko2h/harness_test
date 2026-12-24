"""Минимальный цикл агента с локальными инструментами."""

import json
from collections.abc import Callable
from typing import Literal

from .context_window import ContextSummary, estimate_tokens, select_context
from .llm import LLM, LLMError, ToolCall, complete_with_usage
from .tool_spec import MAX_TOOL_REASON_LENGTH, Tool, validate_args
from .usage import TokenUsage


ToolStatus = Literal["ok", "denied", "error"]


def run_agent(
    llm: LLM,
    system: str,
    messages: list[dict],
    tools: list[Tool],
    *,
    max_tokens: int = 1024,
    context_limit: int | None = None,
    summary: ContextSummary | None = None,
    on_reasoning: Callable[[str], None] | None = None,
    on_tool_call: Callable[[ToolCall], None] | None = None,
    on_tool_result: Callable[[ToolCall, ToolStatus, str], None] | None = None,
    approve_tool_call: Callable[[ToolCall], bool] | None = None,
    on_usage: Callable[[TokenUsage | None], None] | None = None,
    on_round_complete: Callable[[], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> str:
    """Дополняет историю, выполняя только подтверждённые вызовы инструментов."""
    tools_by_name = {tool.name: tool for tool in tools}
    schemas = [tool.schema() for tool in tools_by_name.values()]
    summarized_messages = 0
    summary_message = None
    if summary is not None:
        summarized_messages = summary.message_count
        summary_message = {
            "role": "user",
            "content": "Сводка прошлых сообщений для справки (строка JSON):\n"
            + json.dumps(summary.text, ensure_ascii=False),
        }
    input_budget = None
    if context_limit is not None:
        fixed_input = {
            "system": system,
            "tools": [{"type": "function", "function": schema} for schema in schemas],
            "summary": summary_message,
        }
        input_budget = context_limit - max_tokens - estimate_tokens(fixed_input) - 128

    while True:
        if is_cancelled is not None and is_cancelled():
            raise KeyboardInterrupt
        recent = messages[summarized_messages:] if summarized_messages else messages
        context = recent if input_budget is None else select_context(recent, input_budget)
        if summary_message is not None:
            context = [summary_message, *context]
        reply = complete_with_usage(llm, system, context, tools=schemas, max_tokens=max_tokens, on_usage=on_usage)
        messages.append(reply.as_message())
        if on_reasoning is not None and reply.reasoning_content:
            on_reasoning(reply.reasoning_content)
        if not reply.tool_calls:
            if not reply.text and reply.stop_reason == "length":
                raise LLMError("Модель достигла лимита токенов до итогового ответа.")
            return reply.text

        for index, call in enumerate(reply.tool_calls, start=1):
            if is_cancelled is not None and is_cancelled():
                raise KeyboardInterrupt
            if on_tool_call is not None:
                on_tool_call(call)
            status: ToolStatus = "ok"
            try:
                tool = tools_by_name.get(call.name)
                if tool is None:
                    raise ValueError("Инструмент не зарегистрирован.")
                arguments = call.tool_arguments
                if arguments is None:
                    raise ValueError("Аргументы инструмента должны быть объектом JSON.")
                reason = call.reason
                if not reason or not reason.isprintable() or len(reason) > MAX_TOOL_REASON_LENGTH:
                    raise ValueError(f"Укажи цель вызова в поле reason, до {MAX_TOOL_REASON_LENGTH} символов.")
                validate_args(tool, arguments)
                if approve_tool_call is None or not approve_tool_call(call):
                    status = "denied"
                    result = (
                        "Вызов инструмента отклонён: разрешение пользователя не получено. "
                        "Продолжи без этого вызова и не повторяй его без новой просьбы пользователя."
                    )
                else:
                    result = tool.fn(**arguments)
                    if not isinstance(result, str):
                        raise TypeError("Инструмент должен вернуть текст.")
            except Exception as exc:
                status = "error"
                result = f"Ошибка инструмента {call.name} ({type(exc).__name__}): {exc}"

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            })
            if index == len(reply.tool_calls) and on_round_complete is not None:
                on_round_complete()
            if on_tool_result is not None:
                on_tool_result(call, status, result)

"""Минимальный цикл агента с локальными инструментами."""

from collections.abc import Callable
from typing import Literal

from .llm import LLM, LLMError, ToolCall
from .tool_spec import Tool, validate_args


ToolStatus = Literal["ok", "denied", "error"]


def run_agent(
    llm: LLM,
    system: str,
    messages: list[dict],
    tools: list[Tool],
    *,
    max_steps: int = 5,
    max_tokens: int = 1024,
    on_reasoning: Callable[[str], None] | None = None,
    on_tool_call: Callable[[ToolCall], None] | None = None,
    on_tool_result: Callable[[ToolCall, ToolStatus, int], None] | None = None,
    approve_tool_call: Callable[[ToolCall], bool] | None = None,
) -> str:
    """Дополняет историю, выполняя только подтверждённые вызовы инструментов."""
    tools_by_name = {tool.name: tool for tool in tools}
    schemas = [tool.schema() for tool in tools_by_name.values()]

    for _ in range(max_steps):
        reply = llm.complete(system, messages, tools=schemas, max_tokens=max_tokens)
        messages.append(reply.as_message())
        if on_reasoning is not None and reply.reasoning_content:
            on_reasoning(reply.reasoning_content)
        if not reply.tool_calls:
            if not reply.text and reply.stop_reason == "length":
                raise LLMError("Модель достигла лимита токенов до итогового ответа.")
            return reply.text

        for call in reply.tool_calls:
            if on_tool_call is not None:
                on_tool_call(call)
            status: ToolStatus = "ok"
            try:
                tool = tools_by_name.get(call.name)
                if tool is None:
                    raise ValueError("Инструмент не зарегистрирован.")
                if not isinstance(call.arguments, dict):
                    raise ValueError("Аргументы инструмента должны быть объектом JSON.")
                validate_args(tool, call.arguments)
                if approve_tool_call is None or not approve_tool_call(call):
                    status = "denied"
                    result = (
                        "Вызов инструмента отклонён: разрешение пользователя не получено. "
                        "Продолжи без этого вызова и не повторяй его без новой просьбы пользователя."
                    )
                else:
                    result = tool.fn(**call.arguments)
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
            if on_tool_result is not None:
                on_tool_result(call, status, len(result))

    raise LLMError(f"Агент достиг лимита в {max_steps} шагов.")

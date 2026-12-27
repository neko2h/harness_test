"""Agent loop for running local tools."""

import json
from collections.abc import Callable
from time import monotonic
from typing import Literal

from .context_window import ContextSummary, compaction_boundary, estimate_tokens, select_context
from .llm import LLM, LLMError, ToolCall, complete_with_usage
from .localization import tr
from .tool_spec import MAX_TOOL_REASON_LENGTH, Tool, validate_args
from .trace import TurnTrace
from .turn_input import TurnInput
from .usage import TokenUsage


ToolStatus = Literal["ok", "denied", "error", "skipped"]
_REPEAT_FAILURE_LIMIT = 3


def pending_tool_calls(messages: list[dict]) -> list[ToolCall]:
    index = len(messages) - 1
    while index >= 0 and messages[index]["role"] == "tool":
        index -= 1
    if index < 0 or messages[index]["role"] != "assistant":
        return []
    calls = messages[index].get("tool_calls", [])
    completed = len(messages) - index - 1
    return [ToolCall.from_message(call) for call in calls[completed:]]


def _summary_message(summary: ContextSummary | None) -> dict | None:
    if summary is None:
        return None
    return {
        "role": "user",
        "content": "Сводка прошлых сообщений для справки (строка JSON):\n"
        + json.dumps(summary.text, ensure_ascii=False),
    }


def _tool_error(call: ToolCall, exc: Exception) -> str:
    return tr(
        f"Ошибка инструмента {call.name} ({type(exc).__name__}): {exc}",
        f"Tool {call.name} failed ({type(exc).__name__}): {exc}",
    )


def run_agent(
    llm: LLM,
    system: str | Callable[[], str],
    messages: list[dict],
    tools: list[Tool],
    *,
    max_tokens: int = 1024,
    context_limit: int | None = None,
    summary: ContextSummary | None = None,
    on_reasoning: Callable[[str], None] | None = None,
    on_text_delta: Callable[[str], None] | None = None,
    on_tool_call: Callable[[ToolCall], None] | None = None,
    on_tool_result: Callable[[ToolCall, ToolStatus, str], None] | None = None,
    approve_tool_call: Callable[[ToolCall], bool] | None = None,
    on_usage: Callable[[TokenUsage | None], None] | None = None,
    on_round_complete: Callable[[], None] | None = None,
    on_checkpoint: Callable[[str | None, ToolStatus | None], None] | None = None,
    turn_input: TurnInput | None = None,
    poll_input: Callable[[], None] | None = None,
    on_steering: Callable[[], None] | None = None,
    current_turn_start: int | None = None,
    auto_compact: Callable[[int], ContextSummary | None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    trace: TurnTrace | None = None,
) -> str:
    """Extend the conversation with the results of approved tool calls."""
    tools_by_name = {tool.name: tool for tool in tools}
    trace = trace if trace is not None else TurnTrace(None)
    schemas = [tool.schema() for tool in tools_by_name.values()]
    summarized_messages = summary.message_count if summary is not None else 0
    summary_message = _summary_message(summary)
    calls = pending_tool_calls(messages)
    last_failure: tuple[str, str, str] | None = None
    failure_count = 0

    def has_input() -> bool:
        if poll_input is not None:
            poll_input()
        return turn_input is not None and turn_input.has_pending()

    def apply_input(*, finishing: bool = False) -> bool:
        if turn_input is None:
            return False
        if poll_input is not None:
            poll_input()
        queued = turn_input.take(finish_if_empty=finishing)
        if not queued:
            return False
        with trace.span("steering", count=len(queued)):
            messages.extend({"role": "user", "content": text} for text in queued)
            if on_checkpoint is not None:
                on_checkpoint(None, None)
            if on_steering is not None:
                on_steering()
        return True

    def skip_for_input(event: dict) -> tuple[ToolStatus, str]:
        event["skipped_for_steering"] = True
        return "skipped", tr(
            "Вызов не запущен: пользователь уточнил задачу. Учти его сообщение и заново выбери следующее действие.",
            "Call not started because the user updated the task. Use their message to choose the next action.",
        )

    def execute_tool(call: ToolCall, event: dict, tool_step: int) -> tuple[ToolStatus, str]:
        try:
            tool = tools_by_name.get(call.name)
            if tool is None:
                raise ValueError(tr("Инструмент не зарегистрирован.", "The tool is not registered."))
            arguments = call.tool_arguments
            if arguments is None:
                raise ValueError(tr("Аргументы инструмента должны быть объектом JSON.", "Tool arguments must be a JSON object."))
            reason = call.reason
            if not reason or not reason.isprintable() or len(reason) > MAX_TOOL_REASON_LENGTH:
                raise ValueError(tr(
                    f"Укажи цель вызова в поле reason, до {MAX_TOOL_REASON_LENGTH} символов.",
                    f"Explain the purpose in the reason field in up to {MAX_TOOL_REASON_LENGTH} characters.",
                ))
            validate_args(tool, arguments)
            with trace.span("approval", tool=tool.name, tool_step=tool_step) as approval:
                allowed = approve_tool_call is not None and approve_tool_call(call)
                if has_input():
                    approval["status"] = "skipped"
                    return skip_for_input(event)
                approval["status"] = "allowed" if allowed else "denied"
        except Exception as exc:
            event["error_type"] = type(exc).__name__
            return "error", _tool_error(call, exc)
        if not allowed:
            return "denied", tr(
                "Вызов инструмента отклонён: разрешение пользователя не получено. "
                "Продолжи без этого вызова и не повторяй его без новой просьбы пользователя.",
                "The tool call was denied. Continue without it and only retry if the user asks again.",
            )
        if is_cancelled is not None and is_cancelled():
            raise KeyboardInterrupt
        if on_checkpoint is not None:
            on_checkpoint(call.id, None)
        if has_input():
            return skip_for_input(event)
        started = monotonic()
        try:
            result = tool.fn(**arguments)
            if not isinstance(result, str):
                raise TypeError(tr("Инструмент должен вернуть текст.", "The tool must return text."))
            return "ok", result
        except Exception as exc:
            event["error_type"] = type(exc).__name__
            return "error", _tool_error(call, exc)
        finally:
            event["execution_ms"] = round((monotonic() - started) * 1000)

    while True:
        if is_cancelled is not None and is_cancelled():
            raise KeyboardInterrupt
        warned = failure_count >= _REPEAT_FAILURE_LIMIT
        if not calls:
            if apply_input():
                last_failure = None
                failure_count = 0
                warned = False
            request_system = system() if callable(system) else system
            input_budget = None
            if context_limit is not None:
                fixed_input = {
                    "system": request_system,
                    "tools": [{"type": "function", "function": schema} for schema in schemas],
                    "summary": summary_message,
                }
                input_budget = context_limit - max_tokens - estimate_tokens(fixed_input) - 128
                if auto_compact is not None:
                    boundary = compaction_boundary(
                        messages, summarized_messages, input_budget, current_turn_start=current_turn_start,
                    )
                    if boundary is not None:
                        updated = auto_compact(boundary)
                        if updated is None:
                            auto_compact = None
                        else:
                            summarized_messages = updated.message_count
                            summary_message = _summary_message(updated)
                            fixed_input["summary"] = summary_message
                            input_budget = context_limit - max_tokens - estimate_tokens(fixed_input) - 128
            if has_input():
                continue
            recent = messages[summarized_messages:] if summarized_messages else messages
            request_summary = summary_message
            context = recent
            if input_budget is not None:
                recent_turn_start = current_turn_start - summarized_messages if current_turn_start is not None else None
                try:
                    context = select_context(recent, input_budget, current_turn_start=recent_turn_start)
                except ValueError:
                    if request_summary is None:
                        raise
                    # Prioritize the current turn when the summary no longer fits.
                    context = select_context(
                        recent, input_budget + estimate_tokens(request_summary) - estimate_tokens(None),
                        current_turn_start=recent_turn_start,
                    )
                    request_summary = None
            if request_summary is not None:
                context = [request_summary, *context]
            reply = complete_with_usage(
                llm, request_system, context, tools=schemas, max_tokens=max_tokens, on_usage=on_usage,
                on_text_delta=on_text_delta, is_cancelled=is_cancelled, trace=trace,
            )
            messages.append(reply.as_message())
            calls = reply.tool_calls
            if calls and on_checkpoint is not None:
                on_checkpoint(None, None)
            if on_reasoning is not None and reply.reasoning_content:
                on_reasoning(reply.reasoning_content)
            if not calls:
                if apply_input(finishing=True):
                    last_failure = None
                    failure_count = 0
                    continue
                if not reply.text and reply.stop_reason == "length":
                    raise LLMError(tr(
                        "Модель достигла лимита токенов до итогового ответа.",
                        "The model reached its token limit before giving a final answer.",
                    ))
                return reply.text

        stopped = False
        for index, call in enumerate(calls, start=1):
            if is_cancelled is not None and is_cancelled():
                raise KeyboardInterrupt
            tool_label = call.name if call.name in tools_by_name else "unknown"
            with trace.span("tool", tool=tool_label) as event:
                tool_step = trace.step
                if on_tool_call is not None:
                    on_tool_call(call)
                signature = (call.name, json.dumps(call.tool_arguments, sort_keys=True, ensure_ascii=False))
                if has_input():
                    status, result = skip_for_input(event)
                elif stopped:
                    status = "error"
                    result = tr("Вызов пропущен после остановки хода.", "Call skipped because the turn was stopped.")
                    event["skipped_after_repeat"] = True
                elif last_failure is not None and signature == last_failure[:2] and failure_count >= _REPEAT_FAILURE_LIMIT:
                    stopped = warned
                    status = "error"
                    result = tr(
                        "Повтор не выполнен: этот вызов уже несколько раз вернул ту же ошибку. Выбери другой подход.",
                        "Retry skipped: this call has already failed with the same error several times. Try another approach.",
                    )
                    event["repeat_blocked"] = True
                else:
                    status, result = execute_tool(call, event, tool_step)
                    if status == "error" and "execution_ms" in event:
                        failure = (*signature, result)
                        failure_count = failure_count + 1 if failure == last_failure else 1
                        last_failure = failure
                        warned = False
                        if failure_count == _REPEAT_FAILURE_LIMIT:
                            result += "\n" + tr(
                                "Этот вызов трижды подряд вернул ту же ошибку. Выбери другой подход или объясни, что мешает продолжить.",
                                "This call failed three times in a row with the same error. Change your approach or explain what is blocking progress.",
                            )
                            event["repeat_warning"] = True
                    else:
                        last_failure = None
                        failure_count = 0
                        warned = False

                event["status"] = status

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            })
            if on_checkpoint is not None:
                on_checkpoint(None, status)
            if index == len(calls) and on_round_complete is not None:
                on_round_complete()
            if on_tool_result is not None:
                on_tool_result(call, status, result)
        if stopped:
            if apply_input(finishing=True):
                last_failure = None
                failure_count = 0
                calls = []
                continue
            answer = tr(
                "Ход остановлен: модель снова запросила вызов, который трижды подряд завершился одинаковой ошибкой.",
                "Turn stopped: the model requested a call again after it failed three times in a row with the same error.",
            )
            messages.append({"role": "assistant", "content": answer})
            return answer
        calls = []

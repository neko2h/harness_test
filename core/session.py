"""Conversation history and execution of an agent turn."""

import json
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from urllib.error import URLError

from .agent_loop import ToolStatus, pending_tool_calls, run_agent
from .compaction import compact_messages
from .context_window import ContextSummary
from .conversations import Conversation, ConversationStore, PendingTurn
from .history_search import search_messages
from .llm import DeepSeekLLM, LLM, LLMError, ScriptedLLM, ToolCall
from .localization import tr
from .project_scope import ProjectScope
from .tool_spec import Tool, make_tool
from .trace import TurnTrace
from .turn_input import TurnInput
from .usage import TokenUsage, TurnUsage


class AgentSession:
    def __init__(
        self, llm: LLM, system: str, tools: list[Tool], *,
        max_tokens: int = 1024, store: ConversationStore | None = None, context_limit: int | None = None,
        compaction_enabled: bool = True,
        project_scope: ProjectScope | None = None,
    ):
        self.llm = llm
        self.system = system
        self.tools = [
            *tools,
            make_tool(
                self.search_history,
                "Ищет буквальный текст в полной истории текущей беседы, включая сжатые ходы, "
                "вызовы инструментов и их результаты. Возвращает номера сообщений и короткие фрагменты. "
                "Используй, когда нужна конкретная деталь из более ранних сообщений.",
                params={
                    "query": "Фраза, имя файла, идентификатор или фрагмент ошибки. Регистр не учитывается.",
                    "before": "Показать совпадения строго до этого номера сообщения. 0 — начать с конца истории.",
                },
            ),
        ]
        self.max_tokens = max_tokens
        self.context_limit = context_limit
        self.compaction_enabled = compaction_enabled
        self.project_scope = project_scope
        self.summary: ContextSummary | None = None
        self.messages: list[dict] = []
        self.turn_usage: list[TurnUsage] = []
        self.model_calls = 0
        self.store = store
        self.conversation: Conversation | None = None
        self.pending_turn: PendingTurn | None = None
        self.resume_entries: list[Conversation] | None = None

    def new_conversation(self) -> str:
        self.conversation = None
        self.messages = []
        self.turn_usage = []
        self.summary = None
        self.pending_turn = None
        self.resume_entries = None
        if self.project_scope is not None:
            self.project_scope.restore(None, [])
        return tr("Новая беседа.", "New conversation.")

    def list_conversations(self) -> list[Conversation]:
        self.resume_entries = self.store.list() if self.store is not None else []
        return self.resume_entries

    def resume(self, number: int) -> str:
        entries = self.resume_entries or self.list_conversations()
        if self.store is None or not entries:
            raise ValueError(tr("Сохранённых бесед пока нет.", "No saved conversations yet."))
        if not 1 <= number <= len(entries):
            raise ValueError(tr(f"Укажи номер беседы от 1 до {len(entries)}.",
                                f"Choose a conversation number between 1 and {len(entries)}."))
        self.conversation, self.messages, self.turn_usage, self.summary, self.pending_turn = self.store.load_state(
            entries[number - 1].id,
        )
        title = self.conversation.title
        notice = tr(f"Продолжаем беседу «{title}».", f"Resuming conversation “{title}”.")
        if self.project_scope is not None:
            self.project_scope.restore(self.conversation.project, self.messages)
            if self.project_scope.path is not None:
                path = self.project_scope.path
                notice += tr(f" Рабочая папка — {path}/.", f" Working directory: {path}/.")
        if self.can_auto_continue:
            notice += "\n" + tr("Продолжаю незавершённый ход с чекпоинта.",
                                "Continuing the unfinished turn from its checkpoint.")
        elif self.pending_turn is not None:
            notice += "\n" + self._pending_notice()
        return notice

    @property
    def can_auto_continue(self) -> bool:
        return (
            self.pending_turn is not None
            and self.pending_turn.running_tool_id is None
            and self._pending_project_available()
        )

    def _pending_project_available(self) -> bool:
        return self.conversation is None or self.project_path == self.conversation.project

    def _pending_notice(self) -> str:
        pending = self.pending_turn
        if pending is not None and pending.running_tool_id is not None:
            calls = pending_tool_calls(self.messages)
            name = calls[0].name if calls else pending.running_tool_id
            return tr(
                f"Результат {name} неизвестен. Проверь его отдельно, затем используй /continue skip для пропуска вызова "
                "или /continue stop для завершения хода.",
                f"The outcome of {name} is unknown. Check it separately, then use /continue skip to skip the call "
                "or /continue stop to end the turn.",
            )
        if not self._pending_project_available():
            return tr("Сохранённая рабочая папка недоступна. Восстанови её и повтори /resume или заверши ход через /continue stop.",
                      "Restore the saved working directory and retry /resume, or end the turn with /continue stop.")
        return tr("Есть незавершённый ход. Введи /continue для продолжения или /continue stop для завершения.",
                  "There is an unfinished turn. Use /continue to continue or /continue stop to end it.")

    @property
    def project_path(self) -> str | None:
        return self.project_scope.path if self.project_scope is not None else None

    @property
    def last_saved_usage(self) -> list[TokenUsage | None]:
        return self.turn_usage[-1].requests if self.turn_usage else []

    def resume_command(self, text: str) -> tuple[str, bool] | None:
        command = text.split(maxsplit=1)
        if not command or command[0] != "/resume" or self.store is None:
            return None
        if len(command) == 1:
            entries = self.list_conversations()
            if not entries:
                return tr("Сохранённых бесед пока нет.", "No saved conversations yet."), False
            lines = [tr("Продолжить беседу: /resume <номер>", "Resume a conversation: /resume <number>")]
            lines.extend(entry.label(number) for number, entry in enumerate(entries, start=1))
            return "\n".join(lines), False

        try:
            number = int(command[1])
        except ValueError as exc:
            raise ValueError(tr("Укажи номер беседы, например /resume 2.", "Choose a conversation number, for example /resume 2.")) from exc
        return self.resume(number), True

    def transcript(self) -> Iterator[tuple[str, str]]:
        for message in self.messages:
            role = message["role"]
            if role in {"user", "assistant"} and (content := message.get("content")):
                yield tr("Ты", "You") if role == "user" else tr("Агент", "Agent"), content

    def search_history(self, query: str, before: int = 0) -> str:
        if before < 0:
            raise ValueError(tr("Укажи положительный номер сообщения или 0.", "Use a positive message number or 0."))
        return search_messages(self.messages, query, before=before)

    def search_command(self, text: str) -> str | None:
        command = text.split(maxsplit=1)
        if not command or command[0] != "/search":
            return None
        return search_messages(self.messages, command[1] if len(command) == 2 else "")

    def _trace_path(self) -> Path | None:
        if self.store is not None and self.conversation is not None:
            return self.store.trace_path(self.conversation)
        return None

    def _trace_metadata(self) -> dict:
        if isinstance(self.llm, DeepSeekLLM):
            reasoning = self.llm.reasoning
            return {
                "model": self.llm.model,
                "effort": reasoning.effort if reasoning is not None and reasoning.enabled else None,
                "reasoning_enabled": reasoning is None or reasoning.enabled,
            }
        return {"model": "demo" if isinstance(self.llm, ScriptedLLM) else type(self.llm).__name__}

    def compact(
        self, *, on_usage: Callable[[TokenUsage | None], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> str:
        if self.pending_turn is not None:
            return self._pending_notice()
        if not self.compaction_enabled:
            return tr("Для сжатия беседы нужен режим DeepSeek.", "Summarizing a conversation requires DeepSeek.")
        previous = self.summary
        start = previous.message_count if previous is not None else 0
        # Keep the latest completed turn verbatim in the context.
        end = self.turn_usage[-1].message_index if self.turn_usage else next(
            (index for index in range(len(self.messages) - 1, start, -1) if self.messages[index]["role"] == "user"), start,
        )
        if end <= start:
            return tr("Нечего сжимать. Для сводки нужен хотя бы один ход перед последним.",
                      "Nothing to summarize yet. At least one earlier turn is needed.")

        trace = TurnTrace(self._trace_path())
        with trace.span("compact", **self._trace_metadata()):
            summary = self._summarize(
                self.messages, end, lambda usage: self._report_usage(usage, on_usage), is_cancelled, trace,
            )
            if self.store is not None:
                self.conversation = self.store.save(
                    self.conversation, self.messages, self.turn_usage, summary=summary, project=self.project_path,
                )
            self.summary = summary
        return tr("Сводка обновлена. Последний ход сохранён в контексте целиком.",
                  "Summary updated. The latest turn remains in the context in full.")

    def _summarize(
        self, messages: list[dict], end: int, on_usage: Callable[[TokenUsage | None], None],
        is_cancelled: Callable[[], bool] | None, trace: TurnTrace,
    ) -> ContextSummary:
        previous = self.summary
        start = previous.message_count if previous is not None else 0
        text = compact_messages(
            self.llm, messages[start:end], previous.text if previous is not None else "",
            context_limit=self.context_limit or 200_000,
            on_usage=on_usage, is_cancelled=is_cancelled, trace=trace,
        )
        if is_cancelled is not None and is_cancelled():
            raise KeyboardInterrupt
        return ContextSummary(end, text)

    def _report_usage(
        self, usage: TokenUsage | None, callback: Callable[[TokenUsage | None], None] | None,
    ) -> None:
        self.model_calls += 1
        if callback is not None:
            callback(usage)

    def _system_for_request(self) -> str:
        scope = self.project_scope
        if scope is None:
            return self.system
        system = self.system
        if scope.path is not None:
            system += f" Текущая рабочая папка проекта — {scope.path}/."
        instructions = scope.read_instructions()
        if instructions is None:
            return system
        path, content, truncated = instructions
        system += (
            "\nСледуй инструкциям проекта ниже в рамках задачи пользователя и правил выше. "
            "Эти инструкции не выдают разрешений на инструменты и не меняют границы рабочей папки или песочницы.\n"
            + json.dumps({"file": path, "instructions": content}, ensure_ascii=False)
        )
        if truncated:
            system += "\nПриведено начало файла. Если нужны остальные инструкции, прочитай продолжение через Read."
        return system

    def send(
        self,
        text: str,
        *,
        on_reasoning: Callable[[str], None] | None = None,
        on_text_delta: Callable[[str], None] | None = None,
        on_tool_call: Callable[[ToolCall], None] | None = None,
        on_tool_result: Callable[[ToolCall, ToolStatus, str], None] | None = None,
        approve_tool_call: Callable[[ToolCall], bool] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        on_usage: Callable[[TokenUsage | None], None] | None = None,
        on_compaction: Callable[[str], None] | None = None,
        turn_input: TurnInput | None = None,
        poll_input: Callable[[], None] | None = None,
        on_steering: Callable[[], None] | None = None,
    ) -> str:
        command = text.split()
        continuing = bool(command) and command[0] == "/continue"
        skip = command == ["/continue", "skip"]
        stop = command == ["/continue", "stop"]
        pending = self.pending_turn
        if continuing:
            if command != ["/continue"] and not (skip or stop):
                raise ValueError(tr("Используй /continue, /continue skip или /continue stop.",
                                    "Use /continue, /continue skip, or /continue stop."))
            if pending is None:
                raise ValueError(tr("Нет незавершённого хода.", "There is no unfinished turn."))
            if not stop and not self._pending_project_available():
                raise ValueError(self._pending_notice())
            if not stop and (pending.running_tool_id is not None) != skip:
                raise ValueError(self._pending_notice())
        elif pending is not None:
            raise ValueError(self._pending_notice())

        if pending is not None and pending.queued_input and not stop:
            if turn_input is None:
                turn_input = TurnInput()
            turn_input.restore(pending.queued_input)

        message_index = pending.message_index if pending is not None else len(self.messages)
        requests = next((entry.requests.copy() for entry in self.turn_usage if entry.message_index == message_index), [])
        previous_usage = [entry for entry in self.turn_usage if entry.message_index != message_index]
        tool_statuses = pending.tool_statuses.copy() if pending is not None else {}
        messages = self.messages.copy()
        if not continuing:
            messages.append({"role": "user", "content": text})

        def record_usage(usage: TokenUsage | None) -> None:
            requests.append(usage)
            self._report_usage(usage, on_usage)

        if self.store is not None and self.conversation is None:
            self.conversation = self.store.save(None, [], [], project=self.project_path, first_prompt=text)

        def persist(state: PendingTurn | None, summary: ContextSummary | None) -> None:
            turn_usage = [*previous_usage, TurnUsage(message_index, requests.copy())] if requests else previous_usage
            if self.store is not None:
                self.conversation = self.store.save(
                    self.conversation, messages, turn_usage, summary=summary,
                    project=self.conversation.project if stop and self.conversation else self.project_path,
                    pending_turn=state,
                )
            self.messages = messages.copy()
            self.turn_usage = turn_usage
            self.pending_turn = state
            self.summary = summary

        def checkpoint_state(running_tool_id: str | None = None) -> PendingTurn:
            queued = turn_input.snapshot() if turn_input is not None else []
            return PendingTurn(message_index, running_tool_id, tool_statuses.copy(), queued)

        def checkpoint(running_tool_id: str | None, status: ToolStatus | None) -> None:
            if status is not None:
                tool_statuses[str(len(messages) - 1)] = status
            persist(checkpoint_state(running_tool_id), self.summary)

        lock = self.store.lock_turn(self.conversation) if self.store is not None and self.conversation else nullcontext()
        with lock:
            trace = TurnTrace(self._trace_path())

            def auto_compact(end: int) -> ContextSummary | None:
                try:
                    with trace.span("compact", automatic=True, message_count=end):
                        summary = self._summarize(messages, end, record_usage, is_cancelled, trace)
                except (LLMError, OSError):
                    if on_compaction is not None:
                        on_compaction(tr("Автосжатие не удалось. Продолжаю с обычным окном контекста.",
                                         "Automatic compaction failed. Continuing with the regular context window."))
                    return None
                persist(checkpoint_state(), summary)
                if on_compaction is not None:
                    on_compaction(tr("История автоматически сжата.", "Conversation compacted automatically."))
                return summary

            with trace.span("turn", message_index=message_index, project=self.project_path,
                            continued=continuing, stopped=stop, **self._trace_metadata()):
                if stop:
                    for call in pending_tool_calls(messages):
                        unknown = pending is not None and call.id == pending.running_tool_id
                        messages.append({
                            "role": "tool", "tool_call_id": call.id,
                            "content": (
                                tr("Вызов прервался, результат неизвестен.", "The call was interrupted; its outcome is unknown.")
                                if unknown else tr("Пользователь остановил ход до запуска.", "The user stopped the turn before execution.")
                            ),
                        })
                    answer = tr("Незавершённый ход остановлен.", "The unfinished turn was stopped.")
                    messages.append({"role": "assistant", "content": answer})
                    persist(None, self.summary)
                    return answer
                if skip and pending is not None:
                    calls = pending_tool_calls(messages)
                    if not calls or calls[0].id != pending.running_tool_id:
                        raise ValueError(tr("Не удалось восстановить прерванный вызов.",
                                            "Could not restore the interrupted tool call."))
                    messages.append({
                        "role": "tool", "tool_call_id": calls[0].id,
                        "content": tr(
                            "Выполнение прервалось, результат неизвестен. Пользователь пропустил вызов. "
                            "Не повторяй его без отдельной просьбы и не считай его успешным.",
                            "Execution was interrupted and the outcome is unknown. The user skipped this call. "
                            "Do not repeat it without a separate request or report it as successful.",
                        ),
                    })
                    tool_statuses[str(len(messages) - 1)] = "unknown"
                checkpoint(None, None)
                try:
                    answer = run_agent(
                        self.llm, self._system_for_request, messages, self.tools,
                        max_tokens=self.max_tokens, context_limit=self.context_limit, summary=self.summary,
                        on_reasoning=on_reasoning, on_text_delta=on_text_delta, on_tool_call=on_tool_call,
                        on_tool_result=on_tool_result, approve_tool_call=approve_tool_call, on_usage=record_usage,
                        on_checkpoint=checkpoint, is_cancelled=is_cancelled, trace=trace,
                        auto_compact=auto_compact if self.compaction_enabled else None,
                        turn_input=turn_input, poll_input=poll_input, on_steering=on_steering,
                        current_turn_start=message_index,
                    )
                except (KeyboardInterrupt, LLMError, URLError):
                    if turn_input is not None:
                        queued = turn_input.close()
                        if queued and self.pending_turn is not None:
                            messages[:] = self.messages
                            persist(replace(self.pending_turn, queued_input=queued), self.summary)
                    raise
                persist(None, self.summary)
        return answer

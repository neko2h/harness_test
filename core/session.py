"""История разговора и запуск одного хода агента."""

from collections.abc import Callable, Iterator

from .agent_loop import ToolStatus, run_agent
from .compaction import compact_messages
from .context_window import ContextSummary
from .conversations import Conversation, ConversationStore
from .history_search import search_messages
from .llm import LLM, ToolCall
from .tool_spec import Tool, make_tool
from .usage import TokenUsage, TurnUsage


class AgentSession:
    def __init__(
        self, llm: LLM, system: str, tools: list[Tool], *,
        max_tokens: int = 1024, store: ConversationStore | None = None, context_limit: int | None = None,
        compaction_enabled: bool = True,
    ):
        self.llm = llm
        self.system = system
        self.tools = [
            *tools,
            make_tool(
                self.search_history,
                "Ищет буквальный текст в полной истории текущей беседы, включая сжатые ходы. "
                "Используй, когда нужна конкретная деталь из более ранних сообщений.",
                params={"query": "Фраза, имя файла, идентификатор или фрагмент ошибки. Регистр не учитывается."},
            ),
        ]
        self.max_tokens = max_tokens
        self.context_limit = context_limit
        self.compaction_enabled = compaction_enabled
        self.summary: ContextSummary | None = None
        self.messages: list[dict] = []
        self.turn_usage: list[TurnUsage] = []
        self.model_calls = 0
        self.store = store
        self.conversation: Conversation | None = None
        self.resume_entries: list[Conversation] | None = None

    def list_conversations(self) -> list[Conversation]:
        self.resume_entries = self.store.list() if self.store is not None else []
        return self.resume_entries

    def resume(self, number: int) -> str:
        entries = self.resume_entries or self.list_conversations()
        if self.store is None or not entries:
            raise ValueError("Сохранённых бесед пока нет.")
        if not 1 <= number <= len(entries):
            raise ValueError(f"Укажи номер беседы от 1 до {len(entries)}.")
        self.conversation, self.messages, self.turn_usage, self.summary = self.store.load(entries[number - 1].id)
        return f"Продолжаем беседу «{self.conversation.title}»."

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
                return "Сохранённых бесед пока нет.", False
            lines = ["Продолжить беседу: /resume <номер>"]
            lines.extend(entry.label(number) for number, entry in enumerate(entries, start=1))
            return "\n".join(lines), False

        try:
            number = int(command[1])
        except ValueError as exc:
            raise ValueError("Укажи номер беседы, например /resume 2.") from exc
        return self.resume(number), True

    def transcript(self) -> Iterator[tuple[str, str]]:
        for message in self.messages:
            role = message["role"]
            if role in {"user", "assistant"} and (content := message.get("content")):
                yield "Ты" if role == "user" else "Агент", content

    def search_history(self, query: str) -> str:
        return search_messages(self.messages, query)

    def search_command(self, text: str) -> str | None:
        command = text.split(maxsplit=1)
        if not command or command[0] != "/search":
            return None
        return self.search_history(command[1] if len(command) == 2 else "")

    def compact(
        self, *, on_usage: Callable[[TokenUsage | None], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> str:
        if not self.compaction_enabled:
            return "Для сжатия беседы нужен режим DeepSeek."
        previous = self.summary
        start = previous.message_count if previous is not None else 0
        # Последний завершённый ход остаётся в контексте дословно.
        end = next(
            (index for index in range(len(self.messages) - 1, start, -1) if self.messages[index]["role"] == "user"),
            start,
        )
        if end == start:
            return "Нечего сжимать. Для сводки нужен хотя бы один ход перед последним."

        text = compact_messages(
            self.llm, self.messages[start:end], previous.text if previous is not None else "",
            context_limit=self.context_limit or 200_000,
            on_usage=lambda usage: self._report_usage(usage, on_usage),
            is_cancelled=is_cancelled,
        )
        if is_cancelled is not None and is_cancelled():
            raise KeyboardInterrupt
        summary = ContextSummary(end, text)
        if self.store is not None:
            self.conversation = self.store.save(self.conversation, self.messages, self.turn_usage, summary=summary)
        self.summary = summary
        return "Сводка обновлена. Последний ход сохранён в контексте целиком."

    def _report_usage(
        self, usage: TokenUsage | None, callback: Callable[[TokenUsage | None], None] | None,
    ) -> None:
        self.model_calls += 1
        if callback is not None:
            callback(usage)

    def send(
        self,
        text: str,
        *,
        on_reasoning: Callable[[str], None] | None = None,
        on_tool_call: Callable[[ToolCall], None] | None = None,
        on_tool_result: Callable[[ToolCall, ToolStatus, str], None] | None = None,
        approve_tool_call: Callable[[ToolCall], bool] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        on_usage: Callable[[TokenUsage | None], None] | None = None,
    ) -> str:
        requests: list[TokenUsage | None] = []

        def record_usage(usage: TokenUsage | None) -> None:
            requests.append(usage)
            self._report_usage(usage, on_usage)

        message_index = len(self.messages)
        previous_usage = self.turn_usage
        messages = [*self.messages, {"role": "user", "content": text}]

        def checkpoint() -> None:
            turn_usage = [*previous_usage, TurnUsage(message_index, requests.copy())]
            if self.store is not None:
                self.conversation = self.store.save(self.conversation, messages, turn_usage, summary=self.summary)
            self.messages = messages.copy()
            self.turn_usage = turn_usage

        answer = run_agent(
            self.llm, self.system, messages, self.tools,
            max_tokens=self.max_tokens, context_limit=self.context_limit, summary=self.summary,
            on_reasoning=on_reasoning, on_tool_call=on_tool_call,
            on_tool_result=on_tool_result, approve_tool_call=approve_tool_call, on_usage=record_usage,
            on_round_complete=checkpoint, is_cancelled=is_cancelled,
        )

        if is_cancelled is not None and is_cancelled():
            raise KeyboardInterrupt
        checkpoint()
        return answer

"""Интерактивный терминал со сворачиваемыми рассуждениями и вызовами инструментов."""

import asyncio
import json
import re
from threading import Event, Thread

from rich.markdown import Markdown
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widget import Widget
from textual.widgets import Collapsible, Input, Static

from .llm import ToolCall
from .session import AgentSession


TERMINAL_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


class AgentTerminal(App[None]):
    CSS = """
    Screen:inline { height: 85vh; border: none; }
    #status { height: 1; padding: 0 1; color: $text-muted; }
    #chat { height: 1fr; padding: 0 1; }
    #prompt { margin: 0 1; }
    .message { height: auto; margin-bottom: 1; }
    .tool CollapsibleTitle, .tool Static { color: #fbbf24; }
    .reasoning CollapsibleTitle, .reasoning Static { color: #9ca3af; }
    .error { color: #fda4af; }
    """
    BINDINGS = [Binding("ctrl+c", "interrupt", "Прервать", priority=True)]
    ENABLE_COMMAND_PALETTE = False

    def __init__(self, session: AgentSession, mode: str):
        super().__init__()
        self.session = session
        self.mode = f"Агент · {mode} · /exit — выход"
        self.turn: Event | None = None
        self.approval: asyncio.Future[bool] | None = None
        self.active_tool: Collapsible | None = None
        self.prompt = Input(placeholder="Ты ›", id="prompt")
        self.status = Static(self.mode, markup=False, id="status")
        self.chat = VerticalScroll(id="chat")

    def compose(self) -> ComposeResult:
        yield self.status
        yield self.chat
        yield self.prompt

    def on_mount(self) -> None:
        self.prompt.focus()

    def append(self, *widgets: Widget) -> None:
        self.chat.mount(*widgets)
        self.chat.scroll_end(animate=False)

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        self.prompt.clear()
        if text == "/exit":
            await self.action_quit()
            return
        if self.approval is not None:
            self.resolve_approval(text.casefold() in {"y", "yes", "д", "да"})
            return
        if not text or self.turn is not None:
            return

        self.append(Static(Text(f"Ты › {TERMINAL_CONTROLS.sub('', text)}", style="bold"), classes="message"))
        self.prompt.disabled = True
        self.status.update("Выполняется запрос…")
        self.turn = Event()
        Thread(target=self.run_turn, args=(text, self.turn), daemon=True).start()

    async def ask_approval(self, call: ToolCall) -> bool:
        approval = asyncio.get_running_loop().create_future()
        self.approval = approval
        self.status.update(f"Разрешить {call.name}? [y/N]")
        self.prompt.placeholder = "y или да — разрешить · Enter — отказать"
        self.prompt.disabled = False
        self.prompt.focus()
        return await approval

    def resolve_approval(self, allowed: bool) -> None:
        approval, self.approval = self.approval, None
        if approval is not None and not approval.done():
            self.prompt.disabled = True
            self.status.update("Выполняется запрос…")
            approval.set_result(allowed)

    def action_interrupt(self) -> None:
        if self.turn is None:
            self.exit()
            return
        self.turn.set()
        self.resolve_approval(False)
        self.status.update("Остановка запроса…")

    async def action_quit(self) -> None:
        if self.turn is not None:
            self.turn.set()
        self.resolve_approval(False)
        await super().action_quit()

    def show_reasoning(self, text: str) -> None:
        self.append(Collapsible(Static(Text(TERMINAL_CONTROLS.sub("", text))), title="Рассуждения", classes="reasoning"))

    def show_tool(self, call: ToolCall) -> None:
        arguments = json.dumps(call.arguments, ensure_ascii=False)
        name = TERMINAL_CONTROLS.sub("", call.name)
        self.active_tool = Collapsible(
            Static(Text(f"{name}({arguments})")), title=f"Инструмент · {name}", classes="tool",
        )
        self.append(self.active_tool)

    def show_tool_result(self, _call: ToolCall, status: str, size: int) -> None:
        summary = f"успешно, символов: {size}" if status == "ok" else {"denied": "отказ", "error": "ошибка"}[status]
        if self.active_tool is not None:
            self.active_tool.title += f" → {summary}"
            self.active_tool = None

    def finish_turn(self, answer: str, error: bool) -> None:
        answer = TERMINAL_CONTROLS.sub("", answer)
        if error:
            self.append(Static(Text(answer), classes="message error"))
        else:
            self.append(Static(Text("Агент", style="bold")), Static(Markdown(answer), classes="message"))
        self.turn = None
        self.active_tool = None
        self.status.update(self.mode)
        self.prompt.placeholder = "Ты ›"
        self.prompt.disabled = False
        self.prompt.focus()

    def run_turn(self, text: str, cancel: Event) -> None:
        previous_messages = self.session.messages

        def relay(callback, *args):
            if cancel.is_set():
                raise KeyboardInterrupt
            return self.call_from_thread(callback, *args)

        try:
            answer = self.session.send(
                text,
                on_reasoning=lambda reasoning: relay(self.show_reasoning, reasoning),
                on_tool_call=lambda call: relay(self.show_tool, call),
                on_tool_result=lambda call, status, size: relay(self.show_tool_result, call, status, size),
                approve_tool_call=lambda call: relay(self.ask_approval, call),
            )
        except KeyboardInterrupt:
            answer, error = "Запрос остановлен.", True
        except Exception as exc:
            answer, error = f"Ошибка\n{exc}", True
        else:
            error = False
        if cancel.is_set():
            self.session.messages = previous_messages
            answer, error = "Запрос остановлен.", True
        if self.is_running:
            self.call_from_thread(self.finish_turn, answer, error)

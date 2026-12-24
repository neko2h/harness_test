"""Интерактивный терминал со сворачиваемыми рассуждениями и вызовами инструментов."""

import asyncio
import json
import re
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from typing import Literal

from rich.markdown import Markdown
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.widget import Widget
from textual.widgets import Collapsible, Input, OptionList, Static

from .approvals import ApprovalChoice, TurnApprovals, parse_approval
from .context_settings import CONTEXT_LIMITS, ContextSettings
from .display_settings import DisplaySettings
from .llm import ToolCall
from .session import AgentSession
from .usage import TokenUsage, format_turn_time, format_turn_usage


TERMINAL_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


class AgentTerminal(App[None]):
    CSS = """
    Screen:inline { height: 85vh; border: none; }
    #status { height: 1; padding: 0 1; color: $text-muted; }
    #chat { height: 1fr; padding: 0 1; }
    #commands { height: auto; margin: 0 1; padding: 0 2; background: $surface; }
    #picker { height: auto; margin: 0 1; background: $surface; }
    #picker-hint { height: 1; padding: 0 2; color: $text-muted; }
    #picker-options { height: auto; max-height: 10; border: blank; }
    #prompt { margin: 0 1; }
    #prompt:focus { border: blank; }
    #approval-reason { height: auto; margin: 0 1; padding: 0 2; color: $text-muted; }
    #token-usage { height: auto; margin: 0 1; padding: 0 2; color: $text-muted; }
    .message { height: auto; margin-bottom: 1; }
    .tool CollapsibleTitle, .tool Static { color: #fbbf24; }
    .reasoning CollapsibleTitle, .reasoning Static { color: #9ca3af; }
    .error { color: #fda4af; }
    .turn-time { height: auto; margin-bottom: 1; color: $text-muted; }
    """
    BINDINGS = [
        Binding("ctrl+c", "interrupt", "Прервать", priority=True),
        Binding("up", "move_command(-1)", show=False, priority=True),
        Binding("down", "move_command(1)", show=False, priority=True),
        Binding("tab", "complete_command", show=False, priority=True),
        Binding("escape", "close_picker", show=False, priority=True),
        Binding("escape", "hide_commands", show=False, priority=True),
    ]
    ENABLE_COMMAND_PALETTE = False

    def __init__(
        self, session: AgentSession, mode: str, *, commands: tuple[tuple[str, str], ...] = (),
        settings: DisplaySettings | None = None,
        context_settings: ContextSettings | None = None,
        workspace: Path | None = None,
    ):
        super().__init__()
        self.session = session
        self.settings = settings
        self.context_settings = context_settings
        self.workspace = workspace
        self.mode = f"Агент · {mode} · /resume — беседы · /exit — выход"
        self.turn: Event | None = None
        self.approval: asyncio.Future[ApprovalChoice] | None = None
        self.active_tool: Collapsible | None = None
        self.active_tool_result: Static | None = None
        self.prompt = Input(placeholder="Ты ›", id="prompt")
        self.approval_reason = Static(id="approval-reason", markup=False)
        self.approval_reason.display = False
        self.usage_status = Static(id="token-usage", markup=False)
        self.usage_status.display = False
        self.last_turn_usage: list[TokenUsage | None] = []
        self.status = Static(self.mode, markup=False, id="status")
        self.chat = VerticalScroll(id="chat")
        self.commands = (
            ("/compact", "Сжать старые ходы беседы"),
            ("/search", "Найти текст в беседе"),
            ("/exit", "Выйти из чата"),
            *commands,
        )
        if settings is not None:
            self.commands = (("/display", "Переключить показ токенов"), *self.commands)
        if context_settings is not None:
            self.commands = (("/limit", "Выбрать лимит контекста"), *self.commands)
        if session.store is not None:
            self.commands = (("/resume", "Выбрать сохранённую беседу"), *self.commands)
        self.command_menu = Static(id="commands")
        self.command_menu.display = False
        self.command_matches: list[tuple[str, str]] = []
        self.command_selection = 0
        self.picker_kind: Literal["resume", "limit"] | None = None
        self.picker_hint = Static(id="picker-hint", markup=False)
        self.picker_options = OptionList(id="picker-options")
        self.picker = Vertical(self.picker_hint, self.picker_options, id="picker")
        self.picker.display = False

    def compose(self) -> ComposeResult:
        yield self.status
        yield self.chat
        yield self.command_menu
        yield self.picker
        yield self.approval_reason
        yield self.prompt
        yield self.usage_status

    def on_mount(self) -> None:
        self.prompt.focus()

    def append(self, *widgets: Widget) -> None:
        self.chat.mount(*widgets)
        self.chat.scroll_end(animate=False)

    def on_input_changed(self, event: Input.Changed) -> None:
        value = event.value
        self.command_matches = [
            (name, description) for name, description in self.commands
            if name.startswith(value) and name != value
        ] if self.turn is None and value.startswith("/") else []
        self.command_selection = 0
        self.render_commands()

    def render_commands(self) -> None:
        self.command_menu.display = bool(self.command_matches)
        rows = []
        for index, (name, description) in enumerate(self.command_matches):
            selected = index == self.command_selection
            row = Text()
            row.append("› " if selected else "  ")
            row.append(name, style="bold")
            row.append(f"  {description}", style="dim")
            rows.append(row)
        self.command_menu.update(Text("\n").join(rows))

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "close_picker":
            return self.picker.display
        if action in {"move_command", "complete_command", "hide_commands"}:
            return self.prompt.has_focus and bool(self.command_matches)
        return super().check_action(action, parameters)

    def action_move_command(self, offset: int) -> None:
        self.command_selection = (self.command_selection + offset) % len(self.command_matches)
        self.render_commands()

    def action_complete_command(self) -> None:
        name, _ = self.command_matches[self.command_selection]
        self.prompt.value = name
        self.prompt.cursor_position = len(name)
        self.action_hide_commands()

    def action_hide_commands(self) -> None:
        self.command_matches = []
        self.render_commands()

    def open_picker(
        self, kind: Literal["resume", "limit"], title: str, choices: list[Text], *, selected: int = 0,
    ) -> None:
        self.picker_kind = kind
        self.picker_hint.update(f"{title} · ↑↓ выбрать · Enter подтвердить · Esc закрыть")
        self.picker_options.clear_options().add_options(choices)
        self.picker.display = True
        self.picker_options.highlighted = selected
        self.prompt.disabled = True
        self.picker_options.focus()

    def action_close_picker(self) -> None:
        self.picker_kind = None
        self.picker.display = False
        self.prompt.disabled = False
        self.prompt.focus()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if self.command_matches and text != self.command_matches[self.command_selection][0]:
            self.action_complete_command()
            return
        self.prompt.clear()
        self.action_hide_commands()
        if text == "/exit":
            await self.action_quit()
            return
        if self.approval is not None:
            self.resolve_approval(parse_approval(text))
            return
        if not text or self.turn is not None:
            return

        search_result = self.session.search_command(text)
        if search_result is not None:
            self.append(Static(TERMINAL_CONTROLS.sub("", search_result), classes="message", markup=False))
            return
        if self.handle_limit(text) or self.handle_display(text) or await self.handle_resume(text):
            return

        self.append(Static(Text(f"Ты › {TERMINAL_CONTROLS.sub('', text)}", style="bold"), classes="message"))
        self.prompt.disabled = True
        self.status.update("Сжимаю историю…" if text == "/compact" else "Выполняется запрос…")
        self.turn = Event()
        Thread(target=self.run_turn, args=(text, self.turn), daemon=True).start()

    def handle_limit(self, text: str) -> bool:
        settings = self.context_settings
        if settings is None:
            return False
        if text == "/limit":
            labels = list(CONTEXT_LIMITS)
            self.open_picker(
                "limit", "Лимит контекста", [Text(label) for label in labels],
                selected=labels.index(settings.label),
            )
            return True
        try:
            notice = settings.handle_command(text)
        except (OSError, ValueError) as exc:
            self.append(Static(TERMINAL_CONTROLS.sub("", str(exc)), classes="message error", markup=False))
            return True
        if notice is None:
            return False
        self.session.context_limit = settings.limit
        self.append(Static(notice, classes="message", markup=False))
        return True

    def handle_display(self, text: str) -> bool:
        if self.settings is None:
            return False
        try:
            notice = self.settings.handle_command(text)
        except (OSError, ValueError) as exc:
            self.append(Static(Text(TERMINAL_CONTROLS.sub("", str(exc))), classes="message error"))
            return True
        if notice is None:
            return False
        self.refresh_usage_status()
        self.append(Static(notice, classes="message", markup=False))
        return True

    async def handle_resume(self, text: str) -> bool:
        try:
            if text == "/resume" and self.session.store is not None:
                entries = self.session.list_conversations()
                if entries:
                    choices = [
                        Text(TERMINAL_CONTROLS.sub("", entry.label(number)))
                        for number, entry in enumerate(entries, start=1)
                    ]
                    self.open_picker("resume", "Продолжить беседу", choices)
                else:
                    self.append(Static("Сохранённых бесед пока нет.", classes="message"))
                return True
            command = self.session.resume_command(text)
        except (OSError, ValueError) as exc:
            self.append(Static(Text(TERMINAL_CONTROLS.sub("", str(exc))), classes="message error"))
            return True
        if command is None:
            return False
        notice, resumed = command
        if resumed:
            await self.show_resumed_conversation(notice)
        return True

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list is not self.picker_options or not self.picker.display:
            return
        kind = self.picker_kind
        self.action_close_picker()
        if kind == "limit":
            label = list(CONTEXT_LIMITS)[event.option_index]
            self.handle_limit(f"/limit {label}")
        elif kind == "resume":
            await self.handle_resume(f"/resume {event.option_index + 1}")

    async def show_resumed_conversation(self, notice: str) -> None:
        self.last_turn_usage = self.session.last_saved_usage
        self.refresh_usage_status()
        await self.chat.remove_children()
        self.append(
            Static(Text(TERMINAL_CONTROLS.sub("", notice)), classes="message"),
            *(Static(
                Text(f"{label} › {TERMINAL_CONTROLS.sub('', content)}"), classes="message",
            ) for label, content in self.session.transcript()),
        )

    async def ask_approval(self, call: ToolCall, group: str | None) -> ApprovalChoice:
        approval = asyncio.get_running_loop().create_future()
        self.approval = approval
        options = "y/a/N" if group is not None else "y/N"
        self.status.update(f"Разрешить {call.name}? [{options}]")
        reason = TERMINAL_CONTROLS.sub("", f"Причина: {call.reason}")
        if group is not None:
            reason += f"\na — разрешить до конца хода: {group}"
        self.approval_reason.update(reason)
        self.approval_reason.display = True
        self.prompt.placeholder = (
            "y — один раз · a — группу до конца хода · Enter — отказать"
            if group is not None else "y или да — разрешить · Enter — отказать"
        )
        self.prompt.disabled = False
        self.prompt.focus()
        return await approval

    def resolve_approval(self, choice: ApprovalChoice) -> None:
        approval, self.approval = self.approval, None
        self.approval_reason.display = False
        if approval is not None and not approval.done():
            self.prompt.disabled = True
            self.status.update("Выполняется запрос…")
            approval.set_result(choice)

    def action_interrupt(self) -> None:
        if self.turn is None:
            self.exit()
            return
        self.turn.set()
        self.resolve_approval("deny")
        self.status.update("Остановка запроса…")

    async def action_quit(self) -> None:
        if self.turn is not None:
            self.turn.set()
        self.resolve_approval("deny")
        await super().action_quit()

    def show_reasoning(self, text: str) -> None:
        self.append(Collapsible(Static(Text(TERMINAL_CONTROLS.sub("", text))), title="Рассуждения", classes="reasoning"))

    def show_tool(self, call: ToolCall) -> None:
        tool_arguments = call.tool_arguments
        arguments = json.dumps(tool_arguments if tool_arguments is not None else call.arguments, ensure_ascii=False)
        name = TERMINAL_CONTROLS.sub("", call.name)
        reason = TERMINAL_CONTROLS.sub("", call.reason or "Причина не указана.")
        self.active_tool_result = Static(markup=False)
        self.active_tool_result.display = False
        self.active_tool = Collapsible(
            Static(Text(f"{name}({arguments})\nПричина: {reason}")), self.active_tool_result,
            title=f"Инструмент · {name}", classes="tool",
        )
        self.append(self.active_tool)

    def show_tool_result(self, _call: ToolCall, status: str, result: str) -> None:
        summary = f"успешно, символов: {len(result)}" if status == "ok" else {"denied": "отказ", "error": "ошибка"}[status]
        if self.active_tool_result is not None:
            self.active_tool_result.update(TERMINAL_CONTROLS.sub("", result))
            self.active_tool_result.display = bool(result)
            self.active_tool_result = None
        if self.active_tool is not None:
            self.active_tool.title += f" → {summary}"
            self.active_tool = None

    def refresh_usage_status(self) -> None:
        usage_label = format_turn_usage(
            self.last_turn_usage,
            total_calls=self.session.model_calls,
            show_tokens=self.settings is None or self.settings.show_tokens,
        )
        self.usage_status.display = usage_label is not None
        if usage_label is not None:
            self.usage_status.update(usage_label)

    def finish_turn(self, answer: str, error: bool, usage: list[TokenUsage | None], timing: str) -> None:
        answer = TERMINAL_CONTROLS.sub("", answer)
        if usage:
            self.last_turn_usage = usage
            self.refresh_usage_status()
        if error:
            self.append(Static(Text(answer), classes="message error"))
        else:
            self.append(Static(Text("Агент", style="bold")), Static(Markdown(answer), classes="message"))
        self.append(Static(timing, classes="turn-time", markup=False))
        self.turn = None
        self.active_tool = None
        self.active_tool_result = None
        self.status.update(self.mode)
        self.prompt.placeholder = "Ты ›"
        self.prompt.disabled = False
        self.prompt.focus()

    def run_turn(self, text: str, cancel: Event) -> None:
        started_at = monotonic()
        usage: list[TokenUsage | None] = []

        def relay(callback, *args):
            if cancel.is_set():
                raise KeyboardInterrupt
            return self.call_from_thread(callback, *args)

        try:
            if text == "/compact":
                answer = self.session.compact(is_cancelled=cancel.is_set, on_usage=usage.append)
            else:
                answer = self.session.send(
                    text,
                    on_reasoning=lambda reasoning: relay(self.show_reasoning, reasoning),
                    on_tool_call=lambda call: relay(self.show_tool, call),
                    on_tool_result=lambda call, status, result: relay(self.show_tool_result, call, status, result),
                    approve_tool_call=TurnApprovals(
                        self.workspace, lambda call, group: relay(self.ask_approval, call, group),
                    ),
                    is_cancelled=cancel.is_set,
                    on_usage=usage.append,
                )
        except KeyboardInterrupt:
            answer, error = "Запрос остановлен.", True
        except Exception as exc:
            answer, error = f"Ошибка\n{exc}", True
        else:
            error = False
        if self.is_running:
            self.call_from_thread(self.finish_turn, answer, error, usage, format_turn_time(started_at))

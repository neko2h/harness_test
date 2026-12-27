"""Interactive terminal with collapsible reasoning and tool calls."""

import asyncio
import json
import re
from contextvars import copy_context
from itertools import cycle
from threading import Event, Thread
from time import monotonic
from typing import Literal

from rich.markdown import Markdown
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Vertical, VerticalScroll
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Collapsible, Input, OptionList, Static

from .approvals import ApprovalChoice, TurnApprovals, explicit_approval
from .context_settings import CONTEXT_LIMITS, ContextSettings
from .display_settings import DisplaySettings
from .llm import DeepSeekLLM, ScriptedLLM, ToolCall
from .localization import COMMAND_LABELS, LANGUAGES, LANGUAGE_LABELS, LocaleSettings, format_tool_status, tr
from .model_settings import MODEL_IDS, MODEL_NAMES, ModelSettings
from .reasoning_settings import EFFORT_LEVELS, ReasoningSettings
from .session import AgentSession
from .turn_input import TurnInput
from .usage import TokenUsage, format_turn_time, format_turn_usage


TERMINAL_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
PIG_FRAMES = (
    r"""        .-----------.
  @~---/             \  /\
      (               \/  \__
       \____    ____    o (oo)
          |_|  |_|  `-----'
                          \____/""",
    r"""        .-----------.
  @~---/             \  /\
      (               \/  \
       \____    ____     o \_
          |_|  |_|  `----._(oo)
                          \____/""",
)


WELCOME_PIG = """⠀⢠⣤⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣤⡄
⠀⢸⡏⣻⣆⠀⠀⠀⢀⣀⣀⣀⣀⣀⣀⡀⠀⠀⠀⣰⣟⢹⡇
⠀⠈⣧⢱⠙⢷⡒⠋⠉⠉⠉⠉⠉⠉⠉⠉⠙⢒⡾⠋⡎⣼⠁
⠀⠀⣿⠀⠋⠁⢀⣀⠀⠀⠀⠀⠀⠀⠀⠀⣀⡀⠈⠙⠀⣿
⠀⣰⠏⠀⠀⠀⢿⣿⠇⠀⠀⠀⠀⠀⠀⠸⣿⡿⠀⠀⠀⠹⣆
⠀⢿⡀⠀⠀⠀⠀⢀⡴⢶⠛⠛⠛⠛⡶⢦⡀⠀⠀⠀⠀⢀⡿
⠀⠸⣧⡀⠀⠀⠀⠻⣄⣙⠁⠀⠀⠈⣋⣠⠟⠀⠀⠀⢀⣼⠇
⠀⠀⠀⠙⠷⠤⣀⣀⠈⠉⠛⠛⠛⠛⠉⠁⣀⣀⠤⠾⠋
⠀⠀⠀⠀⠀⠀⠀⠈⠉⠙⠒⠲⠒⠒⠉⠉⠁

⠀⠀⣴⠶⢦⡀ ⠶⣿⠶ ⣿⣄⠀⣿ ⣿⠀⣴⠋
⠀⠀⣿⠀⢸⡇ ⠀⣿⠀ ⣿⠻⣄⣿ ⣿⡶⣯⠀
⠀⠀⠻⠶⠞⠀ ⠶⣿⠶ ⣿⠀⠻⣿ ⣿⠀⠻⣦"""
SNOUT_RAISED = """⠀⢿⡀⠀⠀⠀⠀⢀⡴⢶⠛⠛⠛⠛⡶⢦⡀⠀⠀⠀⠀⢀⡿
⠀⠸⣧⡀⠀⠀⠀⠻⣄⣙⠁⠀⠀⠈⣋⣠⠟⠀⠀⠀⢀⣼⠇
⠀⠀⠀⠙⠷⠤⣀⣀⠈⠉⠛⠛⠛⠛⠉⠁⣀⣀⠤⠾⠋"""
SNOUT_LOWERED = """⠀⢿⡀⠀⠀⠀⠀⠀⣠⣤⠶⠶⠶⠶⣤⣄⠀⠀⠀⠀⠀⢀⡿
⠀⠸⣧⡀⠀⠀⠀⢾⡁⠺⠂⠀⠀⠐⠗⢈⡷⠀⠀⠀⢀⣼⠇
⠀⠀⠀⠙⠷⠤⣀⣀⠙⠛⠶⠶⠶⠶⠛⠋⣀⣀⠤⠾⠋"""


def welcome_pig(*, blinking: bool = False, lowered: bool = False) -> Text:
    art = WELCOME_PIG
    if lowered:
        art = art.replace(SNOUT_RAISED, SNOUT_LOWERED)
    if blinking:
        art = art.replace(
            "⠀⠀⣿⠀⠋⠁⢀⣀⠀⠀⠀⠀⠀⠀⠀⠀⣀⡀⠈⠙⠀⣿",
            "⠀⠀⣿⠀⠋⠁⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⠙⠀⣿",
        ).replace("⢿⣿⠇", "⠉⠉⠁").replace("⠸⣿⡿", "⠈⠉⠉")
    return Text(art, no_wrap=True, overflow="crop")


class AgentTerminal(App[None]):
    CSS = """
    Screen:inline { height: 85vh; border: none; }
    #welcome { height: 1fr; align: center middle; }
    #welcome-pig { width: auto; height: auto; color: #ca9ba9; }
    #chat { height: 1fr; padding: 0 1; }
    #commands { height: auto; margin: 0 1; padding: 0 2; background: $surface; }
    #picker { height: auto; margin: 0 1; background: $surface; }
    #picker-hint { height: 1; padding: 0 2; color: $text-muted; }
    #picker-options { height: auto; max-height: 10; border: blank; }
    #prompt { margin: 0 1; }
    #prompt:focus { border: blank; }
    #status { height: auto; margin: 0 1; padding: 0 2; color: $text-muted; }
    #approval-reason { height: auto; margin: 0 1; padding: 0 2; color: $text-muted; }
    #model-status, #token-usage { height: auto; margin: 0 1; padding: 0 2; color: $text-muted; }
    .message { height: auto; margin-bottom: 1; }
    .tool CollapsibleTitle, .tool Static { color: #fbbf24; }
    .reasoning CollapsibleTitle, .reasoning Static { color: #9ca3af; }
    .error { color: #fda4af; }
    .turn-time { height: auto; margin-bottom: 1; color: $text-muted; }
    """
    BINDINGS = [
        Binding("ctrl+c", "interrupt", show=False, priority=True),
        Binding("up", "move_command(-1)", show=False, priority=True),
        Binding("down", "move_command(1)", show=False, priority=True),
        Binding("tab", "complete_command", show=False, priority=True),
        Binding("escape", "close_picker", show=False, priority=True),
        Binding("escape", "hide_commands", show=False, priority=True),
    ]
    ENABLE_COMMAND_PALETTE = False

    def __init__(
        self, session: AgentSession, *, commands: tuple[str, ...] = (),
        settings: DisplaySettings | None = None,
        context_settings: ContextSettings | None = None,
        reasoning_settings: ReasoningSettings | None = None,
        locale_settings: LocaleSettings | None = None,
        model_settings: ModelSettings | None = None,
    ):
        super().__init__()
        self.session = session
        self.settings = settings
        self.context_settings = context_settings
        self.reasoning_settings = reasoning_settings
        self.locale_settings = locale_settings
        self.model_settings = model_settings
        if locale_settings is not None:
            locale_settings.activate()
        self.turn: Event | None = None
        self.turn_input: TurnInput | None = None
        self.approval: asyncio.Future[ApprovalChoice] | None = None
        self.active_tool: Collapsible | None = None
        self.active_tool_result: Static | None = None
        self.streaming_answer: Static | None = None
        self.streamed_parts: list[str] = []
        self.prompt = Input(placeholder=tr("Ты ›", "You ›"), id="prompt")
        self.approval_reason = Static(id="approval-reason", markup=False)
        self.approval_reason.display = False
        self.model_status = Static(id="model-status", markup=False)
        self.refresh_model_status()
        self.usage_status = Static(id="token-usage", markup=False)
        self.usage_status.display = False
        self.last_turn_usage: list[TokenUsage | None] = []
        self.status = Static(markup=False, id="status")
        self.status.display = False
        self.status_timer: Timer | None = None
        self.spinning_status: str | None = None
        self.spinner = cycle(("|", "/", "-", "\\"))
        self.pig_frames = cycle((PIG_FRAMES[0], PIG_FRAMES[0], PIG_FRAMES[1], PIG_FRAMES[1]))
        open_eyes = welcome_pig()
        lowered = welcome_pig(lowered=True)
        blink = welcome_pig(blinking=True, lowered=True)
        self.welcome_frames = cycle((open_eyes, open_eyes, lowered, lowered, blink, lowered))
        self.welcome_art = Static(next(self.welcome_frames), id="welcome-pig", markup=False)
        self.welcome = Container(self.welcome_art, id="welcome")
        self.welcome_timer: Timer | None = None
        self.chat = VerticalScroll(id="chat")
        self.chat.display = False
        self.commands = ("/new", "/compact", "/search", "/exit", *commands)
        if settings is not None:
            self.commands = ("/display", *self.commands)
        if context_settings is not None:
            self.commands = ("/limit", *self.commands)
        if reasoning_settings is not None:
            self.commands = ("/reasoning", "/effort", *self.commands)
        if session.store is not None:
            self.commands = ("/resume", "/continue", *self.commands)
        if locale_settings is not None:
            self.commands = ("/settings", *self.commands)
        if model_settings is not None:
            self.commands = ("/model", *self.commands)
        self.command_menu = Static(id="commands")
        self.command_menu.display = False
        self.command_matches: list[tuple[str, str]] = []
        self.command_selection = 0
        self.picker_kind: Literal["resume", "limit", "reasoning", "effort", "settings", "model"] | None = None
        self.picker_hint = Static(id="picker-hint", markup=False)
        self.picker_options = OptionList(id="picker-options")
        self.picker = Vertical(self.picker_hint, self.picker_options, id="picker")
        self.picker.display = False

    def compose(self) -> ComposeResult:
        yield self.welcome
        yield self.chat
        yield self.command_menu
        yield self.picker
        yield self.status
        yield self.approval_reason
        yield self.prompt
        yield self.model_status
        yield self.usage_status

    def on_mount(self) -> None:
        self.status_timer = self.set_interval(0.12, self.advance_spinner, pause=True)
        self.welcome_timer = self.set_interval(0.28, self.advance_welcome)
        self.prompt.focus()

    def advance_welcome(self) -> None:
        self.welcome_art.update(next(self.welcome_frames))

    def set_status(self, text: str = "", *, spinning: bool = False) -> None:
        self.spinning_status = text if spinning else None
        self.status.display = bool(text)
        if spinning:
            self.advance_spinner()
            if self.status_timer is not None:
                self.status_timer.resume()
        else:
            if self.status_timer is not None:
                self.status_timer.pause()
            self.status.update(text)

    def advance_spinner(self) -> None:
        if self.spinning_status:
            self.status.update(f"{next(self.spinner)} {self.spinning_status}\n{next(self.pig_frames)}")

    def append(self, *widgets: Widget) -> None:
        if self.welcome.display:
            self.welcome.display = False
            self.chat.display = True
            if self.welcome_timer is not None:
                self.welcome_timer.stop()
                self.welcome_timer = None
        self.chat.mount(*widgets)
        self.chat.scroll_end(animate=False)

    def on_input_changed(self, event: Input.Changed) -> None:
        value = event.value
        self.command_matches = [
            (name, tr(*COMMAND_LABELS[name])) for name in self.commands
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
        self, kind: Literal["resume", "limit", "reasoning", "effort", "settings", "model"],
        title: str, choices: list[Text],
        *, selected: int = 0,
    ) -> None:
        self.picker_kind = kind
        controls = tr("↑↓ выбрать · Enter подтвердить · Esc закрыть", "↑↓ select · Enter confirm · Esc close")
        self.picker_hint.update(f"{title} · {controls}")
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
            choice = explicit_approval(text)
            if choice is not None:
                self.resolve_approval(choice)
            elif self.queue_steering(text):
                self.resolve_approval("deny")
            return
        if self.turn is not None:
            if text:
                self.queue_steering(text)
            return
        if not text:
            return

        if text == "/new":
            await self.show_conversation(self.session.new_conversation())
            return

        search_result = self.session.search_command(text)
        if search_result is not None:
            self.append(Static(TERMINAL_CONTROLS.sub("", search_result), classes="message", markup=False))
            return
        if (
            self.handle_settings(text) or self.handle_model(text) or self.handle_reasoning(text)
            or self.handle_limit(text) or self.handle_display(text)
            or await self.handle_resume(text)
        ):
            return

        self.start_turn(text)

    def start_turn(self, text: str) -> None:
        if text.split(maxsplit=1)[0] != "/continue":
            user_label = tr("Ты", "You")
            self.append(Static(Text(f"{user_label} › {TERMINAL_CONTROLS.sub('', text)}", style="bold"), classes="message"))
        self.turn_input = None if text == "/compact" or text.split() == ["/continue", "stop"] else TurnInput()
        self.prompt.disabled = self.turn_input is None
        if self.turn_input is not None:
            self.prompt.placeholder = tr("Уточнить задачу ›", "Update the task ›")
        status = (
            tr("Сжимаю историю…", "Summarizing conversation…")
            if text == "/compact" else tr("Выполняется запрос…", "Working…")
        )
        self.set_status(status, spinning=True)
        self.turn = Event()
        Thread(target=copy_context().run, args=(self.run_turn, text, self.turn, self.turn_input), daemon=True).start()

    def queue_steering(self, text: str) -> bool:
        if text.split(maxsplit=1)[0] in self.commands:
            self.append(Static(tr("Эта команда доступна после завершения хода.",
                                  "This command is available after the current turn."), classes="message"))
            return False
        if (
            self.turn_input is None or self.turn is None or self.turn.is_set()
            or not self.turn_input.submit(text)
        ):
            self.prompt.value = text
            return False
        self.append(Static(Text(f"{tr('Уточнение', 'Update')} › {TERMINAL_CONTROLS.sub('', text)}", style="bold"),
                           classes="message"))
        return True

    def handle_settings(self, text: str) -> bool:
        settings = self.locale_settings
        if settings is None:
            return False
        if text == "/settings":
            self.open_picker(
                "settings", tr("Язык интерфейса", "Interface language"),
                [Text(LANGUAGE_LABELS[language]) for language in LANGUAGES],
                selected=LANGUAGES.index(settings.language),
            )
            return True
        try:
            notice = settings.handle_command(text)
        except (OSError, ValueError) as exc:
            self.append(Static(Text(TERMINAL_CONTROLS.sub("", str(exc))), classes="message error"))
            return True
        if notice is None:
            return False
        self.prompt.placeholder = tr("Ты ›", "You ›")
        self.refresh_model_status()
        self.refresh_usage_status()
        self.append(Static(notice, classes="message", markup=False))
        return True

    def handle_model(self, text: str) -> bool:
        settings = self.model_settings
        if settings is None:
            return False
        if text == "/model":
            self.open_picker(
                "model", tr("Модель DeepSeek", "DeepSeek model"),
                [Text(MODEL_NAMES[model]) for model in MODEL_IDS],
                selected=MODEL_IDS.index(settings.model),
            )
            return True
        try:
            notice = settings.handle_command(text)
        except (OSError, ValueError) as exc:
            self.append(Static(Text(TERMINAL_CONTROLS.sub("", str(exc))), classes="message error"))
            return True
        if notice is None:
            return False
        self.refresh_model_status()
        self.append(Static(notice, classes="message", markup=False))
        return True

    def handle_reasoning(self, text: str) -> bool:
        settings = self.reasoning_settings
        if settings is None:
            return False
        if text == "/reasoning":
            self.open_picker(
                "reasoning", tr("Рассуждения", "Reasoning"),
                [Text(tr("Да", "Yes")), Text(tr("Нет", "No"))], selected=0 if settings.enabled else 1,
            )
            return True
        if text == "/effort":
            self.open_picker(
                "effort", tr("Уровень рассуждений", "Reasoning effort"), [Text(level) for level in EFFORT_LEVELS],
                selected=EFFORT_LEVELS.index(settings.effort),
            )
            return True
        try:
            notice = settings.handle_command(text)
        except (OSError, ValueError) as exc:
            self.append(Static(TERMINAL_CONTROLS.sub("", str(exc)), classes="message error", markup=False))
            return True
        if notice is None:
            return False
        self.refresh_model_status()
        self.append(Static(notice, classes="message", markup=False))
        return True

    def handle_limit(self, text: str) -> bool:
        settings = self.context_settings
        if settings is None:
            return False
        if text == "/limit":
            labels = list(CONTEXT_LIMITS)
            self.open_picker(
                "limit", tr("Лимит контекста", "Context limit"), [Text(label) for label in labels],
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
                    self.open_picker("resume", tr("Продолжить беседу", "Resume conversation"), choices)
                else:
                    self.append(Static(tr("Сохранённых бесед пока нет.", "No saved conversations yet."), classes="message"))
                return True
            command = self.session.resume_command(text)
        except (OSError, ValueError) as exc:
            self.append(Static(Text(TERMINAL_CONTROLS.sub("", str(exc))), classes="message error"))
            return True
        if command is None:
            return False
        notice, resumed = command
        if resumed:
            await self.show_conversation(notice)
            if self.session.can_auto_continue:
                self.start_turn("/continue")
        return True

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list is not self.picker_options or not self.picker.display:
            return
        kind = self.picker_kind
        self.action_close_picker()
        if kind == "limit":
            label = list(CONTEXT_LIMITS)[event.option_index]
            self.handle_limit(f"/limit {label}")
        elif kind == "reasoning":
            self.handle_reasoning(f"/reasoning {('да', 'нет')[event.option_index]}")
        elif kind == "effort":
            self.handle_reasoning(f"/effort {EFFORT_LEVELS[event.option_index]}")
        elif kind == "settings":
            self.handle_settings(f"/settings {LANGUAGES[event.option_index]}")
        elif kind == "model":
            self.handle_model(f"/model {MODEL_IDS[event.option_index]}")
        elif kind == "resume":
            await self.handle_resume(f"/resume {event.option_index + 1}")

    async def show_conversation(self, notice: str) -> None:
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
        if self.turn_input is not None and self.turn_input.has_pending():
            return "deny"
        approval = asyncio.get_running_loop().create_future()
        self.approval = approval
        options = "y/a/N" if group is not None else "y/N"
        self.set_status(tr(f"Разрешить {call.name}? [{options}]", f"Allow {call.name}? [{options}]"))
        reason = TERMINAL_CONTROLS.sub("", f"{tr('Причина', 'Reason')}: {call.reason}")
        if group is not None:
            reason += "\n" + tr(f"a — разрешить до конца хода: {group}", f"a — allow for this turn: {group}")
        self.approval_reason.update(reason)
        self.approval_reason.display = True
        self.prompt.placeholder = (
            tr("y — один раз · a — группу до конца хода · Enter — отказать · текст — уточнить",
               "y — once · a — allow group for this turn · Enter — deny · text — update")
            if group is not None else tr("y — разрешить · Enter — отказать · текст — уточнить",
                                         "y — allow · Enter — deny · text — update")
        )
        self.prompt.disabled = False
        self.prompt.focus()
        return await approval

    def resolve_approval(self, choice: ApprovalChoice) -> None:
        approval, self.approval = self.approval, None
        self.approval_reason.display = False
        if approval is not None and not approval.done():
            self.prompt.disabled = self.turn_input is None or (self.turn is not None and self.turn.is_set())
            self.prompt.placeholder = tr("Уточнить задачу ›", "Update the task ›")
            self.set_status(tr("Выполняется запрос…", "Working…"), spinning=True)
            approval.set_result(choice)

    def action_interrupt(self) -> None:
        if self.turn is None:
            self.exit()
            return
        self.turn.set()
        self.prompt.disabled = True
        self.resolve_approval("deny")
        self.set_status(tr("Остановка запроса…", "Stopping…"), spinning=True)

    async def action_quit(self) -> None:
        if self.turn is not None:
            self.turn.set()
        self.resolve_approval("deny")
        await super().action_quit()

    def show_reasoning(self, text: str) -> None:
        self.append(Collapsible(
            Static(Text(TERMINAL_CONTROLS.sub("", text))),
            title=tr("Рассуждения", "Reasoning"), classes="reasoning",
        ))

    def show_text_delta(self, text: str) -> None:
        self.streamed_parts.append(TERMINAL_CONTROLS.sub("", text))
        if self.streaming_answer is None:
            self.streaming_answer = Static(classes="message", markup=False)
            self.append(Static(Text(tr("Агент", "Agent"), style="bold")), self.streaming_answer)
        self.streaming_answer.update("".join(self.streamed_parts))
        self.chat.scroll_end(animate=False)

    def finish_stream(self, answer: str | None = None) -> bool:
        widget = self.streaming_answer
        if widget is None:
            return False
        widget.update(Markdown(answer if answer is not None else "".join(self.streamed_parts)))
        self.streaming_answer = None
        self.streamed_parts.clear()
        return True

    def show_tool(self, call: ToolCall) -> None:
        self.finish_stream()
        tool_arguments = call.tool_arguments
        arguments = json.dumps(tool_arguments if tool_arguments is not None else call.arguments, ensure_ascii=False)
        name = TERMINAL_CONTROLS.sub("", call.name)
        reason = TERMINAL_CONTROLS.sub("", call.reason or tr("Причина не указана.", "No reason provided."))
        self.active_tool_result = Static(markup=False)
        self.active_tool_result.display = False
        self.active_tool = Collapsible(
            Static(Text(f"{name}({arguments})\n{tr('Причина', 'Reason')}: {reason}")), self.active_tool_result,
            title=f"{tr('Инструмент', 'Tool')} · {name}", classes="tool",
        )
        self.append(self.active_tool)

    def show_tool_result(self, _call: ToolCall, status: str, result: str) -> None:
        summary = format_tool_status(status, len(result))
        if self.active_tool_result is not None:
            self.active_tool_result.update(TERMINAL_CONTROLS.sub("", result))
            self.active_tool_result.display = bool(result)
            self.active_tool_result = None
        if self.active_tool is not None:
            self.active_tool.title += f" → {summary}"
            self.active_tool = None

    def refresh_model_status(self) -> None:
        llm = self.session.llm
        self.model_status.display = isinstance(llm, (DeepSeekLLM, ScriptedLLM))
        if isinstance(llm, ScriptedLLM):
            self.model_status.update(tr("Сценарное демо", "Scripted demo"))
        elif isinstance(llm, DeepSeekLLM):
            label = MODEL_NAMES.get(llm.model, llm.model)
            settings = llm.reasoning
            if settings is not None:
                effort = settings.effort if settings.enabled else tr("без рассуждений", "reasoning off")
                label += f" · {effort}"
            self.model_status.update(label)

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
            self.finish_stream()
            self.append(Static(Text(answer), classes="message error"))
        elif not self.finish_stream(answer):
            self.append(Static(Text(tr("Агент", "Agent"), style="bold")), Static(Markdown(answer), classes="message"))
        self.append(Static(timing, classes="turn-time", markup=False))
        self.turn = None
        self.turn_input = None
        self.active_tool = None
        self.active_tool_result = None
        self.set_status()
        self.prompt.placeholder = tr("Ты ›", "You ›")
        self.prompt.disabled = False
        self.prompt.focus()

    def run_turn(self, text: str, cancel: Event, turn_input: TurnInput | None = None) -> None:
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
                    on_text_delta=lambda delta: relay(self.show_text_delta, delta),
                    on_tool_call=lambda call: relay(self.show_tool, call),
                    on_tool_result=lambda call, status, result: relay(self.show_tool_result, call, status, result),
                    approve_tool_call=TurnApprovals(
                        self.session.project_scope, lambda call, group: relay(self.ask_approval, call, group),
                    ),
                    is_cancelled=cancel.is_set,
                    on_usage=usage.append,
                    on_compaction=lambda notice: relay(self.append, Static(Text(notice), classes="message")),
                    turn_input=turn_input,
                    on_steering=lambda: relay(self.finish_stream),
                )
        except KeyboardInterrupt:
            answer, error = tr("Запрос остановлен.", "Request stopped."), True
        except Exception as exc:
            answer, error = f"{tr('Ошибка', 'Error')}\n{exc}", True
        else:
            error = False
        if turn_input is not None:
            turn_input.close()
        if self.is_running:
            self.call_from_thread(self.finish_turn, answer, error, usage, format_turn_time(started_at))

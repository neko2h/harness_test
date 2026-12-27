import io
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import main
from core.context_settings import ContextSettings
from core.conversations import ConversationStore, PendingTurn
from core.display_settings import DisplaySettings
from core.llm import DeepSeekLLM, Reply, ScriptedLLM
from core.localization import LocaleSettings
from core.model_settings import ModelSettings
from core.reasoning_settings import ReasoningSettings
from core.session import AgentSession
from core.terminal_ui import AgentTerminal
from core.usage import TokenUsage, format_turn_usage


class InterfaceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    async def test_textual_settings_picker_and_live_status(self):
        locale = LocaleSettings(self.root / "locale.json")
        model = ModelSettings(self.root / "model.json")
        reasoning = ReasoningSettings(self.root / "reasoning.json")
        display = DisplaySettings(self.root / "display.json")
        client = DeepSeekLLM("fake", reasoning=reasoning, model_settings=model)
        app = AgentTerminal(AgentSession(client, "", []), locale_settings=locale, model_settings=model,
                            reasoning_settings=reasoning, settings=display)
        async with app.run_test(size=(80, 24)) as pilot:
            async def submit(command):
                app.prompt.value = command
                await pilot.press("enter")

            self.assertEqual(app.model_status.region.y, app.prompt.region.bottom)
            self.assertEqual(str(app.model_status.render()), "DeepSeek V4.1 Flash · high")
            app.prompt.value = "/mo"
            await pilot.pause()
            self.assertIn("/model", [name for name, _ in app.command_matches])
            await submit("/model")
            await pilot.press("down", "enter")
            await submit("/effort max")
            self.assertEqual(str(app.model_status.render()), "DeepSeek V4 Pro · max")
            await submit("/settings en")
            await submit("/reasoning off")
            self.assertEqual(app.prompt.placeholder, "You ›")
            self.assertEqual(str(app.model_status.render()), "DeepSeek V4 Pro · reasoning off")
            await submit("/display off")
            self.assertFalse(display.show_tokens)
            self.assertTrue(app.model_status.display)
        self.assertEqual(ModelSettings(model.path).model, "deepseek-v4-pro")
        self.assertEqual(LocaleSettings(locale.path).language, "en")
        self.assertFalse(ReasoningSettings(reasoning.path).enabled)

    async def test_textual_resume_picker_continues_pending_request(self):
        store = ConversationStore(self.root / "state")
        entry = store.save(None, [{"role": "user", "content": "pending"}], [], pending_turn=PendingTurn(0))
        session = AgentSession(ScriptedLLM([Reply("finished")]), "", [], store=store)
        app = AgentTerminal(session)
        async with app.run_test() as pilot:
            app.prompt.value = "/resume"
            await pilot.press("enter", "enter")
            for _ in range(50):
                if app.turn is None:
                    break
                await pilot.pause(0.02)
            self.assertEqual(session.messages[-1]["content"], "finished")
        self.assertIsNone(store.load_state(entry.id)[-1])

    async def test_plain_cli_runs_demo_and_local_commands(self):
        output = io.StringIO()
        with (
            patch.object(main, "__file__", str(self.root / "main.py")),
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}),
            patch("sys.stdin.isatty", return_value=False),
            patch("builtins.input", side_effect=["/settings en", "/limit 400K", "hello", "/search hello", "/exit"]),
            redirect_stdout(output),
        ):
            main.main()
        self.assertIn("Context limit set to 400K", output.getvalue())
        self.assertIn("Demo commands:", output.getvalue())
        self.assertIn("Message 1 · You · hello", output.getvalue())
        self.assertEqual(ContextSettings(self.root / ".settings" / "context.json").limit, 400_000)

    async def test_textual_new_clears_transcript_and_usage_footer(self):
        store = ConversationStore(self.root / "state")
        agent = AgentSession(ScriptedLLM([Reply("previous answer", usage=TokenUsage(200, 30))]), "", [], store=store)
        agent.send("previous request")
        app = AgentTerminal(agent)
        async with app.run_test() as pilot:
            app.prompt.value = "/resume 1"
            await pilot.press("enter")
            self.assertTrue(app.usage_status.display)
            self.assertIn("previous answer", str(app.chat.children[-1].render()))
            app.prompt.value = "/ne"
            await pilot.pause()
            self.assertIn("/new", [name for name, _ in app.command_matches])
            app.prompt.value = "/new"
            await pilot.press("enter")
            self.assertEqual(len(app.chat.children), 1)
            self.assertFalse(app.usage_status.display)
            self.assertEqual(agent.messages, [])
            self.assertEqual(agent.model_calls, 1)
        self.assertEqual(len(store.list()), 1)

    async def test_plain_cli_new_preserves_language_and_separates_history(self):
        output = io.StringIO()
        commands = ["/settings en", "old prompt", "/new", "/search old prompt", "new prompt", "/resume 2", "/exit"]
        with (
            patch.object(main, "__file__", str(self.root / "main.py")),
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}),
            patch("sys.stdin.isatty", return_value=False),
            patch("builtins.input", side_effect=commands),
            redirect_stdout(output),
        ):
            main.main()
        self.assertIn("New conversation.", output.getvalue())
        self.assertIn("No matches in this conversation.", output.getvalue())
        self.assertIn("Resuming conversation “old prompt”.", output.getvalue())
        store = ConversationStore(self.root / "state")
        self.assertEqual([entry.title for entry in store.list()], ["new prompt", "old prompt"])

    async def test_usage_formats_k_units_cache_and_missing_calls(self):
        usage = format_turn_usage([None, TokenUsage(1600, 60, 1100)], total_calls=2000)
        for value in ("1.6k", "1.1k", "2k", "60"):
            self.assertIn(value, usage)
        self.assertNotIn("1.6k", format_turn_usage([TokenUsage(1600, 60)], total_calls=1, show_tokens=False))
        self.assertIsNone(format_turn_usage([], total_calls=0))

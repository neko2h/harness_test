import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import main
from core.context_window import compaction_boundary, select_context
from core.conversations import ConversationStore
from core.llm import Reply, ScriptedLLM, ToolCall
from core.session import AgentSession
from core.terminal_ui import AgentTerminal
from core.tool_spec import make_tool
from core.turn_input import TurnInput


class SteeringTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = ConversationStore(self.root / "state")
        self.inbox = TurnInput()
        self.test_ran = False

    def batch(self):
        return Reply(tool_calls=[
            ToolCall("edit", "Edit", {"reason": "Update file"}),
            ToolCall("test", "Bash", {"reason": "Run tests"}),
        ])

    def tools(self, edit):
        def bash():
            self.test_ran = True
            return "tests passed"

        return [make_tool(edit, "Edit file", name="Edit"), make_tool(bash, "Run tests", name="Bash")]

    def test_running_tool_finishes_and_unstarted_call_gets_skipped(self):
        def edit():
            self.assertTrue(self.inbox.submit("Skip tests"))
            self.assertTrue(self.inbox.submit("Report what changed"))
            return "edited"

        def reply(_system, messages, _tools):
            if messages[-1]["content"] == "Edit and test":
                return self.batch()
            self.assertEqual([msg["content"] for msg in messages[-2:]], ["Skip tests", "Report what changed"])
            self.assertEqual(messages[-4]["content"], "edited")
            self.assertEqual(messages[-3]["tool_call_id"], "test")
            return Reply("Edited")

        session = AgentSession(ScriptedLLM(reply), "", self.tools(edit), store=self.store)
        approvals, results = [], []

        def approve(call):
            approvals.append(call.id)
            return True

        self.assertEqual(session.send(
            "Edit and test", approve_tool_call=approve, turn_input=self.inbox,
            on_tool_result=lambda call, status, _: results.append((call.id, status)),
        ), "Edited")
        self.assertEqual(approvals, ["edit"])
        self.assertEqual(results, [("edit", "ok"), ("test", "skipped")])
        self.assertFalse(self.test_ran)
        self.assertFalse(self.inbox.submit("Too late"))
        self.assertEqual(self.store.load_state(session.conversation.id)[1][-2]["content"], "Report what changed")

    def test_input_during_running_checkpoint_prevents_execution(self):
        executed = []

        def edit():
            executed.append(True)
            return "edited"

        session = AgentSession(ScriptedLLM([self.batch(), Reply("Updated plan")]), "", self.tools(edit), store=self.store)
        original_save = self.store.save

        def save(*args, **kwargs):
            result = original_save(*args, **kwargs)
            pending = kwargs.get("pending_turn")
            if pending is not None and pending.running_tool_id == "edit":
                self.inbox.submit("Hold edits")
            return result

        with patch.object(self.store, "save", side_effect=save):
            self.assertEqual(session.send("Edit and test", approve_tool_call=lambda _: True, turn_input=self.inbox),
                             "Updated plan")
        self.assertEqual(executed, [])
        self.assertFalse(self.test_ran)
        self.assertIn("Hold edits", [message["content"] for message in session.messages])

    def test_input_during_final_response_gets_followup_in_same_turn(self):
        def respond(_system, messages, _tools):
            if messages[-1]["content"] == "Initial request":
                self.inbox.submit("New detail")
                return Reply("Initial reply")
            self.assertEqual(messages[-2]["content"], "Initial reply")
            self.assertEqual(messages[-1], {"role": "user", "content": "New detail"})
            return Reply("Revised reply")

        session = AgentSession(ScriptedLLM(respond), "", [], store=self.store)
        self.assertEqual(session.send("Initial request", turn_input=self.inbox), "Revised reply")
        self.assertEqual(len(session.turn_usage), 1)
        self.assertEqual(session.model_calls, 2)

    def test_queued_input_survives_cancellation_and_resume(self):
        cancel = Event()

        def edit():
            self.inbox.submit("Do not start tests")
            cancel.set()
            return "edited"

        session = AgentSession(ScriptedLLM([self.batch()]), "", self.tools(edit), store=self.store)
        with self.assertRaises(KeyboardInterrupt):
            session.send("Edit and test", approve_tool_call=lambda _: True, turn_input=self.inbox,
                         is_cancelled=cancel.is_set)
        self.assertEqual(self.store.load_state(session.conversation.id)[-1].queued_input, ["Do not start tests"])
        resumed = AgentSession(ScriptedLLM([Reply("Resumed")]), "", self.tools(edit), store=self.store)
        resumed.resume(1)
        self.assertEqual(resumed.send("/continue"), "Resumed")
        self.assertFalse(self.test_ran)
        self.assertEqual(resumed.messages[-2]["content"], "Do not start tests")

    def test_context_limit_keeps_original_request_and_tool_results_with_updates(self):
        messages = [
            {"role": "user", "content": "old" * 100},
            {"role": "assistant", "content": "old answer" * 100},
            {"role": "user", "content": "task" * 100},
            {"role": "tool", "content": "result" * 100},
            {"role": "user", "content": "update"},
        ]
        self.assertEqual(compaction_boundary(messages, 0, 1300, current_turn_start=2), 2)
        self.assertEqual(select_context(messages, 1300, current_turn_start=2), messages[2:])
        with self.assertRaises(ValueError):
            select_context(messages, 500, current_turn_start=2)

    def test_plain_cli_free_text_at_approval_is_sent_as_an_update(self):
        def demo(_system, messages, _tools):
            if messages[-1]["content"] == "create file":
                return Reply(tool_calls=[ToolCall("write", "Write", {
                    "path": "unused.txt", "content": "data", "reason": "Create file",
                })])
            self.assertEqual(messages[-1], {"role": "user", "content": "Do not create it"})
            return Reply("Skipped as requested")

        output = io.StringIO()
        with (
            patch.object(main, "__file__", str(self.root / "main.py")),
            patch.object(main, "demo_reply", demo),
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}),
            patch("sys.stdin.isatty", return_value=True),
            patch("main.select", return_value=([], [], [])),
            patch("builtins.input", side_effect=["create file", "Do not create it", "/exit"]),
            redirect_stdout(output),
            redirect_stderr(io.StringIO()),
        ):
            main.main()
        self.assertIn("Skipped as requested", output.getvalue())
        self.assertFalse((self.root / "unused.txt").exists())


class TextualSteeringTests(unittest.IsolatedAsyncioTestCase):
    async def test_typing_during_tool_execution_preserves_result_before_update(self):
        started = Event()
        release = Event()

        def action():
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release running tool")
            return "finished before update"

        def respond(_system, messages, _tools):
            if messages[-1]["content"] == "start":
                return Reply(tool_calls=[ToolCall("action", "Bash", {"reason": "Run the command"})])
            self.assertEqual(messages[-2]["content"], "finished before update")
            self.assertEqual(messages[-1]["content"], "also report duration")
            return Reply("Updated")

        agent = AgentSession(ScriptedLLM(respond), "", [make_tool(action, "Run", name="Bash")])
        app = AgentTerminal(agent)
        async with app.run_test() as pilot:
            try:
                app.prompt.value = "start"
                await pilot.press("enter")
                for _ in range(50):
                    if app.approval is not None:
                        break
                    await pilot.pause(0.02)
                self.assertIsNotNone(app.approval)
                app.prompt.value = "y"
                await pilot.press("enter")
                for _ in range(50):
                    if started.is_set():
                        break
                    await pilot.pause(0.02)
                self.assertTrue(started.is_set())
                self.assertFalse(app.prompt.disabled)
                app.prompt.value = "also report duration"
                await pilot.press("enter")
                self.assertEqual(app.turn_input.snapshot(), ["also report duration"])
                self.assertEqual(agent.model_calls, 1)
            finally:
                release.set()
            for _ in range(50):
                if app.turn is None:
                    break
                await pilot.pause(0.02)
            self.assertIsNone(app.turn)
            self.assertEqual(agent.messages[-1]["content"], "Updated")

    async def test_free_text_cancels_pending_approval_without_denying_or_running_tools(self):
        executed = []

        def command():
            executed.append(True)
            return "done"

        def respond(_system, messages, _tools):
            if messages[-1]["content"] == "run":
                return Reply(tool_calls=[
                    ToolCall("first", "Bash", {"reason": "First check"}),
                    ToolCall("second", "Bash", {"reason": "Second check"}),
                ])
            self.assertEqual(messages[-1]["content"], "skip both checks")
            self.assertEqual([msg["tool_call_id"] for msg in messages if msg["role"] == "tool"], ["first", "second"])
            return Reply("No checks ran")

        agent = AgentSession(ScriptedLLM(respond), "", [make_tool(command, "Run", name="Bash")])
        app = AgentTerminal(agent)
        async with app.run_test() as pilot:
            app.prompt.value = "run"
            await pilot.press("enter")
            for _ in range(50):
                if app.approval is not None:
                    break
                await pilot.pause(0.02)
            self.assertIsNotNone(app.approval)
            self.assertFalse(app.prompt.disabled)
            app.prompt.value = "skip both checks"
            await pilot.press("enter")
            for _ in range(50):
                if app.turn is None:
                    break
                await pilot.pause(0.02)
            self.assertIsNone(app.approval)
            self.assertIsNone(app.turn)
            self.assertEqual(agent.messages[-1]["content"], "No checks ran")
            self.assertEqual(executed, [])

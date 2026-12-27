import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from core.conversations import ConversationStore
from core.llm import Reply, ScriptedLLM, ToolCall
from core.localization import LocaleSettings
from core.session import AgentSession
from core.tool_spec import make_tool


class RepeatedToolTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = ConversationStore(self.root / "state")
        locale = LocaleSettings(self.root / "locale.json")
        locale.handle_command("/settings en")

    @staticmethod
    def call(number, command="pip install example"):
        return ToolCall(f"call-{number}", "Bash", {"command": command, "reason": f"Attempt {number}"})

    def test_exact_repeat_warns_then_stops_before_execution_and_closes_batch(self):
        executed, approvals = [], []

        def bash(command: str) -> str:
            executed.append(command)
            raise RuntimeError("installation timed out")

        def model(_system, messages, _tools):
            count = sum(message["role"] == "tool" for message in messages)
            if count == 3:
                self.assertIn("failed three times in a row", messages[-1]["content"])
                return Reply(tool_calls=[self.call(4), self.call(5, "check environment")])
            self.assertLess(count, 3, "The stopped turn must not call the model again")
            return Reply(tool_calls=[self.call(count + 1)])

        agent = AgentSession(ScriptedLLM(model), "", [make_tool(bash, "Run a command", name="Bash")], store=self.store)

        def approve(call):
            approvals.append(call.id)
            return True

        self.assertIn("Turn stopped", agent.send("Install a dependency", approve_tool_call=approve))
        self.assertEqual(len(executed), 3)
        self.assertEqual(approvals, ["call-1", "call-2", "call-3"])
        entry, saved, _, _, pending = self.store.load_state(agent.conversation.id)
        self.assertIsNone(pending)
        self.assertEqual([msg["tool_call_id"] for msg in saved if msg["role"] == "tool"],
                         [f"call-{number}" for number in range(1, 6)])
        self.assertEqual(saved[-1]["role"], "assistant")
        trace = self.store.trace_path(entry).read_text(encoding="utf-8")
        events = [json.loads(line) for line in trace.splitlines()]
        self.assertTrue(any(event.get("repeat_warning") for event in events))
        self.assertTrue(any(event.get("repeat_blocked") for event in events))

    def test_model_can_change_approach_after_warning_and_retry_after_edit(self):
        source = self.root / "service.txt"
        source.write_text("broken", encoding="utf-8")
        executed = []

        def bash(command: str) -> str:
            executed.append(command)
            if source.read_text(encoding="utf-8") != "fixed":
                raise RuntimeError("test failed")
            return "test passed"

        def edit() -> str:
            source.write_text("fixed", encoding="utf-8")
            return "fixed"

        def model(_system, messages, _tools):
            count = sum(message["role"] == "tool" for message in messages)
            if count < 3 or count == 4:
                return Reply(tool_calls=[self.call(count + 1, "run test")])
            if count == 3:
                self.assertIn("Change your approach", messages[-1]["content"])
                return Reply(tool_calls=[ToolCall("edit", "Edit", {"reason": "Fix the cause"})])
            self.assertEqual(messages[-1]["content"], "test passed")
            return Reply("Fixed and verified")

        tools = [make_tool(bash, "Run a test", name="Bash"), make_tool(edit, "Fix the file", name="Edit")]
        agent = AgentSession(ScriptedLLM(model), "", tools, store=self.store)
        self.assertEqual(agent.send("Fix and verify", approve_tool_call=lambda _: True), "Fixed and verified")
        self.assertEqual(executed, ["run test"] * 4)

    def test_duplicate_calls_in_one_batch_wait_for_model_to_see_warning(self):
        executed = []

        def bash(command: str) -> str:
            executed.append(command)
            raise RuntimeError("same error")

        def model(_system, messages, _tools):
            if messages[-1]["role"] == "user":
                return Reply(tool_calls=[self.call(number) for number in range(1, 5)])
            self.assertIn("Retry skipped", messages[-1]["content"])
            return Reply("Blocked by missing dependency")

        agent = AgentSession(ScriptedLLM(model), "", [make_tool(bash, "Run a command", name="Bash")])
        self.assertEqual(agent.send("Install", approve_tool_call=lambda _: True), "Blocked by missing dependency")
        self.assertEqual(len(executed), 3)

    def test_same_command_with_different_errors_does_not_trigger_guard(self):
        outcomes = iter(["DNS unavailable", "connection closed", "timeout", "server busy", "success"])

        def bash(command: str) -> str:
            outcome = next(outcomes)
            if outcome != "success":
                raise RuntimeError(outcome)
            return outcome

        replies = [Reply(tool_calls=[self.call(number)]) for number in range(5)] + [Reply("Installed")]
        agent = AgentSession(ScriptedLLM(replies), "", [make_tool(bash, "Run a command", name="Bash")])
        self.assertEqual(agent.send("Install", approve_tool_call=lambda _: True), "Installed")
        self.assertEqual(agent.messages[-2]["content"], "success")

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from core.context_window import ContextSummary
from core.conversations import ConversationStore, PendingTurn
from core.llm import LLMError, Reply, ScriptedLLM, ToolCall
from core.project_scope import ProjectScope
from core.session import AgentSession
from core.tool_spec import make_tool
from core.tools import make_file_tools
from core.usage import TokenUsage, TurnUsage


class SessionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = ConversationStore(self.root / "state")
        self.scope = ProjectScope(self.root, excluded=(self.store.root,))
        self.file_tools = make_file_tools(self.root, exclude=(self.store.root,), project_scope=self.scope)

    def session(self, script, tools=None, **options):
        return AgentSession(
            ScriptedLLM(script), "Test instructions", self.file_tools if tools is None else tools,
            store=self.store, project_scope=self.scope, **options,
        )

    def test_new_conversation_detaches_old_checkpoint_and_restores_it_on_resume(self):
        (self.root / "project").mkdir()
        history = [
            {"role": "user", "content": "old request"},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "paused request"},
        ]
        summary = ContextSummary(2, "old summary")
        usage = [TurnUsage(0, [TokenUsage(200, 30)])]
        pending = PendingTurn(2)
        old = self.store.save(None, history, usage, summary=summary, project="project", pending_turn=pending)
        agent = self.session([Reply("new answer")], context_limit=400_000)
        agent.resume(1)
        agent.new_conversation()

        self.assertIsNone(agent.conversation)
        self.assertIsNone(agent.pending_turn)
        self.assertIsNone(agent.summary)
        self.assertIsNone(agent.project_path)
        self.assertEqual(agent.last_saved_usage, [])
        self.assertEqual(agent.context_limit, 400_000)
        self.assertEqual(agent.model_calls, 0)
        self.assertEqual(self.store.list(), [old])

        agent.send("new request")
        self.assertNotEqual(agent.conversation.id, old.id)
        self.assertEqual([message["content"] for message in agent.messages], ["new request", "new answer"])
        agent.resume(2)
        self.assertEqual(agent.messages, history)
        self.assertEqual(agent.summary, summary)
        self.assertEqual(agent.pending_turn, pending)
        self.assertEqual(agent.turn_usage, usage)
        self.assertEqual(agent.project_path, "project")
        self.assertEqual(agent.model_calls, 1)

    def test_interrupted_round_restores_edit_and_runs_remaining_check(self):
        source = self.root / "health.py"
        source.write_text('STATUS = "pending"\n', encoding="utf-8")
        batch = Reply(tool_calls=[
            ToolCall("edit", "Edit", {"path": "health.py", "old_string": "pending", "new_string": "ok",
                                      "reason": "Set expected status"}),
            ToolCall("check", "Read", {"path": "health.py", "reason": "Check saved status"}),
        ], usage=TokenUsage(200, 30))
        first = self.session([batch])

        def interrupt_after_result(*_):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            first.send("Fix health status", approve_tool_call=lambda _: True, on_tool_result=interrupt_after_result)
        entry, = self.store.list()
        _, messages, usage, _, pending = self.store.load_state(entry.id)
        self.assertEqual(messages[-1]["tool_call_id"], "edit")
        self.assertEqual(pending.tool_statuses, {"2": "ok"})
        self.assertIsNone(pending.running_tool_id)
        self.assertEqual(usage[0].requests, [TokenUsage(200, 30)])

        def finish(_system, messages, _tools):
            self.assertEqual([msg["tool_call_id"] for msg in messages if msg["role"] == "tool"], ["edit", "check"])
            self.assertEqual(sum(msg["role"] == "user" for msg in messages), 1)
            self.assertEqual(messages[-1]["content"], 'STATUS = "ok"\n')
            return Reply("Saved and checked", usage=TokenUsage(300, 10))

        resumed = self.session(finish)
        resumed.resume(1)
        self.assertTrue(resumed.can_auto_continue)
        approvals = []

        def approve(call):
            approvals.append(call.id)
            return True

        self.assertEqual(resumed.send("/continue", approve_tool_call=approve), "Saved and checked")
        self.assertEqual(approvals, ["check"])
        self.assertIsNone(self.store.load_state(entry.id)[-1])
        self.assertEqual(resumed.last_saved_usage, [TokenUsage(200, 30), TokenUsage(300, 10)])

    def test_failed_result_write_requires_explicit_skip_and_preserves_side_effect(self):
        writes = []

        def write_once() -> str:
            writes.append("wrote")
            return "written"

        tool = make_tool(write_once, "Writes test data")
        batch = Reply(tool_calls=[ToolCall("write", tool.name, {"reason": "Write data"})])
        original_save = self.store.save

        def fail_result(previous, messages, usage, **options):
            if messages and messages[-1]["role"] == "tool":
                raise OSError("test storage error")
            return original_save(previous, messages, usage, **options)

        with patch.object(self.store, "save", side_effect=fail_result):
            with self.assertRaises(OSError):
                self.session([batch], [tool]).send("Write", approve_tool_call=lambda _: True)
        resumed = self.session([Reply("Outcome unknown")], [tool])
        self.assertIn("/continue skip", resumed.resume(1))
        self.assertFalse(resumed.can_auto_continue)
        with self.assertRaisesRegex(ValueError, "/continue skip"):
            resumed.send("/continue")
        with self.store.lock_turn(resumed.conversation):
            with self.assertRaises(ValueError):
                resumed.send("/continue skip")
        resumed.send("/continue skip")
        self.assertEqual(writes, ["wrote"])
        self.assertEqual(resumed.messages[-2]["tool_call_id"], "write")
        self.assertIsNone(resumed.pending_turn)

    def test_denial_and_invalid_reason_are_recorded_without_execution(self):
        calls = [
            ToolCall("denied", "Write", {"path": "denied.txt", "content": "data", "reason": "Write"}),
            ToolCall("invalid", "Write", {"path": "invalid.txt", "content": "data"}),
        ]
        statuses = []
        agent = self.session([Reply(tool_calls=calls), Reply("finished")])
        agent.send("Request", approve_tool_call=lambda _: False,
                   on_tool_result=lambda call, status, _: statuses.append((call.id, status)))
        self.assertEqual(statuses, [("denied", "denied"), ("invalid", "error")])
        self.assertFalse((self.root / "denied.txt").exists())
        self.assertFalse((self.root / "invalid.txt").exists())
        trace = self.store.trace_path(agent.conversation).read_text(encoding="utf-8")
        events = [json.loads(line) for line in trace.splitlines()]
        self.assertEqual([event["status"] for event in events
                          if event["event"] == "approval" and event["phase"] == "finished"], ["denied"])
        self.assertNotIn("denied.txt", trace)

    def test_resume_loads_legacy_history_and_rebuilds_index(self):
        entry = self.store.save(None, [{"role": "user", "content": "legacy prompt"}], [])
        path = self.store.root / entry.id / "history.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved.pop("pending_turn")
        path.write_text(json.dumps(saved), encoding="utf-8")
        (self.store.root / "index.json").write_text("broken", encoding="utf-8")
        agent = self.session([])
        self.assertIn("legacy prompt", agent.resume(1))
        self.assertEqual(agent.list_conversations(), [entry])
        self.assertFalse(agent.can_auto_continue)

    def test_project_instructions_change_during_tool_round(self):
        (self.root / "AGENTS.MD").write_text("Root instructions", encoding="utf-8")
        project = self.root / "app"
        project.mkdir()
        (project / "AGENTS.md").write_text("Project instructions", encoding="utf-8")
        opened = make_tool(self.scope.open_project, "Open project", name="OpenProject")

        def respond(system, messages, _tools):
            if messages[-1]["role"] == "user":
                self.assertIn("Root instructions", system)
                return Reply(tool_calls=[ToolCall("open", opened.name, {"path": "app", "reason": "Open app"})])
            self.assertIn("Project instructions", system)
            self.assertNotIn("Root instructions", system)
            return Reply("Opened")

        agent = self.session(respond, [opened])
        self.assertEqual(agent.send("Open app", approve_tool_call=lambda _: True), "Opened")
        self.assertEqual(self.store.list()[0].project, "app")

    def test_auto_compaction_preserves_source_and_model_can_search_it(self):
        history = [
            {"role": role, "content": f"entry-{index} " + "x" * 1700}
            for index in range(3) for role in ("user", "assistant")
        ]
        entry = self.store.save(None, history, [])
        notices = []

        def respond(_system, messages, tools):
            if tools is None:
                self.assertNotIn("Find the original entry", messages[0]["content"])
                return Reply("summary text")
            self.assertIn("summary text", messages[0]["content"])
            if messages[-1]["role"] == "user":
                return Reply(tool_calls=[ToolCall("search", "search_history", {
                    "query": "entry-0", "before": 3, "reason": "Find the exact entry",
                })])
            self.assertIn("entry-0", messages[-1]["content"])
            return Reply("Found")

        agent = self.session(respond, [], context_limit=12000)
        agent.resume(1)
        self.assertEqual(agent.send("Find the original entry", approve_tool_call=lambda _: True,
                                    on_compaction=notices.append), "Found")
        _, saved, _, summary, pending = self.store.load_state(entry.id)
        self.assertEqual(saved[:len(history)], history)
        self.assertEqual(summary.text, "summary text")
        self.assertGreater(summary.message_count, 0)
        self.assertIsNone(pending)
        self.assertEqual(len(notices), 1)

    def test_compaction_failure_falls_back_to_recent_messages(self):
        history = [{"role": role, "content": "a" * 1900} for role in ("user", "assistant") * 3]
        self.store.save(None, history, [])

        def respond(_system, messages, tools):
            if tools is None:
                raise LLMError("test compaction failure")
            self.assertEqual(messages[-1]["content"], "Keep current request")
            return Reply("Done")

        agent = self.session(respond, [], context_limit=12000)
        agent.resume(1)
        self.assertEqual(agent.send("Keep current request"), "Done")
        self.assertIsNone(agent.summary)

import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from core.context_window import compaction_boundary, select_context
from core.history_search import search_messages
from core.llm import DeepSeekLLM, LLMError, Reply, ScriptedLLM, ToolCall, complete_with_usage
from core.model_settings import ModelSettings
from core.reasoning_settings import ReasoningSettings
from core.usage import TokenUsage


def server_events(*events, done=True):
    data = b"".join(b"data: " + json.dumps(event).encode("utf-8") + b"\n\n" for event in events)
    return io.BytesIO(data + (b"data: [DONE]\n\n" if done else b""))


class DeepSeekTests(unittest.TestCase):
    def test_normal_request_uses_saved_model_and_reasoning(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = ModelSettings(root / "model.json")
            reasoning = ReasoningSettings(root / "reasoning.json")
            model.handle_command("/model pro")
            reasoning.handle_command("/effort max")
            client = DeepSeekLLM("fake-key", model_settings=model, reasoning=reasoning)
            response = {"choices": [{"message": {"content": "reply"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 70, "completion_tokens": 10, "prompt_cache_miss_tokens": 20}}
            with patch("core.llm.urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as open_request:
                reply = client.complete("system", [{"role": "assistant", "content": "prior"}], tools=[{"name": "Read"}])
            body = json.loads(open_request.call_args.args[0].data)
            self.assertEqual(body["model"], "deepseek-v4-pro")
            self.assertEqual(body["reasoning_effort"], "max")
            self.assertEqual(body["messages"][1]["reasoning_content"], "")
            self.assertEqual(body["tools"], [{"type": "function", "function": {"name": "Read"}}])
            self.assertEqual(reply.usage, TokenUsage(70, 10, 50))

            reasoning.handle_command("/reasoning off")
            with patch("core.llm.urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as open_request:
                client.complete("", [{"role": "assistant", "content": "prior", "reasoning_content": "old"}])
            body = json.loads(open_request.call_args.args[0].data)
            self.assertEqual(body["thinking"], {"type": "disabled"})
            self.assertNotIn("reasoning_effort", body)
            self.assertNotIn("reasoning_content", body["messages"][0])

    def test_stream_assembles_partial_tool_call_and_reports_usage(self):
        events = server_events(
            {"choices": [{"delta": {"content": "checking", "reasoning_content": "note", "tool_calls": [
                {"index": 0, "id": "test-call", "function": {"name": "Re", "arguments": '{"path":'}},
            ]}}]},
            {"choices": [{"finish_reason": "tool_calls", "delta": {"tool_calls": [
                {"index": 0, "function": {"name": "ad", "arguments": '"file","reason":"read it"}'}},
            ]}}]},
            {"choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": 8, "prompt_cache_hit_tokens": 30}},
        )
        chunks, usage = [], []
        with patch("core.llm.urlopen", return_value=events):
            reply = complete_with_usage(
                DeepSeekLLM("fake"), "", [], tools=[], max_tokens=50, on_usage=usage.append,
                on_text_delta=chunks.append,
            )
        self.assertEqual(chunks, ["checking"])
        self.assertEqual(reply.reasoning_content, "note")
        self.assertEqual(reply.tool_calls, [ToolCall("test-call", "Read", {"path": "file", "reason": "read it"})])
        self.assertEqual(usage, [TokenUsage(40, 8, 30)])

    def test_stream_reports_truncation_and_cancellation(self):
        for cancel, failure in ((None, LLMError), (lambda: True, KeyboardInterrupt)):
            with self.subTest(failure=failure.__name__):
                stream = server_events({"choices": [{"delta": {"content": "partial"}}]}, done=False)
                usage = []
                with patch("core.llm.urlopen", return_value=stream), self.assertRaises(failure):
                    complete_with_usage(
                        DeepSeekLLM("fake"), "", [], tools=None, max_tokens=50,
                        on_usage=usage.append, on_text_delta=lambda _: None, is_cancelled=cancel,
                    )
                self.assertEqual(usage, [None])

    def test_http_and_bad_json_are_reported(self):
        client = DeepSeekLLM("fake")
        error = HTTPError(client.endpoint, 429, "Rate limited", None, io.BytesIO(b"retry later"))
        with patch("core.llm.urlopen", side_effect=error), self.assertRaisesRegex(LLMError, "429.*retry later"):
            client.complete("", [])
        with patch("core.llm.urlopen", return_value=io.BytesIO(b"{")), self.assertRaises(LLMError):
            client.complete("", [])

    def test_scripted_replies_exhaust_cleanly(self):
        client = ScriptedLLM([Reply("one two")])
        self.assertEqual(list(client.stream_text("", [])), ["one ", "two "])
        with self.assertRaises(LLMError):
            client.complete("", [])


class ContextTests(unittest.TestCase):
    def test_window_and_compaction_preserve_full_turn_boundaries(self):
        messages = [{"role": role, "content": "x" * 100} for role in ("user", "assistant") * 3]
        self.assertEqual(select_context(messages, 300), messages[-2:])
        with self.assertRaises(ValueError):
            select_context(messages, 100)
        self.assertEqual(compaction_boundary(messages, 0, 400), 4)
        self.assertIsNone(compaction_boundary(messages, 4, 400))

    def test_literal_search_paginates_and_skips_private_reasoning(self):
        messages = [{"role": "user", "content": f"entry.[{i}]", "reasoning_content": "private reasoning"}
                    for i in range(20)]
        page = search_messages(messages, "ENTRY.[", before=0)
        self.assertIn("entry.[19]", page)
        self.assertNotIn("entry.[0]", page)
        self.assertIn("entry.[0]", search_messages(messages, "entry.[", before=4))
        self.assertNotIn("private reasoning", search_messages(messages, "private reasoning"))

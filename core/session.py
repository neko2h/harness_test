"""История разговора и запуск одного хода агента."""

from collections.abc import Callable

from .agent_loop import ToolStatus, run_agent
from .llm import LLM, ToolCall
from .tool_spec import Tool


class AgentSession:
    def __init__(self, llm: LLM, system: str, tools: list[Tool], *, max_tokens: int = 1024):
        self.llm = llm
        self.system = system
        self.tools = tools
        self.max_tokens = max_tokens
        self.messages: list[dict] = []

    def send(
        self,
        text: str,
        *,
        on_reasoning: Callable[[str], None] | None = None,
        on_tool_call: Callable[[ToolCall], None] | None = None,
        on_tool_result: Callable[[ToolCall, ToolStatus, int], None] | None = None,
        approve_tool_call: Callable[[ToolCall], bool] | None = None,
    ) -> str:
        messages = [*self.messages, {"role": "user", "content": text}]
        answer = run_agent(
            self.llm, self.system, messages, self.tools,
            max_tokens=self.max_tokens, on_reasoning=on_reasoning, on_tool_call=on_tool_call,
            on_tool_result=on_tool_result, approve_tool_call=approve_tool_call,
        )
        self.messages = messages
        return answer

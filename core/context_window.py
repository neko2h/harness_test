"""Select recent complete turns for a model request."""

import json
from dataclasses import dataclass

from .localization import tr


@dataclass(frozen=True)
class ContextSummary:
    message_count: int
    text: str


def estimate_tokens(value: object) -> int:
    # Estimate conservatively from serialized bytes without loading a tokenizer.
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def compaction_boundary(
    messages: list[dict], start: int, input_budget: int, *, current_turn_start: int | None = None,
) -> int | None:
    """Choose a summary boundary before the most recent complete turns."""
    sizes = [estimate_tokens(message) + 1 for message in messages[start:]]
    if sum(sizes) <= input_budget * 0.85:
        return None

    kept = 0
    boundary = None
    for index in range(len(messages) - 1, start - 1, -1):
        kept += sizes[index - start]
        if messages[index]["role"] != "user" or (current_turn_start is not None and index > current_turn_start):
            continue
        if kept > input_budget:
            break
        if boundary is not None and kept > input_budget * 0.65:
            break
        boundary = index
    return boundary if boundary is not None and boundary > start else None


def select_context(messages: list[dict], input_budget: int, *, current_turn_start: int | None = None) -> list[dict]:
    remaining = input_budget
    start = len(messages)
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        remaining -= estimate_tokens(message) + 1
        if remaining < 0:
            if start == len(messages):
                raise ValueError(tr(
                    "Текущий ход превышает лимит контекста. Увеличь /limit или сократи запрос.",
                    "The current turn exceeds the context limit. Increase /limit or shorten the request.",
                ))
            return messages[start:]
        if message["role"] == "user" and (current_turn_start is None or index <= current_turn_start):
            start = index
    return messages

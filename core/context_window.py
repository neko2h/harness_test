"""Подбор последних полных ходов для запроса к модели."""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class ContextSummary:
    message_count: int
    text: str


def estimate_tokens(value: object) -> int:
    # Консервативная оценка для текста и JSON без загрузки токенизатора.
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def select_context(messages: list[dict], input_budget: int) -> list[dict]:
    remaining = input_budget
    start = len(messages)
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        remaining -= estimate_tokens(message) + 1
        if remaining < 0:
            if start == len(messages):
                raise ValueError("Текущий ход превышает лимит контекста. Увеличь /limit или сократи запрос.")
            return messages[start:]
        if message["role"] == "user":
            start = index
    return messages

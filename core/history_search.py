"""Поиск по сообщениям текущей беседы."""

import re


_ROLE_LABELS = {"user": "Ты", "assistant": "Агент", "tool": "Результат инструмента"}
_MAX_RESULTS = 10
_SNIPPET_SIZE = 320
_BEFORE_MATCH = 80


def search_messages(messages: list[dict], query: str) -> str:
    query = query.strip()
    if not query:
        return "Укажи текст для поиска, например /search ошибка."

    pattern = re.compile(re.escape(query), re.IGNORECASE)
    results = []
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        role = _ROLE_LABELS.get(message.get("role"))
        content = message.get("content")
        if role is None or not isinstance(content, str):
            continue
        match = pattern.search(content)
        if match is None:
            continue
        if len(results) == _MAX_RESULTS:
            results.append(f"Показаны {_MAX_RESULTS} самых свежих совпадений.")
            break
        start = max(0, match.start() - _BEFORE_MATCH)
        end = min(len(content), start + _SNIPPET_SIZE)
        excerpt = " ".join(content[start:end].split())
        if start:
            excerpt = "…" + excerpt
        if end < len(content):
            excerpt += "…"
        results.append(f"Сообщение {index + 1} · {role} · {excerpt}")

    return "\n".join(results) or "Совпадений в этой беседе нет."

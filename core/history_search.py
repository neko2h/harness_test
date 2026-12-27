"""Search messages in the current conversation."""

import re

from .localization import tr


_ROLE_LABELS = {"user": ("Ты", "You"), "assistant": ("Агент", "Agent"), "tool": ("Результат инструмента", "Tool result")}
_MAX_RESULTS = 10
_SNIPPET_SIZE = 320
_BEFORE_MATCH = 80


def search_messages(messages: list[dict], query: str, *, before: int | None = None) -> str:
    query = query.strip()
    if not query:
        return tr("Укажи текст для поиска, например /search ошибка.", "Enter text to search for, for example /search error.")

    pattern = re.compile(re.escape(query), re.IGNORECASE)
    results = []
    stop = min(before - 1, len(messages)) if before else len(messages)
    for index in range(stop - 1, -1, -1):
        message = messages[index]
        role = _ROLE_LABELS.get(message.get("role"))
        if role is None:
            continue
        content = message.get("content")
        content = content if isinstance(content, str) else ""
        if calls := message.get("tool_calls"):
            content += "\n" + "\n".join(
                f"{call['function']['name']}({call['function']['arguments']})" for call in calls
            )
        match = pattern.search(content)
        if match is None:
            continue
        if len(results) == _MAX_RESULTS:
            results.append(tr(
                f"Показаны {_MAX_RESULTS} самых свежих совпадений. Для более ранних используй номер последнего в before.",
                f"Showing the {_MAX_RESULTS} most recent matches. Set before to the last message number for older matches.",
            ) if before is not None else tr(f"Показаны {_MAX_RESULTS} самых свежих совпадений.",
                                f"Showing the {_MAX_RESULTS} most recent matches."))
            break
        start = max(0, match.start() - _BEFORE_MATCH)
        end = min(len(content), start + _SNIPPET_SIZE)
        excerpt = " ".join(content[start:end].split())
        if start:
            excerpt = "…" + excerpt
        if end < len(content):
            excerpt += "…"
        results.append(f"{tr('Сообщение', 'Message')} {index + 1} · {tr(*role)} · {excerpt}")

    return "\n".join(results) or tr("Совпадений в этой беседе нет.", "No matches in this conversation.")

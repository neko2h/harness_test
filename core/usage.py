"""Статистика токенов и времени за один ход."""

from dataclasses import dataclass
from datetime import datetime
from time import monotonic


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int | None = None


@dataclass(frozen=True)
class TurnUsage:
    message_index: int
    requests: list[TokenUsage | None]


def format_turn_usage(
    requests: list[TokenUsage | None], *, total_calls: int, show_tokens: bool = True,
) -> str | None:
    if not requests:
        return None

    def format_count(value: int) -> str:
        if value < 1_000:
            return str(value)
        compact = f"{value / 1_000:.2f}".rstrip("0").rstrip(".")
        return f"{compact}k"

    call_summary = f"Вызовов за ход {format_count(len(requests))} · за запуск {format_count(total_calls)}"
    if not show_tokens:
        return call_summary
    reported = [usage for usage in requests if usage is not None]
    if not reported:
        return call_summary

    input_total = sum(usage.input_tokens for usage in reported)
    output_total = sum(usage.output_tokens for usage in reported)
    cache_counts = [usage.cached_input_tokens for usage in reported if usage.cached_input_tokens is not None]
    parts = [call_summary, f"Вход {format_count(input_total)}"]
    if len(cache_counts) == len(reported):
        parts.append(f"из кэша {format_count(sum(cache_counts))}")
    parts.append(f"выход {format_count(output_total)}")
    if len(reported) < len(requests):
        parts.append(f"данные по {len(reported)} из {len(requests)} вызовов")
    if len(requests) > 1 and (last := requests[-1]) is not None:
        parts.append(f"вход последнего запроса {format_count(last.input_tokens)}")
    return " · ".join(parts)


def format_turn_time(started_at: float) -> str:
    elapsed = int(monotonic() - started_at)
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    duration = " ".join(
        f"{value} {unit}" for value, unit in ((hours, "ч"), (minutes, "мин"), (seconds, "с"))
        if value
    ) or "<1 с"
    return f"Ход занял {duration} · {datetime.now():%H:%M}"

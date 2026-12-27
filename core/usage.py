"""Token and timing statistics for a single turn."""

from dataclasses import dataclass
from datetime import datetime
from time import monotonic

from .localization import tr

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

    turn_calls, all_calls = format_count(len(requests)), format_count(total_calls)
    call_summary = tr(f"Вызовов за ход {turn_calls} · за запуск {all_calls}", f"Calls this turn {turn_calls} · total {all_calls}")
    if not show_tokens:
        return call_summary
    reported = [usage for usage in requests if usage is not None]
    if not reported:
        return call_summary

    input_total = sum(usage.input_tokens for usage in reported)
    output_total = sum(usage.output_tokens for usage in reported)
    cache_counts = [usage.cached_input_tokens for usage in reported if usage.cached_input_tokens is not None]
    parts = [call_summary, f"{tr('Вход', 'Input')} {format_count(input_total)}"]
    if len(cache_counts) == len(reported):
        parts.append(f"{tr('из кэша', 'cached')} {format_count(sum(cache_counts))}")
    parts.append(f"{tr('выход', 'output')} {format_count(output_total)}")
    if len(reported) < len(requests):
        parts.append(tr(f"данные по {len(reported)} из {len(requests)} вызовов",
                        f"usage reported for {len(reported)} of {len(requests)} calls"))
    if len(requests) > 1 and (last := requests[-1]) is not None:
        parts.append(f"{tr('вход последнего запроса', 'last request input')} {format_count(last.input_tokens)}")
    return " · ".join(parts)


def format_turn_time(started_at: float) -> str:
    elapsed = int(monotonic() - started_at)
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    units = ((hours, tr("ч", "h")), (minutes, tr("мин", "min")), (seconds, tr("с", "s")))
    duration = " ".join(
        f"{value} {unit}" for value, unit in units
        if value
    ) or tr("<1 с", "<1 s")
    return f"{tr('Ход занял', 'Turn took')} {duration} · {datetime.now():%H:%M}"

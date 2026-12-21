"""Описание инструментов и проверка аргументов агентного цикла."""

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import get_origin, get_type_hints


_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}
_ALLOWED_VALUES = {
    "string": (str,), "integer": (int,), "number": (int, float),
    "boolean": (bool,), "array": (list,), "object": (dict,),
}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., str]

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def make_tool(fn: Callable[..., str], description: str, *, params: dict[str, str] | None = None) -> Tool:
    """Строит JSON Schema из именованных параметров Python-функции."""
    annotations = get_type_hints(fn)
    descriptions = params or {}
    properties = {}
    required = []
    for name, argument in inspect.signature(fn).parameters.items():
        if argument.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            raise TypeError(f"Параметр {name!r} должен поддерживать передачу по имени.")
        annotation = annotations.get(name, str)
        kind = get_origin(annotation) or annotation
        if kind not in _JSON_TYPES:
            raise TypeError(f"Тип параметра {name!r} не поддерживается: {annotation!r}.")
        properties[name] = {"type": _JSON_TYPES[kind]}
        if name in descriptions:
            properties[name]["description"] = descriptions[name]
        if argument.default is inspect.Parameter.empty:
            required.append(name)
    parameters = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    return Tool(fn.__name__, description, parameters, fn)


def validate_args(tool: Tool, arguments: dict) -> None:
    properties = tool.parameters["properties"]
    missing = set(tool.parameters["required"]) - arguments.keys()
    if missing:
        raise ValueError(f"Не хватает аргументов: {', '.join(sorted(missing))}.")
    unknown = arguments.keys() - properties.keys()
    if unknown:
        raise ValueError(f"Неизвестные аргументы: {', '.join(sorted(unknown))}.")
    for name, value in arguments.items():
        expected = properties[name]["type"]
        if type(value) not in _ALLOWED_VALUES[expected]:
            raise ValueError(f"Аргумент {name!r} должен иметь тип {expected}.")

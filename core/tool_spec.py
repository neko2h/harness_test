"""Tool schemas and argument validation for the agent loop."""

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import get_origin, get_type_hints

from .localization import tr

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}
MAX_TOOL_REASON_LENGTH = 300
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
        parameters = {
            **self.parameters,
            "properties": {
                **self.parameters["properties"],
                "reason": {
                    "type": "string", "minLength": 1, "maxLength": MAX_TOOL_REASON_LENGTH,
                    "description": "Коротко объясни пользователю цель этого вызова в контексте его задачи.",
                },
            },
            "required": [*self.parameters["required"], "reason"],
        }
        return {"name": self.name, "description": self.description, "parameters": parameters}


def make_tool(
    fn: Callable[..., str], description: str, *, params: dict[str, str] | None = None, name: str | None = None,
) -> Tool:
    """Build a JSON schema from the named parameters of a Python function."""
    annotations = get_type_hints(fn)
    descriptions = params or {}
    properties = {}
    required = []
    for parameter, argument in inspect.signature(fn).parameters.items():
        if parameter == "reason":
            raise TypeError("Имя reason зарезервировано для цели вызова инструмента.")
        if argument.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            raise TypeError(f"Параметр {parameter!r} должен поддерживать передачу по имени.")
        annotation = annotations.get(parameter, str)
        kind = get_origin(annotation) or annotation
        if kind not in _JSON_TYPES:
            raise TypeError(f"Тип параметра {parameter!r} не поддерживается: {annotation!r}.")
        properties[parameter] = {"type": _JSON_TYPES[kind]}
        if parameter in descriptions:
            properties[parameter]["description"] = descriptions[parameter]
        if argument.default is inspect.Parameter.empty:
            required.append(parameter)
    parameters = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    return Tool(name or fn.__name__, description, parameters, fn)


def validate_args(tool: Tool, arguments: dict) -> None:
    properties = tool.parameters["properties"]
    missing = set(tool.parameters["required"]) - arguments.keys()
    if missing:
        raise ValueError(tr(
            f"Не хватает аргументов: {', '.join(sorted(missing))}.",
            f"Missing arguments: {', '.join(sorted(missing))}.",
        ))
    unknown = arguments.keys() - properties.keys()
    if unknown:
        raise ValueError(tr(
            f"Неизвестные аргументы: {', '.join(sorted(unknown))}.",
            f"Unknown arguments: {', '.join(sorted(unknown))}.",
        ))
    for name, value in arguments.items():
        expected = properties[name]["type"]
        if type(value) not in _ALLOWED_VALUES[expected]:
            raise ValueError(tr(
                f"Аргумент {name!r} должен иметь тип {expected}.",
                f"Argument {name!r} must have type {expected}.",
            ))

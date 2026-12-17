from __future__ import annotations

import inspect
import json
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, Union, get_args, get_origin, get_type_hints


@dataclass
class ToolResult:
    """Structured return value allowing tools (like capture_image) to attach images cleanly."""

    text: str
    images: list[Path] = field(default_factory=list)


def _python_type_to_schema(annotation: Any) -> dict[str, Any]:
    """Convert Python type annotations (including Annotated, Literal, list, T | None) to JSON Schema."""
    description: str | None = None
    origin = get_origin(annotation)

    if origin is Annotated:
        args = get_args(annotation)
        annotation = args[0]
        for meta in args[1:]:
            if isinstance(meta, str):
                description = meta
                break
        origin = get_origin(annotation)

    # Unwrap Optional[T] / T | None
    if origin in (Union, types.UnionType):
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        if len(non_none) == 1:
            schema = _python_type_to_schema(non_none[0])
            if description and "description" not in schema:
                schema["description"] = description
            return schema

    if origin is Literal:
        values = list(get_args(annotation))
        base_type = "string" if all(isinstance(v, str) for v in values) else "number"
        schema: dict[str, Any] = {"type": base_type, "enum": values}
    elif origin is list:
        item_args = get_args(annotation)
        item_schema = _python_type_to_schema(item_args[0]) if item_args else {"type": "string"}
        schema = {"type": "array", "items": item_schema}
    elif origin is dict:
        val_args = get_args(annotation)
        val_schema = _python_type_to_schema(val_args[1]) if len(val_args) >= 2 else {"type": "number"}
        schema = {"type": "object", "additionalProperties": val_schema}
    elif annotation is str:
        schema = {"type": "string"}
    elif annotation is bool:
        schema = {"type": "boolean"}
    elif annotation is int:
        schema = {"type": "integer"}
    elif annotation is float:
        schema = {"type": "number"}
    else:
        schema = {"type": "string"}

    if description:
        schema["description"] = description
    return schema


def _build_schema(fn: Callable[..., Any], name: str, description: str) -> dict[str, Any]:
    hints = get_type_hints(fn, include_extras=True)
    sig = inspect.signature(fn)
    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        ann = hints.get(param_name, str)
        properties[param_name] = _python_type_to_schema(ann)
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    params_obj: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        params_obj["required"] = required

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": params_obj,
        },
    }


class ToolRegistry:
    """Declarative registry that turns typed Python functions into OpenAI tool schemas."""

    def __init__(self) -> None:
        self._handlers: dict[str, Callable[..., Any]] = {}
        self._schemas: list[dict[str, Any]] = []
        self._batchable: set[str] = set()

    def register(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        batchable: bool = False,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or fn.__name__
            desc = (description or inspect.getdoc(fn) or tool_name).strip()
            self._handlers[tool_name] = fn
            self._schemas.append(_build_schema(fn, tool_name, desc))
            if batchable:
                self._batchable.add(tool_name)
            return fn

        return decorator

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return self._schemas

    def is_batchable(self, name: str) -> bool:
        return name in self._batchable

    def invoke(self, name: str, raw_arguments: str | None) -> tuple[ToolResult, bool]:
        """Parse JSON args, invoke the tool, and return (ToolResult, is_error)."""
        try:
            args = json.loads(raw_arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("Tool arguments must be a JSON object.")
        except Exception as exc:
            return ToolResult(f"Invalid JSON arguments for {name}: {exc}"), True

        handler = self._handlers.get(name)
        if handler is None:
            return ToolResult(f"Unknown tool: {name}"), True

        try:
            out = handler(**args)
        except Exception as exc:
            return ToolResult(f"Tool error in {name}: {exc}"), True

        if isinstance(out, ToolResult):
            return out, False
        return ToolResult(str(out)), False

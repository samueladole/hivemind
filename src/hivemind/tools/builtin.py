from __future__ import annotations

import ast
import json
import operator
import re
from datetime import datetime, timezone
from typing import Any

from langchain_core.tools import tool


_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_eval(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        return _ALLOWED_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return _ALLOWED_UNARY_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression. Allowed: numbers and + - * / // % ** ( )")


@tool("calculator")
def calculator(expression: str) -> str:
    """Evaluate a simple arithmetic expression (numbers and basic operators only)."""
    try:
        parsed = ast.parse(expression, mode="eval")
        result = _safe_eval(parsed)
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


@tool("utc_now")
def utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@tool("text_stats")
def text_stats(text: str) -> str:
    """Return character, word, line, and sentence counts for a text as JSON."""
    words = len(re.findall(r"\b\w+\b", text))
    lines = len(text.splitlines())
    sentences = len([part for part in re.split(r"[.!?]+", text) if part.strip()])
    return json.dumps(
        {"characters": len(text), "words": words, "lines": lines, "sentences": sentences},
        ensure_ascii=False,
    )


@tool("json_get")
def json_get(json_text: str, path: str = "") -> str:
    """Extract a value from JSON text using a dotted path (e.g. 'users.0.name'); empty path returns everything."""
    try:
        data = json.loads(json_text)
        key = path.strip()
        if key:
            for part in key.split("."):
                if isinstance(data, dict):
                    if part not in data:
                        raise KeyError(part)
                    data = data[part]
                elif isinstance(data, list):
                    data = data[int(part)]
                else:
                    raise ValueError(f"Cannot traverse into {type(data).__name__} at '{part}'")
        return json.dumps(data, ensure_ascii=False)
    except Exception as exc:
        return f"Error: {exc}"


def get_builtin_tools():
    """Return the default safe tool set for HiveMind agents."""
    return [calculator, utc_now, text_stats, json_get]


def list_builtin_tools() -> list[str]:
    """Return names of the available builtin tools."""
    return sorted(t.name for t in get_builtin_tools())


def get_builtin_tool(name: str):
    """Look up a builtin tool by name, or return None."""
    key = name.strip().lower()
    for t in get_builtin_tools():
        if t.name == key:
            return t
    return None


def describe_builtin_tool(name: str) -> dict[str, Any] | None:
    """Return name, description, and argument schema for a builtin tool."""
    t = get_builtin_tool(name)
    if t is None:
        return None
    schema = getattr(t, "args_schema", None)
    return {
        "name": t.name,
        "description": t.description,
        "args_schema": schema.model_json_schema() if hasattr(schema, "model_json_schema") else None,
    }

from __future__ import annotations

import ast
import operator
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


def get_builtin_tools():
    """Return the default safe tool set for HiveMind agents."""
    return [calculator, utc_now]

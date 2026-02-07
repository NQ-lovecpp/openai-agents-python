from __future__ import annotations

import ast
import math
import os
import statistics
from typing import Any

import requests

from agents import function_tool

EXA_SEARCH_URL = "https://api.exa.ai/search"


def _require_exa_key() -> str:
    api_key = os.environ.get("EXA_API_KEY")
    if not api_key:
        raise RuntimeError("EXA_API_KEY is not set. Export it before running this example.")
    return api_key


@function_tool
def exa_search(query: str, num_results: int = 5) -> list[dict[str, str]]:
    """Search the web with Exa and return title/url/snippet entries."""
    api_key = _require_exa_key()
    payload = {
        "query": query,
        "num_results": num_results,
        "use_autoprompt": True,
        "contents": {"text": True},
    }
    response = requests.post(
        EXA_SEARCH_URL,
        headers={"x-api-key": api_key, "content-type": "application/json"},
        json=payload,
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()

    results: list[dict[str, str]] = []
    for result in data.get("results", []):
        title = str(result.get("title") or "")
        url = str(result.get("url") or "")
        text = str(result.get("text") or result.get("snippet") or "")
        snippet = text.strip().replace("\n", " ")
        results.append({"title": title, "url": url, "snippet": snippet})
    return results


_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Num,
    ast.Call,
    ast.Load,
    ast.Name,
    ast.Attribute,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Mod,
    ast.Pow,
    ast.FloorDiv,
    ast.USub,
    ast.UAdd,
)

_SAFE_GLOBALS: dict[str, Any] = {
    "math": math,
    "statistics": statistics,
    "pow": pow,
    "abs": abs,
    "round": round,
}


def _validate_expression(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Unsupported syntax in expression: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in _SAFE_GLOBALS:
            raise ValueError(f"Unknown name in expression: {node.id}")
        if isinstance(node, ast.Attribute) and not isinstance(node.value, ast.Name):
            raise ValueError("Only simple attribute access is allowed in expressions.")


@function_tool
def python_calculate(expression: str) -> str:
    """Evaluate a restricted Python math expression and return the result as text."""
    tree = ast.parse(expression, mode="eval")
    _validate_expression(tree)
    compiled = compile(tree, filename="<expression>", mode="eval")
    result = eval(compiled, {"__builtins__": {}}, _SAFE_GLOBALS)
    return str(result)

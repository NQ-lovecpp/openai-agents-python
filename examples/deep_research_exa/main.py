from __future__ import annotations

import asyncio
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any

import requests

from agents import (
    Agent,
    RunConfig,
    Runner,
    SessionSettings,
    SQLiteSession,
    function_tool,
    handoff,
)
from agents.items import TResponseInputItem
from agents.run_context import RunContextWrapper
from agents.run_config import CallModelData, ModelInputData


@dataclass
class ResearchContext:
    """Shared context for the deep research workflow."""

    preferred_language: str = "中文"
    project_label: str = "deep-research"
    last_model_input: dict[str, Any] | None = None
    last_session_items: list[TResponseInputItem] = field(default_factory=list)


def _capture_model_input(data: CallModelData[ResearchContext]) -> ModelInputData:
    """Record the raw model input for inspection."""

    if data.context is not None:
        data.context.last_model_input = {
            "instructions": data.model_data.instructions,
            "input": data.model_data.input,
        }
    return data.model_data


@function_tool
def exa_search(query: str, num_results: int = 5) -> dict[str, Any]:
    """Search the web via Exa and return the top results."""

    api_key = os.getenv("EXA_API_KEY")
    if not api_key:
        raise RuntimeError("Missing EXA_API_KEY environment variable.")

    response = requests.post(
        "https://api.exa.ai/search",
        headers={"x-api-key": api_key},
        json={
            "query": query,
            "num_results": num_results,
            "use_autoprompt": True,
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()

    results = [
        {
            "title": item.get("title"),
            "url": item.get("url"),
            "snippet": item.get("snippet"),
        }
        for item in payload.get("results", [])
    ]
    return {"query": query, "results": results}


def _safe_eval(expression: str) -> Any:
    """Evaluate a restricted Python expression for math-only calculations."""

    import ast

    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Name,
        ast.Load,
        ast.Call,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.Tuple,
        ast.List,
    )

    tree = ast.parse(expression, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError(f"Unsupported expression: {type(node).__name__}.")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("Private names are not allowed.")

    safe_math = {name: getattr(math, name) for name in dir(math) if not name.startswith("_")}
    safe_builtins = {"abs": abs, "round": round, "min": min, "max": max, "sum": sum}
    safe_globals = {"__builtins__": {}, **safe_math, **safe_builtins}
    return eval(compile(tree, filename="<expr>", mode="eval"), safe_globals, {})


@function_tool
def python_calculate(expression: str) -> dict[str, Any]:
    """Execute a restricted Python expression for numeric results."""

    result = _safe_eval(expression)
    return {"expression": expression, "result": result}


def _research_instructions(
    run_context: RunContextWrapper[ResearchContext], agent: Agent[ResearchContext]
) -> str:
    """Build instructions that include the shared context."""

    context = run_context.context
    language = context.preferred_language if context else "中文"
    project = context.project_label if context else "deep-research"
    return (
        "你是一名深度研究助理，需要基于检索结果写出结构化报告。"
        "请遵循以下要求：\n"
        f"- 输出语言：{language}。\n"
        f"- 项目标签：{project}。\n"
        "- 使用 Exa 搜索工具获取多源信息，引用关键链接。\n"
        "- 需要计算时调用 python_calculate 工具。\n"
        "- 总结时先给结论，再给证据和引用。"
    )


def _calculator_instructions(
    run_context: RunContextWrapper[ResearchContext], agent: Agent[ResearchContext]
) -> str:
    """Build calculator instructions that emphasize step-by-step validation."""

    context = run_context.context
    language = context.preferred_language if context else "中文"
    return (
        "你是严谨的计算专家，必须调用 python_calculate 工具得到结果。"
        f"请使用 {language} 输出，并清晰标注计算步骤。"
    )


research_agent = Agent(
    name="Deep Researcher",
    instructions=_research_instructions,
    tools=[exa_search, python_calculate],
)

calculator_agent = Agent(
    name="Python Analyst",
    instructions=_calculator_instructions,
    tools=[python_calculate],
    handoff_description="需要使用 Python 计算的任务。",
)

triage_agent = Agent(
    name="Research Triage",
    instructions=(
        "你是研究协调员。根据用户需求选择合适的下一位智能体："
        "如果需要检索、引用或深度分析，则转交给 Deep Researcher；"
        "如果是数值计算或表达式求值，则转交给 Python Analyst；"
        "否则直接回答，并保持简洁。"
    ),
    handoffs=[
        handoff(research_agent, tool_description_override="深度研究与信息检索。"),
        handoff(calculator_agent, tool_description_override="Python 计算与数值分析。"),
    ],
)


async def _print_raw_context(context: ResearchContext) -> None:
    """Print the last model input and recent session items."""

    print("\n=== Raw model input ===")
    if context.last_model_input:
        print(json.dumps(context.last_model_input, ensure_ascii=False, indent=2))
    else:
        print("(No model input captured yet.)")

    print("\n=== Recent session items ===")
    if context.last_session_items:
        print(json.dumps(context.last_session_items, ensure_ascii=False, indent=2))
    else:
        print("(No session items yet.)")


async def run_loop() -> None:
    """Run a terminal loop demonstrating handoffs, tools, and sessions."""

    context = ResearchContext()
    session = SQLiteSession("deep_research_exa")
    run_config = RunConfig(
        session_settings=SessionSettings(limit=20),
        call_model_input_filter=_capture_model_input,
    )

    current_agent = triage_agent

    print("=== Deep Research Agent (Exa + Python) ===")
    print("输入问题开始研究。可用命令：")
    print("  /raw      查看最近一次模型输入与会话上下文")
    print("  /history  查看完整会话历史")
    print("  /exit     退出")

    while True:
        try:
            user_input = input(" > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input in {"/exit", "exit", "quit"}:
            break
        if user_input == "/raw":
            await _print_raw_context(context)
            continue
        if user_input == "/history":
            history_items = await session.get_items()
            print(json.dumps(history_items, ensure_ascii=False, indent=2))
            continue

        result = await Runner.run(
            current_agent,
            input=user_input,
            context=context,
            session=session,
            max_turns=8,
            run_config=run_config,
        )

        context.last_session_items = await session.get_items(limit=8)
        current_agent = result.last_agent
        if result.final_output is not None:
            print(result.final_output)


if __name__ == "__main__":
    asyncio.run(run_loop())

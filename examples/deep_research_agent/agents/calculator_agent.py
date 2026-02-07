from __future__ import annotations

from dataclasses import dataclass

from agents import Agent

from ..tools import python_calculate


@dataclass
class CalculationNotes:
    expression: str
    result: str
    explanation: str


calculator_agent = Agent(
    name="Research Calculator",
    instructions=(
        "You are a calculator. Use the python_calculate tool to compute numeric "
        "expressions. Return the expression, result, and a one-sentence explanation."
    ),
    tools=[python_calculate],
    output_type=CalculationNotes,
)

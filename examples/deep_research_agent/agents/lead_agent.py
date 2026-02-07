from __future__ import annotations

from dataclasses import dataclass

from agents import Agent, HandoffInputData, handoff
from agents.extensions import handoff_filters

from .calculator_agent import calculator_agent
from .research_agent import research_agent


@dataclass
class DeepResearchReport:
    answer: str
    sources: list[str]
    calculations: list[str]
    follow_up_questions: list[str]


def _limit_handoff_context(
    handoff_data: HandoffInputData, *, max_messages: int
) -> HandoffInputData:
    filtered = handoff_filters.remove_all_tools(handoff_data)
    history = filtered.input_history
    if isinstance(history, tuple):
        history = history[-max_messages:]
    return HandoffInputData(
        input_history=history,
        pre_handoff_items=filtered.pre_handoff_items,
        new_items=filtered.new_items,
        run_context=filtered.run_context,
    )


def _research_handoff_filter(handoff_data: HandoffInputData) -> HandoffInputData:
    return _limit_handoff_context(handoff_data, max_messages=6)


def _calc_handoff_filter(handoff_data: HandoffInputData) -> HandoffInputData:
    return _limit_handoff_context(handoff_data, max_messages=4)


lead_agent = Agent(
    name="Deep Research Lead",
    instructions=(
        "You are a deep research lead. Break the user question into research and "
        "calculation sub-tasks. Use handoffs to the researcher and calculator. "
        "Synthesize a final report with sources and calculations."
    ),
    handoffs=[
        handoff(
            research_agent,
            handoff_description="Use for web research via Exa.",
            input_filter=_research_handoff_filter,
        ),
        handoff(
            calculator_agent,
            handoff_description="Use for math or data calculations.",
            input_filter=_calc_handoff_filter,
        ),
    ],
    output_type=DeepResearchReport,
)

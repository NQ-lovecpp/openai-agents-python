from __future__ import annotations

from dataclasses import dataclass

from agents import Agent

from ..tools import exa_search


@dataclass
class ResearchNotes:
    summary: str
    sources: list[str]


research_agent = Agent(
    name="Deep Researcher",
    instructions=(
        "You are a web researcher. Use the Exa search tool to gather sources, then "
        "return concise notes and a bullet list of sources."
    ),
    tools=[exa_search],
    output_type=ResearchNotes,
)

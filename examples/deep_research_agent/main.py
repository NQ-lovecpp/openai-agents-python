from __future__ import annotations

import argparse
import asyncio
import os

from agents import SQLiteSession

from .manager import DeepResearchManager


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


async def main() -> None:
    parser = argparse.ArgumentParser(description="Deep research agent example.")
    parser.add_argument(
        "--query",
        default="Analyze the 2024 global EV market growth and estimate CAGR.",
        help="Research question to investigate.",
    )
    parser.add_argument(
        "--session-id",
        default="deep-research-demo",
        help="Session identifier for persistent context.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=12,
        help="Maximum turns for the agent loop.",
    )
    parser.add_argument(
        "--show-raw-context",
        action="store_true",
        default=_env_flag("DEEP_RESEARCH_SHOW_RAW"),
        help="Print raw context and session items after the run.",
    )
    args = parser.parse_args()

    session = SQLiteSession(args.session_id)
    manager = DeepResearchManager()

    report = await manager.run(
        args.query,
        session=session,
        max_turns=args.max_turns,
        show_raw_context=args.show_raw_context,
    )

    print("\n=== Final Report ===\n")
    print(report.answer)
    print("\nSources:")
    for source in report.sources:
        print(f"- {source}")
    if report.calculations:
        print("\nCalculations:")
        for calc in report.calculations:
            print(f"- {calc}")
    if report.follow_up_questions:
        print("\nFollow-up questions:")
        for question in report.follow_up_questions:
            print(f"- {question}")


if __name__ == "__main__":
    asyncio.run(main())

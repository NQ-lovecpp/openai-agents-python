from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from rich.console import Console

from agents import Runner, RunResultStreaming, gen_trace_id, trace
from agents.items import RunItem
from agents.stream_events import RawResponseStreamEvent

from .agents.lead_agent import DeepResearchReport, lead_agent


class DeepResearchManager:
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    async def run(
        self,
        query: str,
        *,
        session: Any,
        max_turns: int = 12,
        show_raw_context: bool = False,
    ) -> DeepResearchReport:
        trace_id = gen_trace_id()
        with trace("Deep research run", trace_id=trace_id):
            self.console.print(
                f"[bold]Trace:[/bold] https://platform.openai.com/traces/trace?trace_id={trace_id}"
            )
            self.console.print("[bold]Starting deep research...[/bold]")

            stream_result = Runner.run_streamed(
                lead_agent,
                query,
                session=session,
                max_turns=max_turns,
            )

            await self._print_stream_events(stream_result)

            report = stream_result.final_output_as(DeepResearchReport)
            self.console.print("[bold green]Research complete.[/bold green]")

            if show_raw_context:
                await self._print_raw_context(stream_result, session)

            return report

    async def _print_stream_events(self, stream_result: RunResultStreaming) -> None:
        async for event in stream_result.stream_events():
            if event.type == "run_item_stream_event":
                item = event.item
                self._render_run_item(item)
            elif event.type == "raw_response_event":
                if isinstance(event, RawResponseStreamEvent):
                    if event.data.type == "response.output_text.delta":
                        continue

    def _render_run_item(self, item: RunItem) -> None:
        if item.type == "handoff_call_item":
            self.console.print(f"[blue]Handoff[/blue] → {item.raw_item.name}")
        elif item.type == "tool_call_item":
            self.console.print(f"[cyan]Tool call[/cyan] → {item.raw_item.name}")
        elif item.type == "tool_call_output_item":
            self.console.print("[cyan]Tool output[/cyan] received")

    async def _print_raw_context(self, result: RunResultStreaming, session: Any) -> None:
        self.console.print("\n[bold]Raw context preview (latest 8 input items):[/bold]")
        raw_input = result.to_input_list()[-8:]
        self.console.print(json.dumps(raw_input, indent=2, ensure_ascii=False))

        if hasattr(session, "get_items"):
            items = await session.get_items(limit=8)
            self.console.print("\n[bold]Raw session items (latest 8):[/bold]")
            self.console.print(json.dumps(items, indent=2, ensure_ascii=False))

        self.console.print("\n[bold]Structured report output:[/bold]")
        self.console.print(json.dumps(asdict(result.final_output), indent=2, ensure_ascii=False))

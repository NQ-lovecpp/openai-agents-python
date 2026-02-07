# Deep Research Agent (Exa + Python)

This example shows how to build a deep research agent using the OpenAI Agents SDK with:

- **Handoffs** to specialist agents (research + calculation).
- **Functions** (`function_tool`) for Exa web search and safe Python calculations.
- **Agent loop** with `max_turns` and streamed events for traceability.
- **Sessions** via `SQLiteSession` for persistent context across turns.
- **Context management** by trimming handoff history and optionally printing raw context.

## Setup

```bash
export OPENAI_API_KEY="..."
export EXA_API_KEY="..."
```

## Run

```bash
uv run python -m examples.deep_research_agent.main \
  --query "Analyze 2024 global EV market growth and estimate CAGR" \
  --session-id deep-research-demo \
  --show-raw-context
```

### What to expect

- The lead agent breaks the question into research and calculation tasks.
- It **hands off** research work to the Exa-powered agent and calculation work to the
  Python calculator agent.
- The session stores history so follow-up questions can reuse context.
- `--show-raw-context` prints the raw input items and stored session items so you can
  inspect the original context the model sees.

## Notes

- The Exa API response shape can evolve; adjust `tools.py` if your account uses different
  fields or endpoints.
- The calculator tool is intentionally strict to keep evaluation safe and predictable.

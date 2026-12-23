# HiveMind

**Collective Intelligence for Autonomous Agents**

HiveMind is a modular multi-agent AI framework built with LangChain and LangGraph.

Inspired by the collective intelligence of a beehive, HiveMind routes a user request through specialized agents that collaborate through a shared orchestration layer.

## Current Status

This repository contains a working MVP with:

- A LangGraph workflow: `orchestrate -> execute specialists -> review`
- Specialist agents for research, coding, and analysis
- A reviewer agent that synthesizes the final response
- Single-profile agent runs (bypass orchestrator)
- Local JSONL run memory with session scoping
- CLI and FastAPI interfaces
- Safe builtin tools (`calculator`, `utc_now`, `text_stats`, `json_get`) for specialist/profile agents

## Architecture

```text
                    User Request
                          |
                          v
                  Orchestrator Agent
                          |
        -------------------------------------------
        |                 |                       |
        v                 v                       v
  Research Agent    Coding Agent          Analysis Agent
        |                 |                       |
        -------------------------------------------
                          |
                          v
                   Reviewer Agent
                          |
                          v
                    Final Response
```

## Requirements

- Python `>=3.14` (see `pyproject.toml`)
- [uv](https://github.com/astral-sh/uv)
- An API key for your selected provider (OpenAI or Anthropic)

## Installation

```bash
git clone https://github.com/samueladole/hivemind.git
cd hivemind
uv sync
```

## Configuration

Create a `.env` file (or set environment variables):

```env
# Provider credentials (set the one you use)
OPENAI_API_KEY=your_key
ANTHROPIC_API_KEY=your_key

# HiveMind runtime settings
HIVEMIND_PROVIDER=openai          # openai | anthropic
HIVEMIND_MODEL=gpt-4o-mini
HIVEMIND_TEMPERATURE=0.2

# Local memory (JSONL)
HIVEMIND_MEMORY_ENABLED=true
HIVEMIND_MEMORY_PATH=.hivemind/memory.jsonl
HIVEMIND_MEMORY_MAX_RUNS=3

# Run selected specialist agents concurrently (default: false)
HIVEMIND_PARALLEL_SPECIALISTS=false
```

Inspect the effective (redacted) config:

```bash
uv run hivemind --config
```

## CLI Usage

Run a single orchestrated request:

```bash
uv run hivemind "Research LangGraph and summarize when to use it"
```

Read the request from stdin:

```bash
echo "Summarize this repo" | uv run hivemind
```

### Useful CLI options

```bash
# Show orchestrator routing plan (stderr) before the final answer
uv run hivemind --show-plan "Compare Redis and PostgreSQL for caching"

# Plan only (no specialist execution), JSON output
uv run hivemind --dry-run "Build a Python CLI for CSV deduplication"

# JSON result payload (includes metadata)
uv run hivemind --json "Explain vector databases in simple terms"

# Override provider/model/temperature for a single run
uv run hivemind --provider openai --model gpt-4o-mini --temperature 0 "Write a Python hello world"

# Disable memory for this run
uv run hivemind --no-memory "Draft a short project README outline"

# Run selected specialists concurrently (or --sequential to override config)
uv run hivemind --parallel "Research and draft a small Python CLI"

# Write command output to a file instead of stdout (works with --json, --history, --config, etc.)
uv run hivemind --json --output out/result.json "Summarize LangGraph state graphs"
```

### Single-profile mode (no orchestrator)

List available prompt profiles:

```bash
uv run hivemind --list-profiles
```

Show a profile prompt:

```bash
uv run hivemind --show-profile developer
```

Run a specific profile directly:

```bash
uv run hivemind --profile developer "Write a Python script that dedupes a CSV by email"
```

### Interactive chat (session memory)

```bash
uv run hivemind --chat --session-id my-session
```

In chat mode, type `exit` or `quit` to stop.

### History and session management

```bash
# List stored sessions (with counts/timestamps)
uv run hivemind --list-sessions

# Show history (JSON)
uv run hivemind --history --session-id my-session --limit 20

# Show history (Markdown)
uv run hivemind --history --session-id my-session --history-format markdown

# Export history to a file (JSON or Markdown)
uv run hivemind --history --output exports/history.json
uv run hivemind --history --history-format markdown --output exports/history.md

# Clear one session's memory
uv run hivemind --clear-memory --session-id my-session

# Clear all memory
uv run hivemind --clear-memory
```

### Run the API server

```bash
uv run hivemind --serve --host 127.0.0.1 --port 8000
```

You can also run:

```bash
uv run python main.py --help
python -m hivemind --help
```

## API

Start the server (`uv run hivemind --serve`) and use these endpoints:

- `GET /health` - health check
- `GET /config` - effective runtime config (secrets redacted)
- `POST /run` - run orchestrated or single-profile request (supports `parallel`, `dry_run`, `include_plan`, overrides)
- `GET /profiles` - list available profile names
- `GET /profiles/{name}` - fetch a profile prompt
- `GET /tools` - list available builtin tools
- `GET /tools/{name}` - fetch a tool description and argument schema
- `GET /sessions` - list stored sessions with record counts/timestamps
- `GET /history?session_id=&limit=&format=json|markdown` - fetch run history
- `GET /history/export?session_id=&limit=&format=markdown|json` - download history as a file attachment (`limit=0` means all records)
- `DELETE /history?session_id=` - clear all or one session's memory

### Example: orchestrated run

```bash
curl -X POST http://127.0.0.1:8000/run \
  -H "Content-Type: application/json" \
  -d '{
    "request": "Create a plan for a CLI todo app",
    "session_id": "demo",
    "use_memory": true,
    "include_plan": true
  }'
```

### Example: dry-run planning (no specialist execution)

```bash
curl -X POST http://127.0.0.1:8000/run \
  -H "Content-Type: application/json" \
  -d '{
    "request": "Design a FastAPI service for notes",
    "dry_run": true,
    "include_plan": true
  }'
```

### Example: single-profile run

```bash
curl -X POST http://127.0.0.1:8000/run \
  -H "Content-Type: application/json" \
  -d '{
    "request": "Review this function for bugs: def add(a,b): return a-b",
    "profile": "code_reviewer"
  }'
```

## Builtin Tools

Specialist and profile agents are wired with a small, deterministic tool set:

- `calculator` - safe arithmetic expression evaluation
- `utc_now` - current UTC timestamp (ISO-8601)
- `text_stats` - character/word/line/sentence counts as JSON
- `json_get` - extract a value from JSON text using a dotted path

Inspect tools via CLI or API:

```bash
uv run hivemind --list-tools
uv run hivemind --show-tool json_get
# API: GET /tools, GET /tools/{name}
```

## Memory

HiveMind stores run records locally in a JSONL file (default: `.hivemind/memory.jsonl`).

- Memory can be disabled per run (`--no-memory` / `"use_memory": false`)
- Session IDs scope both memory reads and writes
- History can be inspected as JSON or Markdown
- Records include request/response metadata (provider, model, selected agents, mode/profile)
- Records include lightweight run traces: `run_id`, `duration_ms`, and per-agent `agent_timings_ms` (also returned by `--json`, `--dry-run`, and `POST /run`)

## Project Layout

```text
src/hivemind/
  agents/      # Orchestrator + specialist/reviewer agents
  config/      # Pydantic settings (.env / env vars)
  graph/       # LangGraph workflow and profile runner
  memory/      # JSONL memory store
  observability.py  # Run IDs and timing helpers
  prompts/     # Prompt catalog and profile access
  schema/      # Shared state/models
  services/    # LLM provider selection
  tools/       # Builtin tools exposed to agents
  api.py       # FastAPI app
  main.py      # CLI entrypoint
```

## Roadmap

- [ ] Additional built-in tools (web/search/filesystem integrations)
- [ ] Richer agent routing strategies (parallel specialist execution is available)
- [ ] Persistent/vector memory backends (RAG)
- [ ] Human-in-the-loop workflow steps
- [ ] Streaming responses (CLI/API)
- [ ] Evaluation tooling and exported traces/metrics

## License

MIT


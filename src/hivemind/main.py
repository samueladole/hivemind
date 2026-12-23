"""HiveMind CLI entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from hivemind import __version__
from hivemind.config import settings
from hivemind.graph import run_hivemind, run_profile
from hivemind.memory import JSONLMemoryStore
from hivemind.memory.jsonl import render_history
from hivemind.prompts.catalog import get_profile_prompt, list_profiles
from hivemind.tools import describe_builtin_tool, list_builtin_tools


def _emit(text: str, output: str | Path | None = None) -> None:
    """Print text to stdout, or write it to a file when --output is given."""
    if output is None:
        print(text.rstrip("\n"))
        return
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}", file=sys.stderr)


def _emit_json(payload: object, output: str | Path | None = None) -> None:
    _emit(json.dumps(payload, ensure_ascii=False, indent=2), output=output)


def _run_once(
    request: str,
    *,
    use_memory: bool,
    show_plan: bool,
    session_id: str | None,
    profile: str | None,
    provider: str | None,
    model_name: str | None,
    temperature: float | None,
    dry_run: bool,
    json_output: bool,
    output: str | Path | None = None,
    parallel: bool | None = None,
) -> int:
    try:
        if profile:
            if dry_run:
                print("Error: --dry-run is only supported for orchestrated runs (not --profile).", file=sys.stderr)
                return 2
            result = run_profile(
                request,
                profile=profile,
                provider=provider,
                model_name=model_name,
                temperature=temperature,
                use_memory=use_memory,
                session_id=session_id,
                return_state=True,
            )
        else:
            result = run_hivemind(
                request,
                provider=provider,
                model_name=model_name,
                temperature=temperature,
                use_memory=use_memory,
                session_id=session_id,
                dry_run=dry_run,
                parallel=parallel,
                return_state=True,
            )
    except Exception as exc:  # pragma: no cover - CLI boundary
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    plan = result.get("plan")
    plan_payload = plan.model_dump() if plan is not None and hasattr(plan, "model_dump") else None

    if show_plan and (not profile) and plan_payload is not None:
        print(json.dumps(plan_payload, ensure_ascii=False, indent=2), file=sys.stderr)

    if dry_run and not profile:
        payload = {
            "request": result.get("request"),
            "timestamp": result.get("timestamp"),
            "run_id": result.get("run_id"),
            "duration_ms": result.get("duration_ms"),
            "agent_timings_ms": result.get("agent_timings_ms", {}),
            "parallel": result.get("parallel", settings.hivemind_parallel_specialists),
            "session_id": result.get("session_id") or None,
            "profile": None,
            "provider": result.get("provider"),
            "model": result.get("model_name"),
            "selected_agents": result.get("selected_agents", []),
            "plan": plan_payload,
            "final_response": "",
            "dry_run": True,
        }
        _emit_json(payload, output=output)
        return 0

    if json_output:
        payload = {
            "request": request,
            "timestamp": result.get("timestamp"),
            "run_id": result.get("run_id"),
            "duration_ms": result.get("duration_ms"),
            "agent_timings_ms": result.get("agent_timings_ms", {}),
            "parallel": result.get("parallel", settings.hivemind_parallel_specialists),
            "session_id": session_id,
            "profile": profile,
            "provider": result.get("provider") or provider or settings.hivemind_provider,
            "model": result.get("model_name") or model_name or settings.hivemind_model,
            "selected_agents": result.get("selected_agents"),
            "plan": plan_payload if (show_plan and not profile) else None,
            "final_response": (result.get("final_response") or "").strip(),
            "dry_run": False,
        }
        _emit_json(payload, output=output)
        return 0

    _emit((result.get("final_response") or "").strip(), output=output)
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(
        prog="hivemind",
        description="Run a HiveMind multi-agent request.",
    )
    parser.add_argument(
        "request",
        nargs="?",
        help="The request to send to HiveMind. If omitted, reads from stdin (or starts chat with --chat).",
    )
    parser.add_argument(
        "--profile",
        help="Run a single agent profile directly (bypasses orchestrator graph). Use --list-profiles to see options.",
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="List available single-agent prompt profiles and exit.",
    )
    parser.add_argument(
        "--show-profile",
        metavar="NAME",
        help="Show the system prompt for a named profile and exit.",
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="List available builtin agent tools and exit.",
    )
    parser.add_argument(
        "--show-tool",
        metavar="NAME",
        help="Show description and argument schema for a builtin tool and exit.",
    )
    parser.add_argument(
        "--config",
        action="store_true",
        help="Show effective runtime configuration (secrets redacted) and exit.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "anthropic"],
        help="LLM provider override for this run (default: configured HIVEMIND_PROVIDER).",
    )
    parser.add_argument(
        "--model",
        help="Model name override for this run (default: configured HIVEMIND_MODEL).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Temperature override for this run (default: configured HIVEMIND_TEMPERATURE).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan only (orchestrator routing) and print JSON; do not execute specialists.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the run result as JSON (includes metadata).",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="Disable reading/writing local run memory for this invocation.",
    )
    parallel_group = parser.add_mutually_exclusive_group()
    parallel_group.add_argument(
        "--parallel",
        action="store_true",
        default=None,
        help="Run selected specialist agents concurrently (default: HIVEMIND_PARALLEL_SPECIALISTS).",
    )
    parallel_group.add_argument(
        "--sequential",
        action="store_false",
        dest="parallel",
        help="Run selected specialist agents sequentially, overriding config.",
    )
    parser.add_argument(
        "--show-plan",
        action="store_true",
        help="Print the orchestrator plan JSON to stderr before the final answer (or include in --json).",
    )
    parser.add_argument(
        "--session-id",
        help="Memory session id. When set, memory context is scoped to this session.",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start an interactive chat loop (session memory enabled unless --no-memory).",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="Print stored run history and exit (JSON by default).",
    )
    parser.add_argument(
        "--history-format",
        choices=["json", "markdown"],
        default="json",
        help="Output format for --history (default: json).",
    )
    parser.add_argument(
        "--list-sessions",
        action="store_true",
        help="List stored memory sessions (with counts/timestamps) and exit.",
    )
    parser.add_argument(
        "--clear-memory",
        action="store_true",
        help="Delete stored memory records and exit. Use --session-id to clear only one session.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Max records/sessions to show for --history/--list-sessions.",
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        help="Write command output to a file instead of stdout (creates parent dirs).",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the FastAPI server instead of running a single request.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host for --serve mode.")
    parser.add_argument("--port", type=int, default=8000, help="Port for --serve mode.")
    args = parser.parse_args(argv)

    if args.config:
        _emit_json(settings.safe_dict(), output=args.output)
        return 0

    if args.list_tools:
        _emit_json(list_builtin_tools(), output=args.output)
        return 0

    if args.show_tool:
        details = describe_builtin_tool(args.show_tool)
        if details is None:
            print(f"Error: Unknown builtin tool '{args.show_tool}'.", file=sys.stderr)
            return 2
        _emit_json(details, output=args.output)
        return 0

    if args.show_profile:
        try:
            prompt = get_profile_prompt(args.show_profile)
        except KeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        _emit(prompt, output=args.output)
        return 0

    if args.clear_memory:
        store = JSONLMemoryStore(settings.hivemind_memory_path)
        deleted = store.clear(session_id=args.session_id)
        scope = f"session '{args.session_id}'" if args.session_id else "all sessions"
        _emit_json({"deleted": deleted, "scope": scope}, output=args.output)
        return 0

    if args.list_profiles:
        _emit_json(list_profiles(), output=args.output)
        return 0

    if args.list_sessions:
        store = JSONLMemoryStore(settings.hivemind_memory_path)
        sessions = store.list_session_summaries()
        if args.limit > 0:
            sessions = sessions[-args.limit :]
        _emit_json(sessions, output=args.output)
        return 0

    if args.history:
        store = JSONLMemoryStore(settings.hivemind_memory_path)
        records = store.load(limit=args.limit, session_id=args.session_id)
        _emit(
            render_history(records, format=args.history_format, session_id=args.session_id),
            output=args.output,
        )
        return 0

    if args.serve:
        try:
            import uvicorn
        except Exception as exc:  # pragma: no cover
            print(f"Error: uvicorn is required for --serve ({exc})", file=sys.stderr)
            return 1
        uvicorn.run("hivemind.api:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.chat:
        session_id = args.session_id or "cli-chat"
        mode = f"profile={args.profile}" if args.profile else "orchestrated"
        print(f"HiveMind chat session: {session_id} ({mode}, type 'exit' to quit)", file=sys.stderr)
        while True:
            try:
                line = input("> ")
            except EOFError:
                return 0
            request = line.strip()
            if not request:
                continue
            if request.lower() in {"exit", "quit"}:
                return 0
            code = _run_once(
                request,
                use_memory=not args.no_memory,
                show_plan=args.show_plan,
                session_id=session_id,
                profile=args.profile,
                provider=args.provider,
                model_name=args.model,
                temperature=args.temperature,
                dry_run=args.dry_run,
                json_output=args.json,
                output=args.output,
                parallel=args.parallel,
            )
            if code != 0:
                return code
        # unreachable

    request = args.request
    if not request:
        if sys.stdin.isatty():
            parser.print_help()
            return 2
        request = sys.stdin.read().strip()

    if not request:
        print("No request provided.", file=sys.stderr)
        return 2

    return _run_once(
        request,
        use_memory=not args.no_memory,
        show_plan=args.show_plan,
        session_id=args.session_id,
        profile=args.profile,
        provider=args.provider,
        model_name=args.model,
        temperature=args.temperature,
        dry_run=args.dry_run,
        json_output=args.json,
        output=args.output,
        parallel=args.parallel,
    )



"""HiveMind CLI entry point."""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from hivemind.graph import run_hivemind


def main(argv: list[str] | None = None) -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(
        prog="hivemind",
        description="Run a HiveMind multi-agent request.",
    )
    parser.add_argument(
        "request",
        nargs="?",
        help="The request to send to HiveMind. If omitted, reads from stdin.",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="Disable reading/writing local run memory for this invocation.",
    )
    parser.add_argument(
        "--show-plan",
        action="store_true",
        help="Print the orchestrator plan JSON to stderr before the final answer.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the FastAPI server instead of running a single request.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host for --serve mode.")
    parser.add_argument("--port", type=int, default=8000, help="Port for --serve mode.")
    args = parser.parse_args(argv)

    if args.serve:
        try:
            import uvicorn
        except Exception as exc:  # pragma: no cover
            print(f"Error: uvicorn is required for --serve ({exc})", file=sys.stderr)
            return 1
        uvicorn.run("hivemind.api:app", host=args.host, port=args.port, reload=False)
        return 0

    request = args.request
    if not request:
        if sys.stdin.isatty():
            parser.print_help()
            return 2
        request = sys.stdin.read().strip()

    if not request:
        print("No request provided.", file=sys.stderr)
        return 2

    try:
        result = run_hivemind(request, use_memory=not args.no_memory, return_state=True)
    except Exception as exc:  # pragma: no cover - CLI boundary
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.show_plan and result.get("plan") is not None:
        plan = result["plan"]
        payload = plan.model_dump_json(indent=2) if hasattr(plan, "model_dump_json") else str(plan)
        print(payload, file=sys.stderr)

    print((result.get("final_response") or "").strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

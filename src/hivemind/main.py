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
    args = parser.parse_args(argv)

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
        response = run_hivemind(request)
    except Exception as exc:  # pragma: no cover - CLI boundary
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(response)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Top-level package entry for `python -m hivemind` / script compatibility."""

from hivemind.main import main

if __name__ == "__main__":
    raise SystemExit(main())

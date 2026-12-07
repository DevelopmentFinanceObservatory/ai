"""`python -m evals.model_view capture|diff`; see the package docstring."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

from evals.model_view import journeys, report
from evals.model_view.capture import PROFILES, capture

# `all` runs every journey under `declared`, and the chart steps again under the rest.
_PROFILE_CHOICES = [*PROFILES, "all"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.model_view")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("capture", help="run journeys against /mcp/ and write a capture")
    run.add_argument("--url", required=True, help="the server's base URL, without /mcp/")
    run.add_argument("--journeys", default="all", help="comma-separated names, or all")
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--profile", default="declared", choices=_PROFILE_CHOICES)
    compare = commands.add_parser("diff", help="compare two captures' model views")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    compare.add_argument("--out", type=Path, help="write the Markdown here instead of stdout")
    args = parser.parse_args(argv)

    if args.command == "diff":
        text = report.diff(args.before, args.after)
        if args.out:
            args.out.write_text(text)
        else:
            sys.stdout.write(text)
        return 0

    profiles = list(PROFILES) if args.profile == "all" else [args.profile]
    result = asyncio.run(
        capture(
            url=args.url,
            journeys=journeys.load(args.journeys),
            profiles=profiles,
            out=args.out,
            run=time.strftime("%Y%m%d-%H%M%S"),
        )
    )
    report.write(result, args.out)
    print(f"wrote {len(result.calls)} calls to {args.out}", file=sys.stderr)
    return 1 if result.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

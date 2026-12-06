"""Apply the X1 gate's frozen rule to one host's run directory.

    uv run --package harness python evals/x1_host/decide.py DIR --notes NOTES_DIR            # stages 1 and 2
    uv run --package harness python evals/x1_host/decide.py DIR --notes NOTES_DIR --stage-0  # the A/A checks

Prints the verdict as JSON. Exits 0 when the host passes (stage 0: neither stop
check fires), 1 when it fails (stage 0: a stop or a halt), and 2 when the records
cannot be decided, naming why: among those, a stage whose manifest names other
notes than the frozen ones (`x1host.notes`), stages on more than one build
(`x1host.build`), a record with no verdict, or records from more than one scorer
(`x1host.records`).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from x1host import decision, notes
from x1host import records as stored


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--notes", type=Path, required=True, help="directory holding the frozen notes"
    )
    parser.add_argument("--stage-0", action="store_true")
    args = parser.parse_args(argv)
    records = stored.read(args.run_dir)
    manifest = json.loads((args.run_dir / "manifest.json").read_text())
    stages = {"0"} if args.stage_0 else {"1", "2"}
    chosen = [r for r in records if r["stage"] in stages]
    frozen = notes.digests(args.notes, notes.names_for("0" if args.stage_0 else "1"))
    refusals = decision.manifest_refusals(manifest, chosen, frozen)
    refusals += decision.build_refusals(manifest, chosen) + stored.refusals(chosen)
    if refusals:
        print(json.dumps({"refusals": refusals}, indent=1))
        return 2
    if args.stage_0:
        verdict = decision.stage_zero(chosen)
        print(json.dumps(dataclasses.asdict(verdict), indent=1))
        if verdict.refusals:
            return 2
        return 1 if verdict.ceiling_stop or verdict.halt else 0
    form = json.loads((Path(__file__).resolve().parent / "read_form.json").read_text())
    expressible = {t for t, v in form["tasks"].items() if v["verdict"] != "inexpressible"}
    result = decision.decide_host(chosen, expressible=expressible)
    print(json.dumps(dataclasses.asdict(result), indent=1))
    if result.refusals:
        return 2
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())

"""Score a stored X1 run directory again: its unscored main replies, or every record.

    uv run --package harness python evals/x1_host/score.py DIR
    uv run --package harness python evals/x1_host/score.py DIR --all --out OUT
    uv run --package harness python evals/x1_host/score.py DIR --all --scorer rule --out OUT
    uv run --package harness python evals/x1_host/score.py --record-fixtures

A run records a null verdict where Jev failed mid-run (`x1host.judge`). With no
flag, each such main reply is scored by the judge, in place, once every record is
found scored by this code under `--key-figures` (the committed
`cases/key_figures.json` unless named; `x1host.records.resumable`, since each
scorer identity names its key figures file). A pilot directory is refused there,
since its records name no key figures file; it holds no main records to fill.
`--all` scores every record again
under the code and `--key-figures`: the rule's verdict, then the judge's over it on
each main reply. `--scorer rule` scores by the rule alone, the one manual override
when Jev cannot answer; the records then name the rule as their scorer, and no
reader mixes them with judged sets (`x1host.records`). `--out` writes
`records.jsonl`, a `manifest.json` noting the rescore, the disagreement report and
a copy of DIR's `traces/` to another directory, so `score.py OUT` can fill a
verdict Jev leaves null (a Studio record holds its own `reply`); an `--out` that
resolves to DIR is refused. A directory with no `manifest.json` is refused. A
Studio record rescored under key figures other than its own loses its card
verdict (`card_passed: null`), since its cards are not stored, and the Studio
summary then reports no plan-against-reply count. A record whose scorer names no
key figures file, written before scorers named one, was scored under the key the
manifest names last.

`--record-fixtures` asks Jev for every request the judge's replay test builds
(`services/harness/tests/fixtures/x1_judge`), writes `answers.json`, and drops each
answer no request uses. It needs `DFO_JEV_API_KEY`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from x1host import cases, judge, key_figures, scoring
from x1host import records as stored

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent.parent / "services" / "harness" / "tests" / "fixtures" / "x1_judge"
IN_FLIGHT = 6


def _reply(directory: Path, record: Mapping[str, Any]) -> str:
    if "reply" in record:
        return record["reply"] or ""
    trace = json.loads((directory / "traces" / record["trace"]).read_text())
    return trace.get("answer") or ""


def _questions() -> dict[str, str]:
    sets = cases.load_sets()
    found = {c.id: c.question for c in cases.run_list(sets, cases.load_no_harm())}
    return found | {c.id: c.question for c in cases.pilot_list(sets)}


CARD_KEY_MOVED = (
    "scored under other key figures; the turn's cards are not stored, so the card "
    "verdict cannot be scored again"
)


def _scored_key(record: Mapping[str, Any], manifest_key: str | None) -> str | None:
    """The sha256 of the key figures file `record` was scored under: its scorer's, or
    for a scorer that names none, the key its directory's manifest names last."""
    return stored.scorer(record).get("key_figures_sha256", manifest_key)


def _by_rule(
    record: Mapping[str, Any],
    reply: str,
    figures: Mapping[str, key_figures.Key],
    harm: Mapping[str, Mapping[str, Any]],
    *,
    figures_sha256: str,
    key_moved: bool,
) -> dict[str, Any]:
    """`record` scored by the rule under the code as it stands and `figures`, the
    file `figures_sha256` names. A Studio record's card verdict is dropped where the
    key moved (`key_moved`)."""
    out = {k: v for k, v in record.items() if k not in {"judge", "rule_passed", "scoring_error"}}
    out["scorer"] = judge.rule_identity(figures_sha256)
    if key_moved and "card_passed" in record:
        out |= {"card_passed": None, "card_matched": None, "card_scoring_error": CARD_KEY_MOVED}
    if record["set"] == "main":
        score = scoring.key_pass(figures[record["task"]], reply)
        out |= {"passed": score.passed, "matched": list(score.matched), "named": list(score.named)}
    elif record["set"] == "no_harm":
        out["passed"] = scoring.case_pass(harm[record["task"]], reply)
    return out


async def rescore(
    directory: Path,
    records: Sequence[dict[str, Any]],
    figures: Mapping[str, key_figures.Key],
    *,
    figures_sha256: str,
    manifest_key: str | None,
    every: bool,
    by_rule: bool,
    jev: judge.Jev | None,
) -> list[dict[str, Any]]:
    """`records` with each one chosen scored again under `figures`, the file
    `figures_sha256` names: every record where `every`, else each main record with
    no verdict. `manifest_key` is the key `_scored_key` reads for a record whose
    scorer names none."""
    harm = {c["id"]: c for c in cases.load_no_harm()}
    questions = _questions()
    gate = asyncio.Semaphore(IN_FLIGHT)

    async def one(record: dict[str, Any]) -> dict[str, Any]:
        if not every and not (record["set"] == "main" and record.get("passed") is None):
            return record
        reply = _reply(directory, record)
        if not every:
            # The rule's verdict stands; only the judge's was missing.
            ruled = {**record, "passed": record["rule_passed"]}
        else:
            ruled = _by_rule(
                record,
                reply,
                figures,
                harm,
                figures_sha256=figures_sha256,
                key_moved=_scored_key(record, manifest_key) != figures_sha256,
            )
        if by_rule or record["set"] != "main" or jev is None:
            return ruled
        async with gate:
            return await judge.overlay(
                ruled,
                figures[record["task"]],
                questions[record["task"]],
                reply,
                jev=jev,
                key_figures_sha256=figures_sha256,
            )

    return list(await asyncio.gather(*(one(r) for r in records)))


def _write(out: Path, records: Sequence[Mapping[str, Any]]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / stored.RECORDS
    staged = path.with_suffix(".jsonl.new")
    staged.write_text("".join(json.dumps(r) + "\n" for r in records))
    staged.replace(path)


def _note(source: Path, out: Path, entry: Mapping[str, Any]) -> None:
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.setdefault("rescored", []).append(dict(entry))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


def _manifest_key(directory: Path) -> str | None:
    """The key figures file `directory`'s manifest names last.

    Raises:
        SystemExit: `directory` holds no `manifest.json`.
    """
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"{directory} holds no manifest.json, so the key figures its records were "
            "scored under are unknown"
        )
    manifest = json.loads(manifest_path.read_text())
    entries = manifest.get("rescored") or manifest.get("stages") or manifest.get("runs") or []
    return entries[-1].get("key_figures_sha256") if entries else None


async def _connect(client: httpx2.AsyncClient) -> judge.Jev:
    try:
        jev = judge.connect(client)
        await jev.preflight()
    except (judge.JudgeUnavailableError, judge.JudgeAnswerError) as error:
        raise SystemExit(f"the judge cannot score: {error}") from None
    return jev


# --- the replay fixtures -------------------------------------------------------------


def fixture_requests(
    fixtures: Path = FIXTURES, key_file: Path = cases.KEY_FIGURES
) -> list[tuple[dict[str, Any], key_figures.Key, judge.Request]]:
    """Each fixture reply with its task's key and the request the judge builds for
    it, from the committed key (`cases/key_figures.json`) and alias table, so a
    rebuilt key moves the requests until the answers are recorded again."""
    keys = json.loads(key_file.read_text())["tasks"]
    replies = json.loads((fixtures / "replies.json").read_text())["replies"]
    out = []
    for reply in replies:
        key = key_figures.key_from_json(keys[reply["task"]])
        out.append((reply, key, judge.request(key, reply["question"], reply["reply"])))
    return out


async def record_fixtures(fixtures: Path = FIXTURES) -> int:
    """Ask Jev for each fixture request no answer is recorded for; drop the rest."""
    path = fixtures / "answers.json"
    held = json.loads(path.read_text())["answers"] if path.exists() else {}
    bodies = {
        judge.digest(sent.body): sent.body
        for _, _, sent in fixture_requests(fixtures)
        if sent.body is not None
    }
    async with httpx2.AsyncClient() as client:
        jev = await _connect(client)
        missing = [d for d in bodies if d not in held]
        asked = await asyncio.gather(*(jev.ask(bodies[d]) for d in missing))
    answers = {d: held[d] for d in bodies if d in held} | dict(zip(missing, asked, strict=True))
    body = {"model": judge.JUDGE_MODEL, "answers": dict(sorted(answers.items()))}
    path.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    print(f"{len(missing)} asked, {len(held.keys() - bodies.keys())} dropped -> {path}")
    return 0


# --- the command ---------------------------------------------------------------------


async def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path, nargs="?")
    parser.add_argument("--key-figures", type=Path, default=cases.KEY_FIGURES)
    parser.add_argument("--all", action="store_true", help="score every record again")
    parser.add_argument("--scorer", choices=("judge", "rule"), default="judge")
    parser.add_argument("--out", type=Path, help="write here, not over RUN_DIR")
    parser.add_argument("--record-fixtures", action="store_true")
    args = parser.parse_args(argv)
    if args.record_fixtures:
        return await record_fixtures()
    if args.run_dir is None:
        parser.error("RUN_DIR is required")
    if args.scorer == "rule" and not args.all:
        parser.error("--scorer rule scores every record: pass --all")
    if args.out is not None and args.out.resolve() == args.run_dir.resolve():
        parser.error("--out names RUN_DIR: leave it out to score in place")
    figures_sha256 = key_figures.file_sha256(args.key_figures)
    manifest_key = _manifest_key(args.run_dir)
    records = stored.read(args.run_dir)
    if not args.all:
        try:
            stored.resumable(
                records,
                main=judge.identity(figures_sha256),
                other=judge.rule_identity(figures_sha256),
            )
        except stored.RecordsRefusedError as error:
            raise SystemExit(f"{args.run_dir}: {error}; score every record with --all") from None
    figures = {
        t: key_figures.key_from_json(f)
        for t, f in json.loads(args.key_figures.read_text())["tasks"].items()
    }
    if args.scorer == "judge" and (unitless := judge.unitless(figures)):
        raise SystemExit(f"--key-figures holds figures with no unit: {unitless[:5]}")
    async with httpx2.AsyncClient() as client:
        jev = None if args.scorer == "rule" else await _connect(client)
        rescored = await rescore(
            args.run_dir,
            records,
            figures,
            figures_sha256=figures_sha256,
            manifest_key=manifest_key,
            every=args.all,
            by_rule=jev is None,
            jev=jev,
        )
    out = args.out or args.run_dir
    _write(out, rescored)
    if out != args.run_dir and (args.run_dir / "traces").is_dir():
        # `score.py OUT` reads the replies there to fill a verdict Jev left null.
        shutil.copytree(args.run_dir / "traces", out / "traces", dirs_exist_ok=True)
    scorer = judge.rule_identity(figures_sha256) if jev is None else judge.identity(figures_sha256)
    _note(args.run_dir, out, {"scorer": scorer, "key_figures_sha256": figures_sha256})
    agreement = stored.write_disagreements(rescored, out)
    unscored = sum(r.get("passed") is None for r in rescored)
    main_runs = [r for r in rescored if r["set"] == "main"]
    print(
        f"{sum(bool(r['passed']) for r in main_runs)}/{len(main_runs)} main records pass; "
        f"{unscored} without a verdict; agreement {agreement} -> {out}"
    )
    return 1 if unscored else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

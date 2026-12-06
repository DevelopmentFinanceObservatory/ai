"""The one reader of a run directory's `records.jsonl`, and the scorer report.

Every record a decision, a summary or a comparison counts must hold a verdict and
come from one scorer. A record whose `passed` is null (Jev failed while the run
went on, `x1host.judge`) is refused until `score.py` scores it. So is a set whose
records, within one scoring set (`main`, `no_harm`, `pilot`), name more than one
scorer identity (`judge.identity`, `judge.rule_identity`), and a comparison of two
sets whose main records do. An identity names the key figures file the records
were scored under, so records scored under two keys never mix. A record from
before scorers were recorded has the identity `UNRECORDED`, which matches only
itself.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

RECORDS = "records.jsonl"
DISAGREEMENTS = "disagreements.jsonl"
DISAGREEMENTS_MD = "disagreements.md"
UNRECORDED: dict[str, Any] = {"name": "unrecorded"}


class RecordsRefusedError(ValueError):
    """Records that cannot be counted: a null verdict, or scorers mixed."""


def read(directory: Path, *, repair: bool = False) -> list[dict[str, Any]]:
    """Every record in `directory`, none where it holds no file. A last line torn
    by a killed run is left out, and with `repair`, cut from the file."""
    path = directory / RECORDS
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    try:
        last = [json.loads(lines[-1])] if lines else []
    except json.JSONDecodeError:
        print(f"warning: {path} ends in a torn line, left out: {lines[-1][:80]!r}", file=sys.stderr)
        lines.pop()
        last = []
        if repair:
            path.write_text("".join(line + "\n" for line in lines))
    return [json.loads(line) for line in lines[: len(lines) - len(last)]] + last


def scorer(record: Mapping[str, Any]) -> dict[str, Any]:
    """The identity of the scorer that gave `record` its verdict."""
    return dict(record.get("scorer") or UNRECORDED)


def _key(identity: Mapping[str, Any]) -> str:
    return json.dumps(identity, sort_keys=True)


def refusals(records: Iterable[Mapping[str, Any]]) -> list[str]:
    """Each reason `records` cannot be counted."""
    found: list[str] = []
    unscored = [r for r in records if r.get("passed") is None]
    if unscored:
        first = unscored[0]
        found.append(
            f"{len(unscored)} records hold no verdict (first: {first['task']} "
            f"{first.get('arm')} r{first.get('rep')} a{first.get('attempt')}); "
            "score them with score.py"
        )
    by_set: dict[str, set[str]] = {}
    for record in records:
        by_set.setdefault(str(record.get("set")), set()).add(_key(scorer(record)))
    found += [
        f"the {name} records were scored by {len(identities)} scorers: {sorted(identities)}"
        for name, identities in sorted(by_set.items())
        if len(identities) > 1
    ]
    return found


def checked(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """`records` as given, once `refusals` finds none.

    Raises:
        RecordsRefusedError: A record holds no verdict, or scorers are mixed.
    """
    if found := refusals(records):
        raise RecordsRefusedError("; ".join(found))
    return list(records)


def load(directory: Path) -> list[dict[str, Any]]:
    """`directory`'s records, `checked`."""
    return checked(read(directory))


def same_scorer(
    mine: Iterable[Mapping[str, Any]], theirs: Iterable[Mapping[str, Any]], *, theirs_name: str
) -> None:
    """Refuse to compare two sets whose main records name other scorers.

    Raises:
        RecordsRefusedError: The scorers differ.
    """
    a = {_key(scorer(r)) for r in mine if r.get("set") == "main"}
    b = {_key(scorer(r)) for r in theirs if r.get("set") == "main"}
    if a and b and a != b:
        raise RecordsRefusedError(
            f"{theirs_name} was scored by {sorted(b)}, this set by {sorted(a)}; "
            f"rescore {theirs_name} with score.py first"
        )


def resumable(
    records: Iterable[Mapping[str, Any]],
    *,
    main: Mapping[str, Any],
    other: Mapping[str, Any] | None = None,
) -> None:
    """Refuse to add records to `records` when those held name another scorer than
    the one a resumed run writes: `main` for main records, `other` for the rest.

    Raises:
        RecordsRefusedError: A held record names another scorer.
    """
    for record in records:
        wanted = main if record.get("set") == "main" or other is None else other
        if _key(scorer(record)) != _key(wanted):
            raise RecordsRefusedError(
                f"{record['task']} {record.get('arm') or ''} was scored by {scorer(record)}, "
                f"and this run scores with {dict(wanted)}; rescore the directory with "
                "score.py or write to another"
            )


# --- the judge against the rule ------------------------------------------------------


def _judged(records: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [
        r
        for r in records
        if r.get("set") == "main"
        and r.get("void") is None
        and r.get("judge") is not None
        and r.get("passed") is not None
    ]


def agreement(records: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """How often the judge's verdict and the rule's agree over the judged main
    records that are not void, and how many replies gave the judge no candidate."""
    judged = _judged(records)
    return {
        "agree": sum(bool(r["passed"]) == bool(r["rule_passed"]) for r in judged),
        "of": len(judged),
        "judge_only_pass": sum(bool(r["passed"]) and not r["rule_passed"] for r in judged),
        "rule_only_pass": sum(bool(r["rule_passed"]) and not r["passed"] for r in judged),
        "no_candidate": sum(bool(r["judge"]["no_candidate"]) for r in judged),
    }


def _name(record: Mapping[str, Any]) -> str:
    parts = [record["task"], record.get("arm"), record.get("stage")]
    parts += [f"r{record['rep']}" if "rep" in record else None, f"a{record.get('attempt')}"]
    return " ".join(str(p) for p in parts if p is not None)


def _rows(record: Mapping[str, Any]) -> list[str]:
    figures = record["judge"]["figures"]
    rows = [
        f"| {f['step']} | {c['quote']} | {c['read_as']} | {c['noul']:.2f} |"
        for f in figures
        for c in f["candidates"]
    ]
    rows += [f"| {f['step']} | (no candidate) | | |" for f in figures if not f["candidates"]]
    return [row.replace("\n", " ") for row in rows]


def write_disagreements(records: Iterable[Mapping[str, Any]], out: Path) -> dict[str, int]:
    """Write each judged main record whose verdicts differ to `disagreements.jsonl`
    and `disagreements.md` in `out`, and return `agreement`."""
    judged = _judged(records)
    differ = [r for r in judged if bool(r["passed"]) != bool(r["rule_passed"])]
    with (out / DISAGREEMENTS).open("w") as sink:
        for record in differ:
            sink.write(json.dumps(record) + "\n")
    lines = ["# Judge against rule", ""]
    for record in differ:
        judge = "pass" if record["passed"] else "fail"
        rule = "pass" if record["rule_passed"] else "fail"
        lines += [
            f"## {_name(record)}: judge {judge}, rule {rule}",
            "",
            f"Rule matched: {record.get('matched')}",
            "",
            "| figure | quote | read as | noul |",
            "|---|---|---|---|",
            *_rows(record),
            "",
        ]
    (out / DISAGREEMENTS_MD).write_text("\n".join(lines))
    return agreement(judged)

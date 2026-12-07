from __future__ import annotations

from typing import cast

from harness.plan.model.requirements import HistorySplit, origin_of
from harness.plan.model.text import authored_text
from harness.plan.terms.records import AmbiguousEntityReading


def authored_answer(answer: dict[str, object], split: HistorySplit) -> dict[str, object]:
    """`answer` naming each requirement by the id the model wrote, under the plan's `split`.

    `answer` is a referral as the planner reads it, or a translation verdict
    carrying `named_in_place_of_across`. The draft translation runs on holds
    the copies the split of whole-history reads added
    (`Plan.rolling_copies`). Discovery, the compiler and the referral saved
    in session state name a copy by its own id, which the model did not write
    and cannot patch or pin, so the answer it reads names the copy's origin
    (`harness.plan.model.requirements.origin_of`) in `requirement_id`, each stale pin's and each
    named group's, each entity candidate's `pick`, and in the
    prose of `reason` and each `repair`. Discovery and the compiler build
    that prose with ids interpolated at dozens of sites, so it is rewritten
    here (`harness.plan.model.text.authored_text`).

    The model pins one source on the origin, and the split gives the copy
    its own window of it, so what the referral offers or withholds for the
    copy it offers or withholds for the origin
    (`harness.pipeline.translation.referral.Referral.offered`). The referral and its stale
    pins name each origin once: entries naming the same origin once mapped
    join, the origin's own entry first, each candidate and withheld source
    listed once, and the first `repair` stated kept. A named group
    repeating one before it is dropped.
    """
    if not split.names():
        return answer

    def prose(entry: dict[str, object]) -> dict[str, object]:
        return entry | {
            field: authored_text(text, split.names(), sums=split.summing())
            for field in ("reason", "repair")
            if isinstance(text := entry.get(field), str)
        }

    def named(entries: object) -> list[dict[str, object]]:
        return [
            prose(entry | {"requirement_id": origin_of(split, str(entry["requirement_id"]))})
            for entry in cast("list[dict[str, object]]", entries)
        ]

    def own_first(entries: list[tuple[str, dict[str, object]]]) -> list[dict[str, object]]:
        """`entries`, each keyed by the id it named, the origin's own before its copies'."""
        copies = split.origins()
        return [entry for _, entry in sorted(entries, key=lambda pair: pair[0] in copies)]

    def joined(entries: list[dict[str, object]]) -> dict[str, object]:
        """The candidates and withheld sources of `entries`, each listed once, and the first repair."""
        fields: dict[str, object] = {}
        for field in ("candidates", "withheld"):
            listed: list[object] = []
            for entry in entries:
                listed += [
                    item
                    for item in cast("list[object]", entry.get(field) or [])
                    if item not in listed
                ]
            if listed:
                fields[field] = listed
        if repairs := [entry["repair"] for entry in entries if entry.get("repair")]:
            fields["repair"] = repairs[0]
        return fields

    mapped = prose(answer)
    if isinstance(requirement_id := answer.get("requirement_id"), str):
        authored_id = origin_of(split, requirement_id)
        mapped["requirement_id"] = authored_id
        if "ambiguous_entities" in answer:
            mapped["ambiguous_entities"] = [
                AmbiguousEntityReading.model_validate(reading)
                .picked_under(authored_id)
                .model_dump(mode="json")
                for reading in cast("list[dict[str, object]]", answer["ambiguous_entities"])
            ]
    if "stale_pins" in answer:
        by_origin: dict[str, list[tuple[str, dict[str, object]]]] = {}
        for pin in cast("list[dict[str, object]]", answer["stale_pins"]):
            step_id = str(pin["requirement_id"])
            by_origin.setdefault(origin_of(split, step_id), []).append((step_id, prose(pin)))
        if isinstance(requirement_id, str) and (
            shared := by_origin.pop(origin_of(split, requirement_id), None)
        ):
            mapped |= joined(own_first([(requirement_id, mapped), *shared]))
        stale_pins: list[dict[str, object]] = []
        for origin, entries in by_origin.items():
            ordered = own_first(entries)
            stale_pins.append(ordered[0] | joined(ordered) | {"requirement_id": origin})
        mapped["stale_pins"] = stale_pins
    if "named_in_place_of_across" in answer:
        groups: list[dict[str, object]] = []
        for group in named(answer["named_in_place_of_across"]):
            if group not in groups:
                groups.append(group)
        mapped["named_in_place_of_across"] = groups
    return mapped

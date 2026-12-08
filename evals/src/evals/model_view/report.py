"""A capture written out: `run.json`, a transcript per journey, `index.md`; and the
diff of two captures."""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from evals.model_view.capture import Capture
from evals.model_view.normalise import Placeholders
from evals.model_view.record import Call
from evals.model_view.views import HOST_RULES, block_text, model_view

type Key = tuple[str, str, str]


def write(capture: Capture, out: Path) -> None:
    """Write `capture` to `out`: `run.json`, `<journey>.md` per journey, `index.md`.
    No file keeps a chart write token; `Placeholders.redact` masks it in `run.json`."""
    out.mkdir(parents=True, exist_ok=True)
    placeholders = Placeholders()
    views = normalised_views(capture.calls, placeholders)
    data = placeholders.redact(asdict(capture))
    for call, call_views in zip(data["calls"], views.values(), strict=True):
        call["views"] = call_views
    (out / "run.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")
    for journey in dict.fromkeys(call.journey for call in capture.calls):
        calls = [call for call in capture.calls if call.journey == journey]
        (out / f"{journey}.md").write_text(transcript(journey, calls, views, placeholders))
    (out / "index.md").write_text(index(capture, views, placeholders))


def normalised_views(
    calls: Sequence[Call], placeholders: Placeholders
) -> dict[Key, dict[str, str]]:
    """Each call's model view per host, normalised with the capture's one numbering."""
    return {
        (call.journey, call.step, call.profile): {
            rule.host: model_view(call, rule, placeholders=placeholders) for rule in HOST_RULES
        }
        for call in calls
    }


def transcript(
    journey: str,
    calls: Sequence[Call],
    views: dict[Key, dict[str, str]],
    placeholders: Placeholders,
) -> str:
    """The journey's calls as each host's model reads them, normalised."""
    lines = [f"# {journey}", ""]
    for call in calls:
        lines += [
            f"## {call.step} · {call.tool} · {call.profile}",
            "",
            f"Status: {call.status}"
            + (f" ({placeholders.text(call.error)})" if call.error else "")
            + f". {call.elapsed_ms} ms. Content: {_block_sizes(call)}.",
            "",
        ]
        if call.note:
            lines += [f"Note: {call.note}", ""]
        lines += [
            "Arguments:",
            "",
            _fenced(json.dumps(placeholders.data(call.args), ensure_ascii=False, indent=1)),
            "",
        ]
        by_host = views[(call.journey, call.step, call.profile)]
        if len(set(by_host.values())) == 1:
            lines += ["Model view (every host):", "", _fenced(next(iter(by_host.values()))), ""]
        else:
            for rule in HOST_RULES:
                mark = "" if rule.verified else ", unverified"
                lines += [f"Model view ({rule.host}{mark}):", "", _fenced(by_host[rule.host]), ""]
        if call.meta:
            meta = placeholders.data(call.meta)
            lines += [
                "`_meta` (no model reads it):",
                "",
                _fenced(json.dumps(meta, ensure_ascii=False, indent=1)),
                "",
            ]
    return "\n".join(lines)


def index(capture: Capture, views: dict[Key, dict[str, str]], placeholders: Placeholders) -> str:
    """The run's per-call size table, the id-in-text check, failures and host rules."""
    hosts = [rule.host for rule in HOST_RULES]
    lines = [
        f"# Model view capture {capture.run}",
        "",
        f"Server: {capture.url}/mcp/. Profiles: {', '.join(capture.profiles)}. "
        f"Tools listed: {len(capture.tools)} ({_size(capture.tools)} chars in tools/list). "
        f"Instructions: {len(capture.instructions or '')} chars.",
        "",
        "## Calls",
        "",
        "Chars count what each host's model reads (`views`); `content` is every content block, "
        "`structured` and `_meta` are the compact JSON.",
        "",
        "| journey | step | profile | tool | status | ms | blocks | content | structured | _meta | "
        + " | ".join(hosts)
        + " |",
        "|" + " --- |" * (10 + len(hosts)),
    ]
    for call in capture.calls:
        by_host = views[(call.journey, call.step, call.profile)]
        cells = [
            call.journey,
            call.step,
            call.profile,
            call.tool,
            call.status,
            str(call.elapsed_ms),
            str(len(call.content)),
            str(sum(len(block_text(block)) for block in call.content)),
            str(_size(call.structured_content)) if call.structured_content is not None else "",
            str(_size(call.meta)) if call.meta else "",
            *(str(len(by_host[host])) for host in hosts),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Ids a later call needs, in the text the model reads", ""]
    checks = [(call, check) for call in capture.calls for check in call.id_checks]
    if checks:
        lines += [
            "| journey | step | profile | key | id | read from | in text |",
            "|" + " --- |" * 7,
        ]
        lines += [
            f"| {call.journey} | {call.step} | {call.profile} | {check.key} | "
            f"`{placeholders.text(check.value)}` | {check.source} | {'yes' if check.in_text else 'NO'} |"
            for call, check in checks
        ]
    else:
        lines.append("No call offered an id.")
    lines += ["", "## Steps that did not answer", ""]
    unanswered = [call for call in capture.calls if call.status != "ok"]
    lines += [
        f"- {call.journey}/{call.step} ({call.profile}, {call.tool}): {call.status}"
        f"{': ' + placeholders.text(call.error) if call.error else ': ' + placeholders.text(_first_line(call))}"
        for call in unanswered
    ] or ["None."]
    if capture.failures:
        lines += ["", "## Journeys stopped by a missing reference", ""]
        lines += [f"- {placeholders.text(failure)}" for failure in capture.failures]
    lines += ["", "## Host rules", ""]
    lines += [
        f"- {rule.host}: reads `{rule.reads}`; {rule.basis}"
        + ("." if rule.verified else " (unverified).")
        for rule in HOST_RULES
    ]
    return "\n".join(lines) + "\n"


def diff(before: Path, after: Path) -> str:
    """Markdown comparing two captures' `run.json`: per journey and step, the size
    deltas and a unified diff of the normalised model views."""
    old, new = _load(before), _load(after)
    lines = [f"# Model view diff: {before.name} -> {after.name}", ""]
    for key in list(dict.fromkeys([*old, *new])):
        journey, step, profile = key
        heading = f"## {journey} / {step} · {profile}"
        if key not in new or key not in old:
            lines += [heading, "", "Only in " + ("before." if key in old else "after."), ""]
            continue
        a, b = old[key], new[key]
        delta = _view_chars(b) - _view_chars(a)
        changed = list(
            difflib.unified_diff(
                _view_lines(a), _view_lines(b), "before", "after", lineterm="", n=2
            )
        )
        if not changed and a["status"] == b["status"]:
            continue
        lines += [
            heading,
            "",
            f"Status {a['status']} -> {b['status']}. Claude.ai view {_view_chars(a)} -> "
            f"{_view_chars(b)} chars ({delta:+d}).",
            "",
            _fenced("\n".join(changed), language="diff"),
            "",
        ]
    if len(lines) == 2:
        lines.append("No model view changed.")
    return "\n".join(lines) + "\n"


def _load(directory: Path) -> dict[Key, dict[str, Any]]:
    data = json.loads((directory / "run.json").read_text())
    return {(c["journey"], c["step"], c["profile"]): c for c in data["calls"]}


def _view_lines(call: dict[str, Any]) -> list[str]:
    views: dict[str, str] = call["views"]
    if len(set(views.values())) == 1:
        return next(iter(views.values())).splitlines()
    out: list[str] = []
    for host, text in views.items():
        out += [f"=== {host}", *text.splitlines()]
    return out


def _view_chars(call: dict[str, Any]) -> int:
    return len(call["views"][HOST_RULES[0].host])


def _block_sizes(call: Call) -> str:
    if not call.content:
        return "no blocks"
    sizes = ", ".join(f"{block.get('type')} {len(block_text(block))}" for block in call.content)
    return f"{sizes} chars"


def _first_line(call: Call) -> str:
    text = next((str(b.get("text", "")) for b in call.content if b.get("type") == "text"), "")
    return text.strip().splitlines()[0][:200] if text.strip() else "(no text)"


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _fenced(text: str, *, language: str = "text") -> str:
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{text}\n{fence}"

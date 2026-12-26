"""Record dfo-apis' answers to each calculation `RecordedDerives` serves.

    DFO_APIS_URL=<a dfo-apis with /v2 datasets> python -m testkit.derives.record [name ...]

Runs each calculation of `CALCULATIONS`, `CALLS`, `FORM_CALLS` and `QUEUED` through
`common.apis.derive`, and the reads of `SOURCES`, or the ones named, and writes
`recordings/<name>.json`. `forms` names every calculation of `FORM_CALLS`. The builds are stored
on the dfo-apis it calls. It sends about four requests a calculation, spaced to stay under
fifteen a minute. A Cloud Run service, an `https` host that ends in `.run.app`, gets an identity
token from `gcloud auth print-identity-token`. A proxy on this machine gets none and adds its own,
and any other address is refused.

The token reaches no file: a recording keeps the path, body and named headers of each exchange,
`_KEPT_HEADERS`, a stand-in for the address of each file, and no `trace_id`. It exits 1 naming
each calculation that dfo-apis did not build, `refused_step` aside, which is one it refuses.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping
from typing import Any, override

import httpx2
from common.apis.auth import TOKEN_HEADER, AuthProvider
from common.apis.client import LiveApisClient
from common.apis.derive import DATASETS_ROUTE, DerivedVersion, build_derived, derived_rows
from common.apis.errors import ApisCallError
from common.apis.versions import post_version_request, read_version
from common.service.call_limit import CallDeadline

from testkit.derives import RECORDINGS

# Aid from 32 donors to Ghana and Kenya, 2018 to 2022.
_AID = "spec_9bfd7eb76f66bbc9260b607d7ad6aa00"
# External debt of Ghana.
_DEBT = "spec_0dd96154409f7b37474d049a1262f8f2"
# Aid to three sectors.
_SECTORS = "spec_ea104fa976f805a5fb8f464a054dccdf"

type _Step = dict[str, Any]


def _step(name: str, op: str, source: str, **members: Any) -> _Step:
    return {"as": name, "op": op, "input": source, **members}


def _where(name: str, column: str, *codes: str) -> _Step:
    return _step(name, "filter", "aid", where={"column": column, "in": list(codes)})


_TOTAL = _step("total", "aggregate", "aid", by="recipient")
_BY_DONOR = _step("donors", "aggregate", "aid", by=["provider"])


def _derive(*steps: _Step, **inputs: str) -> dict[str, Any]:
    return {"inputs": inputs, "steps": list(steps)}


CALCULATIONS: dict[str, dict[str, Any]] = {
    "sum": _derive(_TOTAL, aid=_AID),
    "sum_of_datasets": _derive(
        _where("ghana", "recipient", "country/GHA"),
        _step("aid_total", "aggregate", "ghana", by="recipient"),
        _step("debt_total", "aggregate", "debt", by="recipient"),
        _step("both", "compare", "aid_total", of="debt_total", operation="sum"),
        aid=_AID,
        debt=_DEBT,
    ),
    "breakdown": _derive(
        _step(
            "sectors",
            "aggregate",
            "aid",
            by=[{"role": "crsPurpose", "level": 2}, "recipient"],
        ),
        aid=_SECTORS,
    ),
    "growth": _derive(
        _TOTAL,
        _step("growth", "growth", "total", operation="relative", period={"from": {"latest": -3}}),
        aid=_AID,
    ),
    "share": _derive(
        _where("ghana", "recipient", "country/GHA"),
        _step("total", "aggregate", "ghana", by="recipient"),
        _step("share", "share", "ghana", of="total", by="provider"),
        aid=_AID,
    ),
    "rank": _derive(
        _BY_DONOR,
        _step("top", "rank", "donors", by="value", limit=3, period=2022),
        aid=_AID,
    ),
    "rolling": _derive(
        _BY_DONOR,
        _step("top", "rank", "donors", by="value", limit=3, period={"last": 3}),
        aid=_AID,
    ),
    "comparison": _derive(
        _where("kenya", "recipient", "country/KEN"),
        _where("ghana", "recipient", "country/GHA"),
        _step("to_kenya", "aggregate", "kenya", by="provider"),
        _step("to_ghana", "aggregate", "ghana", by="provider"),
        _step("gap", "compare", "to_kenya", of="to_ghana"),
        aid=_AID,
    ),
    "refused_step": _derive(_step("sectors", "aggregate", "aid", by="crsPurpose"), aid=_AID),
}


def _call(*steps: _Step, **inputs: str) -> dict[str, Any]:
    """A calculation as `analysis_mcp.derive.compile` writes a verb call: its inputs are
    `in0`, `in1` and its steps `step0`, `step1`, in order."""
    named = [{"as": f"step{index}", **step} for index, step in enumerate(steps)]
    return {"inputs": inputs or {"in0": _AID}, "steps": named}


def _op(op: str, source: str, **members: Any) -> _Step:
    return {"op": op, "input": source, **members}


def _cut(code: str, source: str = "in0") -> _Step:
    return _op("filter", source, where={"column": "recipient", "in": [code]})


_TOP_3 = {"by": "value", "order": "desc", "limit": 3}
_LARGE = {"column": "value", "comparison": ">", "value": 2e7}
# The dataset of `call_aggregate`: total aid by recipient and year.
_TOTALS = "spec_dba335e395694bba7bb120151c1ee1ba"
# Aid to Kenya by donor, which holds the published total of DAC countries.
_KENYA = "spec_0b64f10a976ac8da64ef99607f42221d"


def _year(value: object, source: str = "in0", *, comparison: str = "=") -> _Step:
    where = {"column": "period", "comparison": comparison, "value": value}
    return _op("filter", source, where=where)


def _donor(code: str) -> _Step:
    return _op("filter", "in0", where={"column": "provider", "in": [code]})


_BY_DONOR_2020_TO_2022 = (
    _year(2020, comparison=">="),
    _year(2022, "step0", comparison="<="),
    _op("aggregate", "step1", by=["provider"], operation="sum", allow_sparse=True),
)
_SPAN = {"from": 2020, "to": 2022}

CALLS: dict[str, dict[str, Any]] = {
    "call_aggregate": _call(_op("aggregate", "in0", by=["recipient"], operation="sum")),
    "call_filter": _call(_cut("country/KEN"), _op("filter", "step0", where=_LARGE)),
    "call_rank": _call(
        _op("filter", "in0", where={"column": "period", "comparison": "=", "value": 2022}),
        _op("aggregate", "step0", by=["provider"], operation="sum", allow_sparse=True),
        _op("rank", "step1", **_TOP_3, period=2022),
    ),
    "call_rolling_rank": _call(
        _op("rank", "in0", **_TOP_3, period={"last": 3}),
        in0=_TOTALS,
    ),
    "call_share": _call(
        _cut("country/GHA"),
        _cut("country/GHA", "in1"),
        _op("share", "step0", of="step1", operation="share", by="provider", match="pooled"),
        in0=_AID,
        in1=_TOTALS,
    ),
    "call_compare": _call(
        _cut("country/KEN"),
        _op("aggregate", "step0", by=["provider"], operation="sum"),
        _cut("country/GHA"),
        _op("aggregate", "step2", by=["provider"], operation="sum"),
        _op("compare", "step1", of="step3", operation="difference"),
    ),
    "call_growth": _call(
        _op(
            "growth",
            "in0",
            operation="relative",
            period={"from": {"latest": -3}, "to": "latest"},
        ),
        in0=_TOTALS,
    ),
}

# The calls that need a dfo-apis whose `/v2` takes every form `analysis_mcp.derive.compile`
# writes. `python -m testkit.derives.record forms` records them all.
FORMS = "forms"
FORM_CALLS: dict[str, dict[str, Any]] = {
    "call_share_of_own_total": _call(
        _cut("country/GHA"),
        _op("share", "step0", of="step0", operation="share", by="provider", match="pooled"),
    ),
    "call_join": _call(_op("join", "in0", of="in1", by="recipient"), in0=_AID, in1=_TOTALS),
    "call_share_of_published_total": _call(
        _donor("country/USA"),
        _donor("DACCountriesTotal"),
        _op("share", "step0", of="step1", operation="share"),
        in0=_KENYA,
    ),
    "call_filter_latest": _call(_year("latest")),
    "call_filter_year_before": _call(_year({"latest": -1})),
    "call_rank_per_period": _call(
        *_BY_DONOR_2020_TO_2022, _op("rank", "step2", **_TOP_3, period=_SPAN, per_period=True)
    ),
    "call_rank_span": _call(*_BY_DONOR_2020_TO_2022, _op("rank", "step2", **_TOP_3, period=_SPAN)),
    "call_rank_every_line": _call(
        _op("rank", "in0", by="value", order="desc", limit="all", period=2022)
    ),
    "call_rank_partition": _call(
        _op("rank", "in0", **_TOP_3, period=2022, partition_by=["recipient"])
    ),
    "call_aggregate_years": _call(
        _op("aggregate", "in0", by=["provider"], operation="sum", period="all")
    ),
    "call_aggregate_sparse": _call(
        _op("aggregate", "in0", by=["crsPurpose"], operation="sum", allow_sparse=True),
        in0=_SECTORS,
    ),
    # The two datasets can end in different years. One calculation has one latest year, which
    # the version's `resolved_periods` states.
    "call_share_latest": _call(
        _year("latest"),
        _year("latest", "in1"),
        _op("share", "step0", of="step1", operation="share", by="recipient", match="keyed"),
        in0=_AID,
        in1=_DEBT,
    ),
    "call_compare_latest": _call(
        _year("latest"),
        _cut("country/GHA", "step0"),
        _op("aggregate", "step1", by=["period"], operation="sum"),
        _cut("country/KEN", "step0"),
        _op("aggregate", "step3", by=["period"], operation="sum"),
        _op("compare", "step2", of="step4", operation="difference"),
        in0=_TOTALS,
    ),
}
# The reads of the datasets the calls start from: the latest version of `_AID` with its
# rows, and the facts of `_TOTALS`.
SOURCES = "sources"

# The calculation whose build dfo-apis is asked to wait one second for, so it answers a job.
QUEUED = "queued"

# The calculation dfo-apis refuses.
REFUSED = "refused_step"

_KEPT_HEADERS = ("content-type", "location", "preference-applied", "retry-after")
_CITED = re.compile(r"https?://[^/]+/v/")
_FILES = "https://files.example/"
_PAUSE_S = 15.0


def _kept(value: object) -> Any:
    """`value` with no `trace_id` and with the site its versions are cited at replaced."""
    if isinstance(value, dict):
        return {name: _kept(member) for name, member in value.items() if name != "trace_id"}
    if isinstance(value, list):
        return [_kept(member) for member in value]
    return _CITED.sub("https://data.example/v/", value) if isinstance(value, str) else value


class _Recorder(httpx2.AsyncBaseTransport):
    """Sends each request to the network and keeps the exchange."""

    def __init__(self, *, cut_wait: bool) -> None:
        self._network = httpx2.AsyncHTTPTransport()
        self._cut_wait = cut_wait
        self.exchanges: list[dict[str, Any]] = []
        self.files: dict[str, str] = {}
        self._links: dict[str, str] = {}

    @override
    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if self._cut_wait and request.method == "POST" and "prefer" in request.headers:
            request.headers["prefer"] = "wait=1"
        response = await self._network.handle_async_request(request)
        content = await response.aread()
        kept = {name: response.headers[name] for name in _KEPT_HEADERS if name in response.headers}
        if response.status_code == 302:
            named = f"{_FILES}{request.url.path.split('/')[-2]}.{request.url.params['format']}"
            self._links[kept["location"]] = named
            kept["location"] = named
        is_json = kept.get("content-type", "").partition(";")[0].endswith("json")
        self.exchanges.append(
            {
                "method": request.method,
                "path": request.url.raw_path.decode(),
                "body": json.loads(request.content) if request.content else None,
                "reply": {
                    "status": response.status_code,
                    "headers": kept,
                    "body": _kept(json.loads(content)) if is_json else None,
                },
            }
        )
        return httpx2.Response(
            response.status_code,
            headers=_decoded_headers(response),
            content=content,
            request=request,
        )

    async def file(self, request: httpx2.Request) -> httpx2.Response:
        """The file store's answer, its bytes kept under the stand-in address."""
        response = await self._network.handle_async_request(request)
        content = await response.aread()
        self.files[self._links[str(request.url)]] = base64.b64encode(content).decode()
        return httpx2.Response(response.status_code, content=content)

    @override
    async def aclose(self) -> None:
        await self._network.aclose()


def _decoded_headers(response: httpx2.Response) -> dict[str, str]:
    """`response`'s headers without those of its encoding, which reading it has undone."""
    encoded = ("content-encoding", "content-length", "transfer-encoding")
    return {name: value for name, value in response.headers.items() if name not in encoded}


def _auth(token: str) -> AuthProvider:
    async def auth() -> Mapping[str, str]:
        return {TOKEN_HEADER: f"Bearer {token}"} if token else {}

    return auth


async def record(
    name: str, derive: dict[str, Any], *, base_url: str, token: str
) -> tuple[int, bool]:
    """Run `derive`, write its recording, and return the number of requests sent and whether
    dfo-apis built it."""
    recorder = _Recorder(cut_wait=name == QUEUED)
    deadline = CallDeadline.after(120.0)
    stored: dict[str, Any] = {"derive": derive, "read": {}, "dataset_id": None, "version_id": None}
    async with LiveApisClient(base_url=base_url, auth=_auth(token), transport=recorder) as client:
        try:
            version = await build_derived(client, derive, read={}, deadline=deadline)
            stored |= {
                "read": {each.name: each.built for each in version.inputs},
                "dataset_id": version.dataset_id,
                "version_id": version.version_id,
            }
            async with derived_rows(
                client,
                version,
                max_rows=10_000,
                deadline=deadline,
                storage=httpx2.MockTransport(recorder.file),
            ) as rows:
                print(f"{name}: {rows.frame.num_rows} rows, keys {rows.keys}, unit {rows.unit}")
        except ApisCallError as refused:
            print(f"{name}: refused {refused.status} {refused.code}")
    stored |= {"exchanges": recorder.exchanges, "files": recorder.files}
    (RECORDINGS / f"{name}.json").write_text(json.dumps(stored, indent=2) + "\n")
    return len(recorder.exchanges), stored["version_id"] is not None


async def record_sources(*, base_url: str, token: str) -> int:
    """Read the datasets of `SOURCES`, write their recording, and return the number of
    requests sent."""
    recorder = _Recorder(cut_wait=False)
    deadline = CallDeadline.after(120.0)
    async with LiveApisClient(base_url=base_url, auth=_auth(token), transport=recorder) as client:
        for dataset in (_AID, _TOTALS):
            await client.read_dataset_definition(dataset_id=dataset)
        latest = await post_version_request(client, _AID, wait=30, deadline=deadline)
        aid = str(latest.json()["id"])
        facts = await read_version(client, _AID, aid, deadline=deadline)
        totals = str(json.loads((RECORDINGS / "call_aggregate.json").read_text())["version_id"])
        await read_version(client, _TOTALS, totals, deadline=deadline)
        version = DerivedVersion(
            dataset_id=_AID,
            version_id=aid,
            inputs=(),
            warnings=(),
            members_left_out=(),
            resolved_periods=None,
            facts=facts,
        )
        async with derived_rows(
            client,
            version,
            max_rows=10_000,
            deadline=deadline,
            storage=httpx2.MockTransport(recorder.file),
        ) as rows:
            print(f"{SOURCES}: {rows.frame.num_rows} rows, keys {rows.keys}, unit {rows.unit}")
    stored = {
        "derive": {},
        "read": {_AID: aid, _TOTALS: totals},
        "dataset_id": None,
        "version_id": None,
        "exchanges": recorder.exchanges,
        "files": recorder.files,
    }
    (RECORDINGS / f"{SOURCES}.json").write_text(json.dumps(stored, indent=2) + "\n")
    return len(recorder.exchanges)


async def _unbuilt(*, base_url: str, token: str) -> str:
    """A dataset with no version, so a calculation over it takes dfo-apis more than a
    second: `_AID` over a span of years that follows the clock."""
    spans = [(first, last) for first in range(1970, 2000) for last in range(2005, 2023)]
    first, last = spans[int(time.time()) % len(spans)]
    edit = {"base": _AID, "set": {"window": {"kind": "range", "from": first, "to": last}}}
    async with LiveApisClient(base_url=base_url, auth=_auth(token)) as client:
        answer = await client.request("POST", DATASETS_ROUTE, route=DATASETS_ROUTE, json=edit)
    return answer.json()["id"]


def _identity_token() -> str:
    command = ["gcloud", "auth", "print-identity-token"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def _token(base_url: str) -> str:
    """The identity token to send to `base_url`: none to a proxy on this machine, the caller's
    to a Cloud Run service over `https`.

    Raises:
        SystemExit: `base_url` is neither.
    """
    url = httpx2.URL(base_url)
    if url.host in ("localhost", "127.0.0.1"):
        return ""
    if url.scheme == "https" and url.host.endswith(".run.app"):
        return _identity_token()
    raise SystemExit(f"{base_url} is no proxy on this machine and no https address of Cloud Run")


async def main(names: list[str]) -> None:
    names = [each for name in names for each in (FORM_CALLS if name == FORMS else (name,))]
    if unknown := set(names) - {*CALCULATIONS, *CALLS, *FORM_CALLS, SOURCES, QUEUED}:
        raise SystemExit(f"no calculation named {', '.join(sorted(unknown))}")
    base_url = os.environ["DFO_APIS_URL"]
    token = _token(base_url)
    sent, unbuilt = 0, []
    for name in names or (*CALCULATIONS, *CALLS, *FORM_CALLS, SOURCES, QUEUED):
        if name == SOURCES:
            sent += await record_sources(base_url=base_url, token=token)
            continue
        if name == QUEUED:
            sent += 1
            derive = _derive(_TOTAL, aid=await _unbuilt(base_url=base_url, token=token))
        else:
            derive = (CALCULATIONS | CALLS | FORM_CALLS)[name]
        requests, built = await record(name, derive, base_url=base_url, token=token)
        sent += requests
        if not built and name != REFUSED:
            unbuilt.append(name)
        await asyncio.sleep(_PAUSE_S)
    print(f"{sent} requests")
    if unbuilt:
        raise SystemExit(f"dfo-apis did not build {', '.join(unbuilt)}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))

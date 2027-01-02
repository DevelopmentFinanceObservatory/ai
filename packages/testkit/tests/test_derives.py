"""The calculations to record are ones dfo-apis' contract admits, and the recorded derived
datasets hold nothing of the service or the person that recorded them."""

import re
from collections.abc import Mapping
from typing import Any

import pytest
from testkit import identity_v2
from testkit.derives import RECORDINGS, record, recording_names
from testkit.derives.record import CALCULATIONS, CALLS, FORM_CALLS

_PRIVATE = {
    "an address": r"https?://(?!data\.example/|files\.example/|docs\.developmentfinance\.org/"
    # The pages the publishers' citations link.
    r"|data-explorer\.oecd\.org/|datacatalog\.worldbank\.org/)",
    "an identity token": r"eyJ[\w-]+\.|Bearer |authorization",
    "a signed link": r"X-Goog-|Signature=",
    "an account": r"[\w.+-]+@[\w-]+\.[a-z]{2,}",
    "a trace": r"trace_id",
}


@pytest.mark.parametrize("name", recording_names())
def test_a_recording_names_no_address_token_or_account(name: str) -> None:
    text = (RECORDINGS / f"{name}.json").read_text()

    assert [kind for kind, form in _PRIVATE.items() if re.search(form, text, re.I)] == []


@pytest.mark.parametrize(
    "derive", [pytest.param(d, id=n) for n, d in (CALCULATIONS | CALLS | FORM_CALLS).items()]
)
def test_the_contract_admits_each_calculation_to_record(derive: Mapping[str, Any]) -> None:
    version = identity_v2.vector("no-family")["identity_version"]
    identity_v2.validate({"identity_version": version, **derive})


@pytest.mark.parametrize(
    ("origin", "token"),
    [
        ("http://localhost:8083", ""),
        ("https://apis-abc.a.run.app", "held"),
        ("http://apis-abc.a.run.app", None),
        ("https://apis.example", None),
        ("https://run.app.example", None),
    ],
)
def test_the_identity_token_goes_to_cloud_run_over_https_alone(
    monkeypatch: pytest.MonkeyPatch, origin: str, token: str | None
) -> None:
    monkeypatch.setattr(record, "_identity_token", lambda: "held")

    if token is None:
        with pytest.raises(SystemExit):
            record._token(origin)
    else:
        assert record._token(origin) == token

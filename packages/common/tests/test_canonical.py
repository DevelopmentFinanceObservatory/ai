"""`common.canonical`: the digests are persisted, so their values are pinned."""

from __future__ import annotations

import pytest
from common.canonical import canonical_digest

_PLAN = {
    "question": "Aid to Kenya, 2015-2022",
    "answer_mode": "table",
    "requirements": [{"id": "r1", "frame": "a", "unit": "USD"}],
    "decisions": [],
    "dropped_asks": ["ä café"],
}
_PROGRAM = {
    "translation": {"steps": [{"op": "sum_of", "args": {"frames": ["f1", "f2"], "weight": 0.1}}]},
    "issues": [],
    "refusal": None,
}
_ANSWER = ["dcid:b", "dcid:a", 1e21, -0.0, 3]


@pytest.mark.parametrize(
    ("content", "digest"),
    [
        (_PLAN, "aed278db3761b2f911d747fb77ee7aff757320237e6b99bfc2cc2c7bdf73ddbb"),
        (_PROGRAM, "cf3fd076672894acf9020a64e11ca3a9f22aebc3e60d7bb748e8f471822ddc06"),
        (_ANSWER, "8287aaa7f10bfd739bfdcef1132c624023e423279defde87ee23b7c11a5218a8"),
    ],
    ids=["plan", "program", "answer"],
)
def test_canonical_digest_keeps_persisted_values(content: object, digest: str) -> None:
    assert canonical_digest(content) == digest

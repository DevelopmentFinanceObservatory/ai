"""Run from the pinned apis checkout with PYTHONPATH=. like answer.py."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
from answer import Frame, SpecRoot, Stores, _rendered_key, _RenderedRoots


def main() -> None:
    spec = "spec_" + "1" * 32
    version = "cv_" + "2" * 32
    column = "observationAbout_type"
    plain = Mock(spec=Frame)
    source = _RenderedRoots(rendered={(spec, version, ()): plain}, stores=Stores())
    root = SpecRoot.model_validate({"spec_id": spec, "rendering": {"columns": [column]}})
    with pytest.raises(ValueError, match="Missing recorded rendering"):
        source.resolve(root, latest=False, trace_id=None)
    with pytest.raises(ValueError, match="selected-code sum"):
        source.resolve(root, latest=False, trace_id=None, codes={"sector": ["education"]})
    assert _rendered_key(f'{spec} {version} ["b", "a", "b"]') == (spec, version, ("a", "b"))


if __name__ == "__main__":
    main()

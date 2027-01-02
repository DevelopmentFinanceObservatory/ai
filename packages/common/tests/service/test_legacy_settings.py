"""Rollback coverage for the common client and record readers."""

import pytest
from common.service.settings import (
    BaseServiceSettings,
    reset_settings,
)

_SWITCHES = ("V2_GRAPH_ENABLED", "V2_PRESENTATION_ENABLED", "V2_COMPONENTS_ENABLED")


@pytest.mark.parametrize("mask", range(8))
def test_the_process_chooses_one_set_of_readers(monkeypatch: pytest.MonkeyPatch, mask: int) -> None:
    for bit, switch in enumerate(_SWITCHES):
        monkeypatch.setenv(switch, str(bool(mask & (1 << bit))))
    reset_settings()
    if mask not in {0, 7}:
        with pytest.raises(
            ValueError, match=r"V2_GRAPH_ENABLED.*V2_PRESENTATION_ENABLED.*V2_COMPONENTS_ENABLED"
        ):
            BaseServiceSettings()
        return
    selected = BaseServiceSettings().api_readers
    assert selected.native is (mask == 7)
    for switch in _SWITCHES:
        monkeypatch.setenv(switch, str(not selected.native))
    assert BaseServiceSettings().api_readers is selected
    reset_settings()
    assert BaseServiceSettings().api_readers.native is not selected.native

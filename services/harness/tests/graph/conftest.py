"""Fixtures of the graph tests."""

from typing import Any

import pytest
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.definitions.memory import InMemoryDefinitionStore

from ..support.graph.orchestrate_entry import jev  # noqa: F401 -- a fixture, found by name


@pytest.fixture
def definition_store() -> Any:
    store = InMemoryDefinitionStore()
    set_definition_store(store)
    yield store
    set_definition_store(None)

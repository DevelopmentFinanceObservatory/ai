"""The process-wide definition store shared by every data-mcp tool.

Built lazily on first use, mirroring `data_mcp.client_holder`: the deployed
topology runs data-mcp's FastMCP server in the harness's process and never calls
`data_mcp.server.main()`, so nothing would otherwise wire a store. A real
deployment's `server.py` lifespan calls `set_store()` with a store built from
config (GCS-backed when a bucket is configured, in-memory otherwise) before
any tool call can reach `get_store()`; tests do the same to preempt the lazy
default. `aclose_store()` is called from `server.py`'s lifespan on shutdown.

The lazy default itself is an in-memory store wrapped in
`CachingDefinitionStore`, so a caller that never wires a store still gets a
working one -- just not one any other process instance can see.
"""

from __future__ import annotations

from common.service.holder import Holder

from data_mcp.definition_store.caching import CachingDefinitionStore
from data_mcp.definition_store.memory import InMemoryDefinitionStore
from data_mcp.definition_store.protocol import DefinitionStore


def _default_store() -> DefinitionStore:
    return CachingDefinitionStore(InMemoryDefinitionStore())


_holder: Holder[DefinitionStore] = Holder(default_factory=_default_store)


def get_store() -> DefinitionStore:
    """Return the process-wide definition store, building an in-memory default lazily."""
    return _holder.get()


def set_store(store: DefinitionStore | None) -> None:
    """Set (or clear) the definition store tools call, preempting the lazy default."""
    _holder.set(store)


async def aclose_store() -> None:
    """Close the definition store, if one was ever set or lazily built.

    Called from `server.py`'s lifespan on shutdown.
    """
    await _holder.aclose()

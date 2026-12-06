"""The process-wide `Assembler` the tools call, and the release it was admitted with.

Mirrors `data_mcp.upstream.holder`, with one difference: there is no lazy
default. The lifespan is the only writer, calling `set_assembler` once
`release()` has proven the platform is reachable and admissible, and only
then registering the tools that call `get_assembler`. `get_assembler`
raising when nothing has been set is fail-closed and unreachable in normal
operation -- no tool exists for a caller to invoke before that window opens
or after shutdown puts back what the holder held before startup (nothing, in
a deployment).

The lifespan saves what the holder held before startup (`held`) and puts it back on
shutdown (`restore`).

`admitted_release` serves the harness the release's `catalog_version` and chart
limits, fixed for the life of the process like the mounted tool schemas.
"""

from __future__ import annotations

from presentation_mcp.assembler.contract import AdmittedRelease, Assembler


class _AssemblerHolder:
    def __init__(self) -> None:
        self._assembler: Assembler | None = None
        self._release: AdmittedRelease | None = None

    def set(self, assembler: Assembler | None, release: AdmittedRelease | None) -> None:
        if (assembler is None) != (release is None):
            msg = "an assembler is held with the release it was admitted with, or neither is"
            raise ValueError(msg)
        self._assembler = assembler
        self._release = release

    def get(self) -> Assembler:
        if self._assembler is None:
            msg = "no assembler is wired; the lifespan sets one before any tool is registered"
            raise RuntimeError(msg)
        return self._assembler

    def admitted(self) -> AdmittedRelease | None:
        return self._release


_holder = _AssemblerHolder()


def get_assembler() -> Assembler:
    """Return the process-wide assembler wired by the lifespan.

    Raises `RuntimeError` if called before the lifespan has wired one, or
    after shutdown has cleared it.
    """
    return _holder.get()


def admitted_release() -> AdmittedRelease:
    """Return the release presentation-mcp admitted at startup.

    Raises `RuntimeError` when none is held: presentation-mcp did not mount,
    because its release could not be fetched or admitted, or its lifespan has
    not started or has shut down.
    """
    release = _holder.admitted()
    if release is None:
        msg = (
            "no release is admitted; presentation-mcp did not mount, so the platform's "
            "release, and the chart limits it states, could not be read"
        )
        raise RuntimeError(msg)
    return release


def held_release() -> AdmittedRelease | None:
    """The release `admitted_release` returns, or `None` when none is held."""
    return _holder.admitted()


def held() -> tuple[Assembler | None, AdmittedRelease | None]:
    """What the holder holds now, for `restore` to put back."""
    return _holder._assembler, _holder._release


def restore(state: tuple[Assembler | None, AdmittedRelease | None]) -> None:
    """Put back what `held` returned. The lifespan calls it on shutdown, so it leaves
    the holder as it found it: empty in a deployment, and in a test holding a release
    of its own, that release."""
    _holder._assembler, _holder._release = state


def set_assembler(assembler: Assembler | None, release: AdmittedRelease | None = None) -> None:
    """Set the process-wide assembler with the release it was admitted with, or
    clear both with `set_assembler(None)`. Called only by the lifespan.

    Raises `ValueError` when one is given without the other.
    """
    _holder.set(assembler, release)

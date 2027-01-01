"""The process-wide `Assembler` the tools call, and the release it was admitted with.

There is no lazy default. Only the lifespan sets it, once the release is admitted and before it
registers the tools, so a missing assembler fails closed.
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


holder = _AssemblerHolder()


def get_assembler() -> Assembler:
    """Raises `RuntimeError` outside the lifespan."""
    return holder.get()


def admitted_release() -> AdmittedRelease:
    """Raises `RuntimeError` when presentation-mcp is not mounted."""
    release = holder.admitted()
    if release is None:
        msg = (
            "no release is admitted; presentation-mcp did not mount, so the platform's "
            "release, and the chart limits it states, could not be read"
        )
        raise RuntimeError(msg)
    return release


def held_release() -> AdmittedRelease | None:
    return holder.admitted()


def held() -> tuple[Assembler | None, AdmittedRelease | None]:
    return holder._assembler, holder._release


def restore(state: tuple[Assembler | None, AdmittedRelease | None]) -> None:
    holder._assembler, holder._release = state


def set_assembler(assembler: Assembler | None, release: AdmittedRelease | None = None) -> None:
    """Raises `ValueError` when one is given without the other."""
    holder.set(assembler, release)

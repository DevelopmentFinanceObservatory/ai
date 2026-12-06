"""The model surface Studio's agents run with, and the models evaluated on it.

The surface is the instruction set the orchestrator and the planner read
(`orchestrator.agent.INSTRUCTION`) and the orchestrator's tool descriptions
(`orchestrator.declarations`). `MODEL_SURFACES` names each model evaluated on
it, by its exact name, so a model it does not name runs nowhere.
`harness.server.create_app` checks `MODEL_NAME` and `PLANNER_MODEL_NAME`
against it (`check_surface_models`), and so do the evals that assemble a
studio of their own, and startup refuses a model it does not name.
"""

from __future__ import annotations

import hashlib
import re

from harness.settings import StudioHistory

# The models Studio runs, by name as the developer API is sent it
# (`resolved_model_name`).
MODEL_SURFACES: frozenset[str] = frozenset({"gemini-4-hydrogen"})

# The instruction set and tool descriptions each model span names
# (`surface_fingerprint`).
_PROMPT_VARIANT = "hydrogen"
_TOOL_DESCRIPTIONS = "minimal"


# The names Gemini serves: its own models, Gemma 4 and later, the model
# optimizer, a fine-tuned Vertex AI endpoint and a Vertex AI Gemini resource
# path.
_GEMINI_NAMES = re.compile(
    r"gemini-.*"
    r"|gemma-4.*"
    r"|model-optimizer-.*"
    r"|projects/.+/locations/.+/endpoints/.+"
    r"|projects/.+/locations/.+/publishers/google/models/gemini.+"
)


def gemini_model_name(model_name: str) -> str | None:
    """`model_name` as sent to Gemini when Gemini serves it, else None.

    A name with a `Gemini:` class prefix, in any case, names Gemini whatever
    follows, and is sent without the prefix. A name with any other prefix
    names another provider's model. An unprefixed name is Gemini's when it
    matches one of `_GEMINI_NAMES` whole.
    """
    prefix, colon, named = model_name.partition(":")
    if colon:
        return named if prefix.lower() == "gemini" else None
    return model_name if _GEMINI_NAMES.fullmatch(model_name) else None


class ModelNameRefusedError(RuntimeError):
    """A model setting names no model the Gemini developer API serves."""


class SurfaceRefusedError(RuntimeError):
    """A model setting names a model with no surface."""


def resolved_model_name(name: str, *, setting: str = "MODEL_NAME") -> str:
    """`name` as the Gemini developer API is sent it: any `Gemini:` class
    prefix dropped (`gemini_model_name`), so the
    orchestrator and Edit Card call one model under one name.

    A leading `models/` is dropped, so `models/gemini-4-hydrogen` names the
    same model as its bare name. `setting` names the variable `name` came from
    in a refusal.

    Raises:
        ModelNameRefusedError: `name` names no Gemini model, names none after its
            `Gemini:` prefix, or is a Vertex AI resource path, which the
            developer API serves no model under.
    """
    resolved = gemini_model_name(name.removeprefix("models/"))
    if resolved is not None:
        resolved = resolved.removeprefix("models/")
    if not resolved:
        raise ModelNameRefusedError(f"{setting} {name!r} names no Gemini model.")
    if resolved.startswith("projects/"):
        raise ModelNameRefusedError(
            f"{setting} {name!r} is a Vertex AI resource path, and the harness runs on "
            "the Gemini developer API, which serves no model by that name. Name the "
            "model as the developer API does: models/... or its bare name, with an "
            "optional Gemini: prefix."
        )
    return resolved


def _check_surface_model(name: str, *, setting: str) -> None:
    resolved = resolved_model_name(name, setting=setting)
    if resolved not in MODEL_SURFACES:
        raise SurfaceRefusedError(
            f"{setting} {name!r} names a model Studio has no surface for. "
            f"The models it runs: {', '.join(sorted(MODEL_SURFACES))}."
        )


def check_surface_models(*, model_name: str, planner_model_name: str) -> None:
    """Check that the orchestrator's `model_name` and the planner's
    `planner_model_name` both run on the surface.

    Raises:
        ModelNameRefusedError: Either names no model the developer API serves.
        SurfaceRefusedError: Either names a model `MODEL_SURFACES` lacks.
    """
    _check_surface_model(model_name, setting="MODEL_NAME")
    _check_surface_model(planner_model_name, setting="PLANNER_MODEL_NAME")


def surface_fingerprint(
    *, instruction: str | None, declarations: str, history: StudioHistory
) -> dict[str, str]:
    """The span attributes naming the model surface one model call was sent:
    the surface's instruction set and tool descriptions, the `history` arm of
    the turn that sent it (`harness.studio_state.TurnUsage.history`), and the
    first 12 hex digits of the sha256 of the system `instruction` (empty when
    none) and of the `declarations` as JSON."""
    return {
        "studio.surface.prompt_variant": _PROMPT_VARIANT,
        "studio.surface.tool_desc": _TOOL_DESCRIPTIONS,
        "studio.surface.history": history,
        "studio.surface.instruction_hash": _short_sha(instruction or ""),
        "studio.surface.declarations_hash": _short_sha(declarations),
    }


def _short_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


__all__ = [
    "MODEL_SURFACES",
    "ModelNameRefusedError",
    "SurfaceRefusedError",
    "check_surface_models",
    "gemini_model_name",
    "resolved_model_name",
    "surface_fingerprint",
]

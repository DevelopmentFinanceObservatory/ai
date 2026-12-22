"""The model Studio's agents run on, and the surface each model call names.

Studio's agents run on one model, `STUDIO_MODEL`, and fall back to one other,
`STUDIO_FALLBACK_MODEL`, when a model call is late (`harness.turn.budget`).
The orchestrator's and the
planner's instructions, the orchestrator's tool descriptions
(`harness.agents.orchestrator.declarations`) and the wording of some tool
results and referrals were written for `gemini-4-hydrogen` and are evaluated
on `STUDIO_MODEL`.
`harness.server.create_app` refuses to start when `MODEL_NAME` or
`PLANNER_MODEL_NAME` names another model, or when the `STUDIO_FALLBACK_MODEL`
environment setting names a model other than the constant of that name
(`check_studio_models`), or when a session title's model is outside
`TITLE_MODELS` (`resolved_title_models`).

Each model call's span names the surface it was sent
(`surface_fingerprint`).
"""

from __future__ import annotations

import hashlib
import re

from harness.settings import Settings, StudioHistory

# The model Studio's orchestrator, planner and Edit Card run on, by the name the
# developer API takes (`resolved_model_name`).
STUDIO_MODEL = "gemini-helium"

# The model a late call to `STUDIO_MODEL` is resent to, by the same name.
STUDIO_FALLBACK_MODEL = "gemini-3.8-flash"

# The models whose titles and whose thinking level `MINIMAL`, which the call that
# writes a session's title sends (`harness.agents.models.title.TitleWriter`), were
# tried. Gemini refuses the level on a model without it.
TITLE_MODELS = frozenset({"gemma-4-31b-it", "gemini-3.5-flash-lite"})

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
    """A model setting names a model other than `STUDIO_MODEL`, a fallback other
    than `STUDIO_FALLBACK_MODEL`, or a title model outside
    `TITLE_MODELS`."""


def resolved_model_name(name: str, *, setting: str = "MODEL_NAME") -> str:
    """`name` as the Gemini developer API takes it: any `Gemini:` class
    prefix dropped (`gemini_model_name`), so the orchestrator and Edit Card
    call one model under one name.

    A leading `models/` is dropped, so `models/gemini-helium` names the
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


def resolved_fallback_model(settings: Settings) -> str | None:
    """The fallback model `settings` names as the developer API takes it, or
    None when the fallback is off.

    Raises:
        ModelNameRefusedError: The name names no model the developer API serves.
    """
    if settings.studio_fallback_model is None:
        return None
    return resolved_model_name(settings.studio_fallback_model, setting="STUDIO_FALLBACK_MODEL")


def check_studio_models(
    *, model_name: str, planner_model_name: str, fallback_model_name: str | None
) -> None:
    """Refuse an orchestrator `model_name` or planner `planner_model_name` other
    than `STUDIO_MODEL`, and a `fallback_model_name` other than
    `STUDIO_FALLBACK_MODEL`. None switches the fallback off and passes.

    Raises:
        ModelNameRefusedError: A name names no model the developer API serves.
        SurfaceRefusedError: A name names the wrong model.
    """
    for setting, name in (("MODEL_NAME", model_name), ("PLANNER_MODEL_NAME", planner_model_name)):
        if resolved_model_name(name, setting=setting) != STUDIO_MODEL:
            raise SurfaceRefusedError(
                f"{setting} {name!r} names a model Studio is not evaluated on. "
                f"Studio runs {STUDIO_MODEL}."
            )
    if fallback_model_name is None:
        return
    setting = "STUDIO_FALLBACK_MODEL"
    if resolved_model_name(fallback_model_name, setting=setting) != STUDIO_FALLBACK_MODEL:
        raise SurfaceRefusedError(
            f"{setting} {fallback_model_name!r} names a model Studio's texts were not "
            f"written for. Studio falls back to {STUDIO_FALLBACK_MODEL}."
        )


def resolved_title_models(settings: Settings) -> list[str]:
    """The models `settings` names to write a session's title, in the order they are
    asked, as the developer API takes them. Empty when `STUDIO_TITLE_MODEL` is blank.

    Raises:
        ModelNameRefusedError: A name names no model the developer API serves.
        SurfaceRefusedError: A name is outside `TITLE_MODELS`.
    """
    if settings.studio_title_model is None:
        return []
    models = []
    for setting, name in (
        ("STUDIO_TITLE_MODEL", settings.studio_title_model),
        ("STUDIO_TITLE_FALLBACK_MODEL", settings.studio_title_fallback_model),
    ):
        if name is None:
            continue
        resolved = resolved_model_name(name, setting=setting)
        if resolved not in TITLE_MODELS:
            raise SurfaceRefusedError(
                f"{setting} {name!r} writes no session title. Name one of "
                f"{', '.join(sorted(TITLE_MODELS))}."
            )
        models.append(resolved)
    return models


def surface_fingerprint(
    *, instruction: str | None, declarations: str, history: StudioHistory
) -> dict[str, str]:
    """The span attributes naming the model surface one model call was sent:
    the instruction set (`hydrogen`) and tool descriptions (`minimal`), the
    `history` arm of the turn that sent it
    (`harness.turn.conversation.usage.TurnUsage.history`), and the first 12 hex digits of the sha256
    of the system `instruction` (empty when none) and of the `declarations` as JSON."""
    return {
        "studio.surface.prompt_variant": "hydrogen",
        "studio.surface.tool_desc": "minimal",
        "studio.surface.history": history,
        "studio.surface.instruction_hash": _short_sha(instruction or ""),
        "studio.surface.declarations_hash": _short_sha(declarations),
    }


def _short_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


__all__ = [
    "STUDIO_FALLBACK_MODEL",
    "STUDIO_MODEL",
    "TITLE_MODELS",
    "ModelNameRefusedError",
    "SurfaceRefusedError",
    "check_studio_models",
    "gemini_model_name",
    "resolved_fallback_model",
    "resolved_model_name",
    "resolved_title_models",
    "surface_fingerprint",
]

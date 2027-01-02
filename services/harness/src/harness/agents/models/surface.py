"""The model Studio's agents run on, and the surface each model call names.

The instructions, the tool descriptions and the wording of some tool results were written for
`gemini-4-hydrogen` and are evaluated on `STUDIO_MODEL`, so `harness.server.create_app` refuses to
start on a setting that names another model.
"""

from __future__ import annotations

import hashlib
import re

from harness.settings import Settings, StudioHistory

STUDIO_MODEL = "gemini-helium"

STUDIO_FALLBACK_MODEL = "gemini-3.8-flash"

# The models tried for writing titles at thinking level `MINIMAL`, which the title call sends.
# Gemini refuses the level on a model that lacks it.
TITLE_MODELS = frozenset({"gemma-4-31b-it", "gemini-3.5-flash-lite"})

# The names Gemini serves: its models, Gemma 4 and later, the model optimizer, a fine-tuned Vertex
# AI endpoint and a Vertex AI Gemini resource path.
_GEMINI_NAMES = re.compile(
    r"gemini-.*"
    r"|gemma-4.*"
    r"|model-optimizer-.*"
    r"|projects/.+/locations/.+/endpoints/.+"
    r"|projects/.+/locations/.+/publishers/google/models/gemini.+"
)


def gemini_model_name(model_name: str) -> str | None:
    """`model_name` as sent to Gemini when Gemini serves it, else None. A `Gemini:` class prefix, in
    any case, names Gemini whatever follows; any other prefix names another provider's model.
    """
    prefix, colon, named = model_name.partition(":")
    if colon:
        return named if prefix.lower() == "gemini" else None
    return model_name if _GEMINI_NAMES.fullmatch(model_name) else None


class ModelNameRefusedError(RuntimeError):
    """A model setting names no model the Gemini developer API serves."""


class SurfaceRefusedError(RuntimeError):
    """A model setting names a model other than the one Studio is evaluated on."""


def resolved_model_name(name: str, *, setting: str = "MODEL_NAME") -> str:
    """`name` as the Gemini developer API takes it, without a `Gemini:` class prefix or a leading
    `models/`, so all callers call one model under one name. `setting` names the variable in a
    refusal.

    Raises:
        ModelNameRefusedError: `name` names no Gemini model, or is a Vertex AI resource path,
            which the developer API serves no model under.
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
    """The fallback model, or None when the fallback is off."""
    if settings.studio_fallback_model is None:
        return None
    return resolved_model_name(settings.studio_fallback_model, setting="STUDIO_FALLBACK_MODEL")


def check_studio_models(
    *, model_name: str, planner_model_name: str, fallback_model_name: str | None
) -> None:
    """Refuse any model but `STUDIO_MODEL`, and any fallback but `STUDIO_FALLBACK_MODEL`."""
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
    """The models that write a session's title, in the order they are asked."""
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

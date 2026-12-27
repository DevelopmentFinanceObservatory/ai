"""Read the manifest document a legacy mint returned."""

from collections.abc import Mapping
from typing import Any

from data_mcp.get_data.manifest import Manifest


def strip_manifest(payload: Mapping[str, Any]) -> Manifest:
    """Validate a raw mint-route response into a URL-free `Manifest`.

    Args:
        payload: The mint route's parsed JSON body, exactly as apis
            served it.

    Returns:
        The same manifest, minus every artifact's `url`.

    Raises:
        pydantic.ValidationError: `payload` doesn't match the manifest
            shape this service knows how to serve -- for example missing a
            required field such as `definition`.
    """
    return Manifest.model_validate(payload)

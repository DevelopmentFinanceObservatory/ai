"""A pydantic adapter that parses an op-spec from wire JSON."""

from __future__ import annotations

from analysis_mcp.opspec.models import OpSpec
from pydantic import TypeAdapter

OpSpecAdapter: TypeAdapter[OpSpec] = TypeAdapter(OpSpec)

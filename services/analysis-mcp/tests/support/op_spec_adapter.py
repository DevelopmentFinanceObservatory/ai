from __future__ import annotations

from analysis_mcp.opspec.models import OpSpec
from pydantic import TypeAdapter

OpSpecAdapter: TypeAdapter[OpSpec] = TypeAdapter(OpSpec)

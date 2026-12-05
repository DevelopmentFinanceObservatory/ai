"""The materialisation interface shared by data-mcp and analysis-mcp: one
content-addressed store, keyed by the pair every surface in this platform
calls a frame reference."""

from __future__ import annotations

from common.materialisation.content_version import (
    ContentVersionDeriverUnregistered,
    get_content_version_deriver,
    register_content_version_deriver,
)
from common.materialisation.frame_codec import (
    frame_from_verified_parquet_bytes,
    frame_to_parquet_bytes,
)
from common.materialisation.frame_name import (
    KIND_COLUMNS,
    WITHOUT_PARTY_TOTALS,
    frame_ref_for,
    frame_ref_for_options,
    requests_kinds,
)
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.anchor_record import (
    AnchorPopulation,
    AnchorRecord,
    AnchorRecordIntegrityError,
    LeftOutSeries,
    decode_anchor_record,
    encode_anchor_record,
)
from common.materialisation.records.mint_record import (
    MintRecord,
    decode_mint_record,
    encode_mint_record,
    groupby_axes,
    normal_groupby,
    read_mint_record,
)
from common.materialisation.records.record_lookup import (
    FrameGone,
    FrameNotNamed,
    FrameRevoked,
    NamedRecord,
    NameOutsideContract,
    NameUnread,
    aclose_record_lookup,
    install_record_lookup,
    named_record,
    record_lookup_client,
    record_lookup_held,
    reset_record_lookup,
    set_record_lookup,
)
from common.materialisation.records.record_verdict import (
    RecordOutcome,
    RecordVerdict,
    Verdict,
    frame_verdict,
    lookups_for_call,
    verdict_of,
)
from common.materialisation.rendering import (
    DEFAULT_MINT_OPTIONS,
    FrameRendering,
    record_bare_read,
    root_rendering,
    unread_options,
    write_mint_record,
)
from common.materialisation.store import (
    PERMANENT_STORE_ERRORS,
    FrameExpired,
    FrameIntegrityError,
    FrameListing,
    FrameTooLarge,
    HeldFrame,
    MaterialisationStore,
)
from common.materialisation.stores.factory import build_store, install_store_if_unset
from common.materialisation.stores.gcs import GcsMaterialisationStore
from common.materialisation.stores.holder import (
    RecordUndecodable,
    StoreUnread,
    aclose_store,
    frame_mint_record,
    get_store,
    set_store,
    store_is_set,
)
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace, StoredFrameTrace
from common.materialisation.trace_codec import (
    TraceCodecUnknown,
    decode_trace,
    encode_trace,
    register_trace_codec,
)

__all__ = [
    "DEFAULT_MINT_OPTIONS",
    "KIND_COLUMNS",
    "PERMANENT_STORE_ERRORS",
    "WITHOUT_PARTY_TOTALS",
    "AnchorPopulation",
    "AnchorRecord",
    "AnchorRecordIntegrityError",
    "ContentVersionDeriverUnregistered",
    "FrameExpired",
    "FrameGone",
    "FrameIntegrityError",
    "FrameListing",
    "FrameNotNamed",
    "FrameRef",
    "FrameRendering",
    "FrameRevoked",
    "FrameTooLarge",
    "GcsMaterialisationStore",
    "HeldFrame",
    "InMemoryMaterialisationStore",
    "LeftOutSeries",
    "MaterialisationStore",
    "MaterialisationTrace",
    "MintRecord",
    "NameOutsideContract",
    "NameUnread",
    "NamedRecord",
    "RecordOutcome",
    "RecordUndecodable",
    "RecordVerdict",
    "StoreUnread",
    "StoredFrameTrace",
    "TraceCodecUnknown",
    "Verdict",
    "aclose_record_lookup",
    "aclose_store",
    "build_store",
    "decode_anchor_record",
    "decode_mint_record",
    "decode_trace",
    "encode_anchor_record",
    "encode_mint_record",
    "encode_trace",
    "frame_from_verified_parquet_bytes",
    "frame_mint_record",
    "frame_ref_for",
    "frame_ref_for_options",
    "frame_to_parquet_bytes",
    "frame_verdict",
    "get_content_version_deriver",
    "get_store",
    "groupby_axes",
    "install_record_lookup",
    "install_store_if_unset",
    "lookups_for_call",
    "named_record",
    "normal_groupby",
    "read_mint_record",
    "record_bare_read",
    "record_lookup_client",
    "record_lookup_held",
    "register_content_version_deriver",
    "register_trace_codec",
    "requests_kinds",
    "reset_record_lookup",
    "root_rendering",
    "set_record_lookup",
    "set_store",
    "store_is_set",
    "unread_options",
    "verdict_of",
    "write_mint_record",
]

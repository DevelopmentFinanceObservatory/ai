"""The parts of a successful `search` result, and where each one rides. The `_meta`
keys named here are declared in `common.mcp.meta_keys`.

A success result carries three things:

- `content`: the text digest (`data_mcp.search.digest.render_digest`).
- `structuredContent`: the small answer (`data_mcp.search.answer.render_answer`),
  which states what the digest states, as data. A host may hand it to a
  model, so it holds only a status, and per part a label, a status, the
  `spec_id`s a model can pass to `get_data`, and warnings.
- `_meta[SEARCH_ENVELOPE_META_KEY]`: the upstream resolve envelope, after
  its definitions were registered. Code reads it, and a host keeps `_meta`
  out of a model's context.
- `_meta[SEARCH_DOCUMENTS_META_KEY]`, on a catalogue answer whose scope names
  sources: a short summary of each named Dataset or provenance, and each named
  publisher's dataset lines, keyed by ref, each under
  `data_mcp.sources.named.NAMED_SOURCE_CAP` characters
  (`data_mcp.sources.tool.named_source_documents`). The digest in `content`
  carries the same summaries for a client that reads only `content`; a caller
  that renders the envelope again passes this map to `render_digest`.
- `_meta[SEARCH_REFUSED_META_KEY]`, on the same answer when a named source's
  read failed in a way a retry would not change, or the source could never be
  read (`data_mcp.sources.render.NOT_READABLE`): `{ref: code}`, which a caller that
  renders the envelope again passes to `render_digest` as `refused`.

A refusal keeps its own `structuredContent` (`data_mcp.refusals.refusal`) and
carries no envelope.

A call may carry `_meta[SEARCH_CONTEXT_META_KEY]`, the conversation a
search is made in (`data_mcp.search.tool.SearchContext`). The harness sends
it; the tool's input schema leaves it out, so an outside client is never
asked for it.
"""

from __future__ import annotations

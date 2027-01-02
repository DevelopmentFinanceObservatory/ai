"""The parts of a successful `search` result, and where each one rides. The `_meta`
keys named here are declared in `common.mcp.meta_keys`.

A success result carries three things:

- `content`: the text digest (`data_mcp.search.digest_v2.collect_v2`, rendered
  by `data_mcp.search.digest.render`).
- `structuredContent`: the small answer
  (`data_mcp.search.answer_route.structured_answer`), which states what the
  digest states, as data. A host may hand it to a model, so it holds only a
  status, and per part a label, a status, the `spec_id`s a model can pass to
  `get_data`, and warnings.
- `_meta[SEARCH_ANSWER_META_KEY]`: dfo-apis' `/v2` answer, beside the guide
  descriptions (`SEARCH_SKILL_DESCRIPTIONS_META_KEY`) and, per part, whether its
  `time` named a closed range of years (`SEARCH_YEARS_ASKED_META_KEY`). Code
  reads them, and a host keeps `_meta` out of a model's context.

A refusal keeps its own `structuredContent` (`data_mcp.refusals.refusal`) and
carries no answer.

A call may carry `_meta[SEARCH_CONTEXT_META_KEY]`, the conversation a
search is made in (`data_mcp.search.tool.SearchContext`). The harness sends
it; the tool's input schema leaves it out, so an outside client is never
asked for it.
"""

from __future__ import annotations

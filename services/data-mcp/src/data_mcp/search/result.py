"""Where each part of a successful `search` result goes.

- `content` has the text digest.
- `structuredContent` has the small answer. A host may hand it to a model, so it states only what
  the digest states.
- `_meta` has dfo-apis' `/v2` answer, the guide descriptions and the years asked, for code. A host
  keeps `_meta` out of a model's context.

A call may send `_meta[SEARCH_CONTEXT_META_KEY]`, the conversation a search is made in. The tool's
input schema leaves it out, so an outside client is never asked for it.
"""

from __future__ import annotations

# data-mcp

data-mcp is the MCP server for finding and reading DFO data. It searches, reads datasets, explains graph identifiers, lists sources, links downloads and serves the DFO guides. dfo-apis does the work behind each tool.

The tools are registered in `server.py`, and each tool's description, arguments and result are in its module. The harness runs this server in its process. Outside clients reach it through the combined server at `/mcp/` (`harness.public_mcp.combined`), which lists some tools differently and leaves out `resolve_definition` and `read_version_types`.

## Decisions

- **dfo-apis keeps every dataset's definition, and this service keeps none.** A `scope`, a sum or a breakdown in `get_data` makes another dataset there, so the `spec_id` in the answer can differ from the one in the call.
- **Callers take the frame reference from `frame_ref`.** The pair in the manifest names the version in dfo-apis. It can differ, because dfo-apis gives every rendering of a version one `content_version`, and the frame store only inserts. A frame with extra columns, as with `place_types`, is therefore stored under a pair derived from its options (`common.materialisation.frame_name`).
- **The search envelope travels in `_meta`.** The harness reads it there. The combined server drops it and the structured content, so the text has to say everything an outside client needs.
- **An outside `get_data` call ends before the combined server would cancel it.** Its deadline is 42 s against the server's 45 s, so the caller gets a refusal that says what to do. The build continues in dfo-apis, and the same call made again picks it up. `upstream/deadline.py` has both budgets.
- **`download_data` only reads.** It never starts a build, so it refuses a bare `spec_id`, whose newest version can need one. The link opens until the version's `expires_at`, about 30 days after the build, or for as long as DFO keeps the version.
- **Skill listings name only the skills marked for every conversation.** Hosts such as Claude keep the name and description of each listed skill in the model's context. A guide is listed when its front matter has `metadata: {dfo-advertised: "true"}`. Any other guide is read by id, which a `search` result gives.
- **A guide whose front matter FastMCP cannot parse is left out of the listings**, because FastMCP's client refuses the whole list over one bad entry. The log warns once for each guide and reason.
- **The harness registers the skills extension (SEP-2640) on the combined server**, because the extensions of a mounted server do not reach the server that mounts it.
- **A later page of a guide file needs the digest of the first.** The text of a page names the exact next call, so a reader never joins pages of two revisions.

## Skill reads in the log

Each skill read writes one INFO line with `event` `skill.read`, whose fields are under `jsonPayload` in Cloud Logging (`skills/read_log.py`). A file read in pages logs once, for its first page. `skill_id` and `path` are null on most refusals, since a refused id is unconfirmed caller text.

## Update the bundled guides

The image contains the public guides and the FAQ that Studio's `explain_dfo` reads, so a change to a guide reaches users with a release of this repository. They come from [DevelopmentFinanceObservatory/skills](https://github.com/DevelopmentFinanceObservatory/skills) under its CC BY 4.0 licence. Do not edit them here. `skills/guides/UPSTREAM.json` records the revision and the file digests.

Copy a revision from a local checkout whose `origin` is that repository, then check it:

```bash
python3 services/data-mcp/scripts/sync_guides.py /path/to/skills <commit>
python3 services/data-mcp/scripts/sync_guides.py /path/to/skills <commit> --check
```

## Settings

`.env.example` explains the settings a local run needs, such as `DFO_APIS_URL` and the principals. On Cloud Run the service does not start without `DFO_SITE_ORIGIN`, which download links are built on. These are not in `.env.example`:

| Variable                                                                      | Default   | Meaning                                                                                                                                  |
| ----------------------------------------------------------------------------- | --------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `GET_DATA_DEADLINE_S`                                                         | 165       | Time for one `get_data` call from the harness. It has to be over 50 and at most 170, so that it ends before the harness's 180 s timeout. |
| `ARTIFACT_FETCH_BUDGET_S`                                                     | 60        | Time to fetch the files of a version, within that deadline.                                                                              |
| `MAX_FRAME_ROWS`                                                              | 250,000   | The most rows of a frame. It cannot be more than `FRAME_ROWS_IN_FLIGHT_MAX`.                                                             |
| `UPSTREAM_CONNECT_TIMEOUT_S`, `UPSTREAM_READ_TIMEOUT_S`                       | 5, 50     | Timeouts of one request. The read timeout has to be longer than the 45 s a search may take in dfo-apis.                                  |
| `UPSTREAM_RETRY_BUDGET_S`, `UPSTREAM_MAX_ATTEMPTS`, `UPSTREAM_BACKOFF_BASE_S` | 120, 3, 1 | Time for all attempts of one call together, their number, and the first pause.                                                           |
| `SEARCH_SENDS_CONVERSATION_CONTEXT`                                           | `true`    | `false` makes each search read its parts alone, without the scope the conversation has settled.                                          |

Set `FRAME_STORE_BUCKET` on a deployment only once the bucket has its lifecycle rule (infra), since nothing else deletes old frames.

Run the tests with `just test-data-mcp`.

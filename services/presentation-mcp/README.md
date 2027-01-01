# presentation-mcp

presentation-mcp is the MCP server that writes and reads DFO charts, tables and cards. It has three tools, `write_component`, `describe_component` and `describe_frame`, and passes each call to dfo-apis, which validates and stores the components. A client that supports MCP Apps draws the result as a view.

The tool schemas come from the presentation release dfo-apis serves, so `tools/list` is the reference for the shapes a deployment accepts. The harness runs this server in its process and serves it to outside clients through the combined server at `/mcp/`.

## Decisions

- **Startup fails when the release cannot be read or admitted.** A deployment then keeps its old revision, and a server that answers always has its tools. An unreachable dfo-apis is retried until `RELEASE_STARTUP_DEADLINE_S` (90 s), which has to fit inside Cloud Run's 240 s startup probe. A release that answers and is not admitted fails at once.
- **The view travels in `_meta`, and `structuredContent` stays empty on success.** Some clients send `structuredContent` to the model in place of the text. The page's script (`view_hydration.js`) puts the layout and the data back together.
- **The payload names the theme by URL.** Prefab takes styling only from the payload, and inline CSS would cost model context in every view.
- **The stylesheet, renderer and font routes are open without a token**, because the view's iframe cannot send one. The harness mounts these routes alone at `/mcp/presentation`. They serve only the vendored files ([how to replace them](src/presentation_mcp/views/vendor/README.md)).
- **Any renderer URI gets the current page.** A host can keep the URI from the day its user added the app, so old URIs have to work.
- **A result never fails over its rendering.** The component is already stored when the result is built, so a view or image that cannot be made is logged and left out.
- **Only a client that declares capabilities without MCP Apps gets a PNG.** A client whose capabilities the server cannot see may draw the view, and both would cost it tokens. The image is drawn in a separate process, because the rasteriser would stall every server in the harness.
- **A chart with a log axis, or of ranks, draws as a table in the view.** Prefab's charts have neither axis.
- **A create can be retried safely.** Its `Idempotency-Key` comes from its body and the release, so for 24 hours dfo-apis answers a repeat with the component already stored. Studio's key includes the conversation and turn, so the same chart asked for in a later turn is a new component.
- **The visitor credential of the call decides who may revise a component.** Anyone can describe one by its id. A component stored under an older id that is not a `/v2` id also needs its `write_token`.
- **On the public server, a chart whose version has expired is built again**, and the reply names both versions when they differ. A withdrawn version is never built again. The harness gets the refusal.

## When something looks wrong

| What you see                                         | What to do                                                                                                                                         |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| The service does not start                           | Read the error. It names the missing setting, or says that the release was unreachable or not admitted.                                            |
| `/healthz` reports `degraded` and there are no tools | `PRESENTATION_RELEASE_REQUIRED` is `false` and the one release read failed. Start dfo-apis, then restart the server.                               |
| A view has no styling, with no error                 | The browser cannot reach `PRESENTATION_PUBLIC_URL`. Set it to the public `https` URL plus `/mcp/presentation`.                                     |
| A view says it could not read its data               | The host dropped `_meta` or kept an old renderer page. Restart the app. Claude Desktop keeps a page until then.                                    |
| A chart has no image                                 | The log has a warning when the render failed or passed `CHART_RENDER_TIMEOUT_S`. A chart over the size limits in `charts/chart_image.py` has none. |
| `component_stored_unread`                            | The write is stored and could not be read back. Open the component's link and do not write it again.                                               |

A refusal is an MCP error result. With FastMCP's client, pass `raise_on_error=False` to `call_tool` to read the refusal from `structuredContent`.

## Settings

`.env.example` explains the settings a local run needs. A deployment must set `PRESENTATION_PUBLIC_URL`, `DFO_CALLER_PRINCIPAL`, and `LIVE_REFRESH_PRINCIPAL` where the service mints no ID token. Local development sets `PRESENTATION_RELEASE_REQUIRED=false`, as `just dev` does. These are not in `.env.example`:

| Variable                                      | Default | Meaning                                                                                  |
| --------------------------------------------- | ------- | ---------------------------------------------------------------------------------------- |
| `MAX_SCHEMA_VERSION`                          | 1       | The newest release schema the server admits.                                             |
| `RELEASE_RETRY_BASE_S`, `RELEASE_RETRY_MAX_S` | 1, 60   | The first pause between reads of the release at startup, which doubles, and the longest. |
| `RELEASE_STARTUP_DEADLINE_S`                  | 90      | When startup stops trying.                                                               |
| `CHART_RENDER_TIMEOUT_S`                      | 2       | How long a result waits for its image.                                                   |
| `CHART_WORKER_WARM`                           | `true`  | `false` starts the image process at the first image, as the tests do.                    |
| `UPSTREAM_*`                                  |         | As in [data-mcp](../data-mcp/README.md#settings).                                        |

Run the tests with `just test-presentation-mcp`.

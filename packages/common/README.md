# common

What the harness and the MCP services share: the client for the API (`common.apis`), settings and logging (`common.service`), tracing (`common.telemetry`), the frame store (`common.materialisation`), and the texts that more than one service gives a model (`common.reading`, `common.mcp`). It imports no service.

## Decisions

- **The caller travels in a header.** A server builds an MCP connection for each request, so the transport's session id changes on every call and cannot name who is asking.
- **A missing caller stays missing.** No code makes one up, and a repeated header counts as none, so a client's copy cannot outvote the one that a proxy sets.
- **The store keeps the first write.** A second `put` of a reference leaves the frame, its trace and its retention clock as they were.
- **Tracing never stops a service.** A wrong key or an unreachable Langfuse is logged, and startup does not wait for the check. The queued spans are flushed before a response ends, because Cloud Run gives an instance no processor time between requests.
- **Langfuse is pinned to one major version.** Each major release has changed its API, and only a service with keys would show the fault.

## Callers

The website and the harness name who a request is for. These headers are an agreement with `website` and `apis`, so a change here needs one there.

| Header                                 | Value                                                                                                                     |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `x-dfo-caller`                         | `ip:` or `user:` and 32 hex characters, set by the website, or `conversation:` and 32 hex characters, set by the harness  |
| `x-dfo-caller-principal`               | `DFO_CALLER_PRINCIPAL`, the secret that vouches for the caller. The API refuses a wrong one                               |
| `x-dfo-turn`                           | The Studio turn, `tr_` and 16 hex characters, beside a `conversation:` caller only                                        |
| `x-dfo-end-caller`                     | The website's caller that a Studio turn serves, whose allowance `/v2` counts                                              |
| `x-dfo-surface`                        | `mcp` beside a caller from the website. Work that several requests share sends `studio` or `mcp` here and names no caller |
| `x-dfo-user-agent`, `x-dfo-mcp-client` | The outside client's `User-Agent`, and the name in its `clientInfo`                                                       |

Only digests travel, so no address, account or conversation id leaves the process that knows it. `vouched_caller_headers` drops a caller of any other form.

Whoever has the bearer token of `/mcp/` can send any caller. This is accepted, since the token already grants every tool and the server logs the caller of each call.

## Logging

On Cloud Run, or with `LOG_FORMAT=json`, a record is one line of JSON. Pass extra fields as `extra={JSON_FIELDS: {...}}`.

## Tracing

`init_telemetry` picks one backend and logs it once. `/status/telemetry` on the harness reports it.

| Backend    | When                                                                                                |
| ---------- | --------------------------------------------------------------------------------------------------- |
| `langfuse` | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` are all set                    |
| `otel`     | `OTEL_EXPORTER_OTLP_ENDPOINT` is set and Langfuse is not complete                                   |
| `off`      | Neither, or `OTEL_SDK_DISABLED=true`, `LANGFUSE_TRACING_ENABLED=false`, or `LANGFUSE_SAMPLE_RATE=0` |

Spans of model calls and tools have their prompts, responses and content unless `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` says otherwise. `LANGFUSE_TRACING_ENVIRONMENT` separates deployed traces from local ones.

A Studio turn is one trace with the name `turn`. Each part of it that runs is a `turn.segment` span, a wait for the user is a `turn.pause` observation, and its end is one `turn` observation with the question as its input and the answer as its output. Read a turn from that observation in `GET /api/public/v2/observations?traceId=...`. Its level is `ERROR` when it failed, and `WARNING` when it was cancelled or abandoned.

# analysis-mcp

analysis-mcp is the MCP server for calculations over DFO datasets: `aggregate`, `compare`, `growth`, `rank`, `share_of`, `join`, `filter`, `sum_of` and `quotient_of`, and `calculate`, which runs several of them as one. It writes each call as a derived dataset, which dfo-apis computes and stores, and answers with a text digest and a `frame_ref` that the next call can read.

Each tool's description and arguments are in `tools/`, and every refusal code with its retry mode is in `errors/codes.py`. The combined server at `/mcp/` does not list these tools. An outside client runs them as steps of `run_steps` (`harness.public_mcp`).

## Decisions

- **dfo-apis computes, and this service only compiles and words.** A call reads each frame's facts, compiles to the body of `POST /v2/datasets`, and renders the version that comes back. The compiler (`derive/compile.py`) reads nothing itself, so one call always gives one body. [What it is given](src/analysis_mcp/derive/README.md) has its own page.
- **Inputs are bare dataset ids.** A chart of the result then follows the latest data. The build can read a newer version than the call named, and the digest says so when it did.
- **A frame nested too deep is written out.** dfo-apis nests derived datasets three deep. A frame at that depth is replaced by the steps that made it, and any other frame stays an input so that its build is used again. A chain can continue until it passes 20 steps, 8 inputs or 64 nodes, and then refuses `calculation_too_long`.
- **`calculate` gives both sides one latest year.** In separate calls, each side of a share, a comparison or a join counts its relative years from that side's latest year.
- **A share is in per cent with the unit `Percent`.** That is how published shares such as "% of GDP" are stored, so a computed share compares and plots with them.
- **A verb cannot change a unit.** The unit belongs to the input dataset, so a caller sets it in `get_data` and passes the new frame.
- **A provider or recipient that the dataset leaves unstated is opened for the call.** The call then reads an edited copy of the dataset, and refuses where dfo-apis refuses the edit.
- **One measure from two sources or methods does not combine.** `compare` and `share_of` refuse it when both sides have the same `StatVar`. Where one series is published under two `StatVar` nodes, the call runs with a warning, since only the `StatVar` shows that they are the same.
- **A frame argument needs its `content_version`, except a dataset id.** A bare dataset id reads the newest version, and the digest names it. A frame saved before version 2 is read as the version its saved reference certifies, and refuses `frame_not_held` without one.

## Settings

`.env.example` explains the settings a local run needs. Two are not in it:

- `SEED_FIXTURE_FRAMES=true` loads fixture frames at startup, for local development and evals only. `just studio-live` sets it.
- `ANALYSIS_RUNNER_TIMEOUT_S` (130) bounds one calculation, its wait included. The harness's timeout for these tools is set above it.

Run the tests with `just test-analysis-mcp`.

# DFO AI services

The AI layer of the [Development Finance Observatory](https://github.com/DevelopmentFinanceObservatory) (DFO). It holds an agent harness that answers questions about development finance, and the MCP servers the harness calls to find data, run analysis, and draw charts and tables. The DFO is an initiative of [ONE Data](https://data.one.org), built on [Google Data Commons](https://datacommons.org). The organisation profile has the full map of repositories.

This repository is under active development. Interfaces, schemas, and data may change without notice.

## What's inside

A [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) monorepo. Each member has its own dependencies and tests, and all of them deploy together as one Cloud Run service.

```text
packages/common/            API client, settings, logging, tracing, and frame store shared by the services
packages/testkit/           Test support shared by the suites
services/harness/           Agent loop on Pydantic AI and FastAPI, streamed over SSE
services/data-mcp/          Data discovery, minting, materialisation, and graph entity description
services/analysis-mcp/      Calculations over retrieved data
services/presentation-mcp/  Canvas component authoring and frame view tools
evals/                      Planner and Studio evals
docs/                       Architecture, the Studio interface, and the MCP user guide
deploy/                     Dockerfile and the deploy runbook
```

The servers query the knowledge graph through the Datasets and Search APIs in [`apis`](https://github.com/DevelopmentFinanceObservatory/apis), and the public site in [`website`](https://github.com/DevelopmentFinanceObservatory/website) talks to the harness.

## Getting started

The checks and tests run without cloud access. You need [`just`](https://github.com/casey/just), [`uv`](https://docs.astral.sh/uv/) and Docker:

```bash
uv sync --all-packages
uv run playwright install --only-shell chromium   # headless Chromium for the browser tests
just check        # lint, type check, workflow lint, and the full test suite
```

Running the whole stack needs access to ONE's Google Cloud project (`dev-fin-observatory`). This starts the harness on `localhost:8080`, with the three MCP servers in its process:

```bash
gcloud auth login
gcloud auth application-default login
just setup        # generates .env, syncs dependencies, installs headless Chromium and pre-commit hooks
just apis-proxy   # in a second terminal: dev's API on localhost:8083
just dev
```

`just` lists every recipe, and `just doctor` checks the local environment.

## Documentation

- [Architecture](docs/architecture.md) explains how the services fit together.
- [The Studio wire contract](docs/studio-contract-v1.md) has the rules the website follows when it talks to the harness.
- [MCP user guide](docs/guide/connect.md) shows how to connect an AI assistant to the DFO server.
- [Maintainer notes](docs/development.md) cover configuration, secrets, and moving the API pin, and [deploy/README.md](deploy/README.md) covers deploys.
- Each component has its own README: [common](packages/common/README.md), [testkit](packages/testkit/README.md), [evals](evals/README.md), [harness](services/harness/README.md), [data-mcp](services/data-mcp/README.md), [analysis-mcp](services/analysis-mcp/README.md), and [presentation-mcp](services/presentation-mcp/README.md).

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

MIT. See [LICENSE](LICENSE).

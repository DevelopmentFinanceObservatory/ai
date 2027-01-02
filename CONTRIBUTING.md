# Contributing

Issues and pull requests are welcome. The ONE Data team maintains this repository. For a large change, open an issue first so we can agree on the approach before you write it.

Please follow the [Code of Conduct](https://github.com/DevelopmentFinanceObservatory/.github/blob/main/CODE_OF_CONDUCT.md). Report security problems through the repository's private vulnerability reporting (Security tab, "Report a vulnerability"), and see the [security policy](https://github.com/DevelopmentFinanceObservatory/.github/blob/main/SECURITY.md). For questions, see [SUPPORT.md](https://github.com/DevelopmentFinanceObservatory/.github/blob/main/SUPPORT.md).

## Setup

You need [`just`](https://github.com/casey/just), [`uv`](https://docs.astral.sh/uv/) and Docker. The checks below run without ONE's cloud access.

```bash
uv sync --all-packages        # or: just sync
uv run playwright install --only-shell chromium   # for the browser tests
uv run pre-commit install
```

Plain `uv sync` installs only the workspace root. Starting the harness locally with `just dev` needs API keys and a running `apis` service. The [README](README.md#getting-started) and [maintainer notes](docs/development.md) cover both.

## Before you open a pull request

```bash
just check          # lint, type check, workflow lint, test: all of CI but the image build
just fix            # apply ruff fixes and formatting
just test           # the whole suite from the workspace root
just docker-build   # the Cloud Run image, as CI's docker job builds it
```

CI skips draft pull requests. `just check` covers every CI job but the image build, so run `just docker-build` when you change `deploy/Dockerfile.ai` or a dependency that the image has. Each workspace member has a shortcut, such as `just test-harness`.

`uv` holds back releases less than 3 days old. For a fresh security fix, follow the comment above `exclude-newer` in `pyproject.toml`.

## Branches and commits

`dev` is the trunk. Branch from it and open pull requests against it. Commit subjects follow Conventional Commits (`feat:`, `fix:`, `docs:`, `ci:`, `build:`).

## What a pull request needs

- `just check` passes, and CI is green.
- New behaviour has tests, and a bug fix has a test that fails without it.
- A new setting is in `.env.example`, and a README that the change makes wrong is corrected ([Comments and documentation](#comments-and-documentation)).
- Settings are `pydantic-settings` classes that subclass `common.service.settings.BaseServiceSettings`. Read configuration through them, not `os.getenv`, except for variables a third-party library reads itself, such as `GOOGLE_API_KEY` for google-genai.
- A change to the digest or planner-context text can move a committed baseline. [docs/development.md](docs/development.md) says which command regenerates it.

Tests run from an empty working directory, so the suite reads no local `.env`. `test_scripts/` is ignored by git; use it for one-off local probes. `just check` and CI run the directories that `testpaths` in the root `pyproject.toml` lists.

## Comments and documentation

The default is to write none. Names, types and tests say what the code does, and prose that repeats them goes out of date.

**Write** what a reader cannot get from the code: why it is done this way when another way looks better, an invariant a change could break, a limit and its reason, a trap in an upstream service, or what a caller must handle.

**Leave out** the steps the code takes, who calls it, how another module works, measurements, build ids, dates and history. A figure stays only when it is the reason for a limit.

- A docstring is one line where possible and ten at most. A function whose name and signature are clear has none.
- A decision is written once: beside the code when it concerns one module, and under "Decisions" in the package's README when it concerns more. Give the reason in a sentence or two, and do not repeat it elsewhere.
- A new document needs a reader and a moment they would open it: a package README, a guide for users, or a runbook for an operation that will happen again. Delete the runbook of a one-off operation once it has run everywhere.

**Some text is behaviour, so change it as you would code**: prompts and the instructions of agents, tool descriptions, the docstrings of functions served as tools, `Field` descriptions, the docstrings of pydantic models and enums that reach a schema, and the module docstrings a script prints as its help. A model reads the first five, so a change to them can need an eval. Never edit a migration that has been applied, a comment included, since startup compares its checksum.

## Maintainer notes

[docs/development.md](docs/development.md) covers secrets, adding a setting, baselines and the API pin, and [deploy/README.md](deploy/README.md) covers deployment.

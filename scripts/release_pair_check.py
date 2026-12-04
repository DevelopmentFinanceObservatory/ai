"""Run the ai commit prod serves against dev apis, and fail if any analysis call breaks.

    uv run --package harness python scripts/release_pair_check.py [--ai-ref SHA]

Run it before merging an apis release to main, once dev apis serves the release
commit. Dev apis then serves the tree prod apis is about to get, and prod ai
must keep reading it during the window between the apis and ai releases.

The check:

1. Resolves the ai commit: `--ai-ref`, or the commit in the image tag of
   dfo-prod-ai's service template (read with `gcloud run services describe`).
2. Makes a detached worktree of that commit beside the other ai worktrees and
   runs `uv sync --frozen --all-packages` in it.
3. Runs a control first: the same flow against the deployed dev ai service.
4. Starts `gcloud run services proxy dfo-dev-apis` and the worktree's harness on
   free ports, the harness on a fresh database in the local Postgres
   (`just pg-up`), so an old commit's tables never meet a newer schema. It
   prints the commit dev apis reports in its health check's `build` field.
5. Through the harness's public `/mcp`, runs search, get_data, and every
   analysis verb the surface offers, each on the fetched frame: as tools on the
   16-tool surface, one `run_steps` call per op on the 7-tool one. join, chart,
   export_data and every tool that writes are never called.

Exit 0 when every call returns a value, and 1 when the pairing breaks: a call
answers isError, or a verb's digest states no figure. Exit 2 when the check
cannot judge: the control fails, the proxy or the harness does not come up, or
the proxy stops answering mid-run. A harness that exits at startup prints its
log tail; read it, since an old ai refusing a newer apis release document also
lands there. The servers and the database are stopped and dropped on every
exit. Each run's MCP transcripts and server logs go to a fresh temporary
directory, printed at the start.

The environment comes from the main checkout's `.env` (`--env-file`): the
harness gets its `GOOGLE_API_KEY` and the other keys there, and the control
sends its `MCP_API_TOKEN` to the dev ai service.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx2
from dotenv import dotenv_values
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from mcp.types import Implementation

PROD_PROJECT = "prod-fin-observatory"
PROD_REGION = "europe-west1"
PROD_AI_SERVICE = "dfo-prod-ai"
DEV_PROJECT = "dev-fin-observatory"
DEV_REGION = "northamerica-northeast1"
DEV_AI_SERVICE = "dfo-dev-ai"
DEV_APIS_SERVICE = "dfo-dev-apis"

PG_CONTAINER = "dfo-ai-pg"
PG_HOST_PORT = 55432
PG_URL = "postgresql+asyncpg://postgres:postgres@127.0.0.1:{port}/{database}"

CLIENT_NAME = "dfo-release-pair-check"
# A GET every harness makes at startup; a 200 through the proxy proves its IAM.
APIS_PROBE_PATH = "/api/presentation/release"
APIS_HEALTH_PATH = "/api/search/healthz"
PROXY_READY_S = 60.0
HARNESS_READY_S = 240.0
CALL_TIMEOUT_S = 180.0
LOG_TAIL_LINES = 40
DETAIL_CHARS = {True: 100, False: 260}

EXIT_OK, EXIT_PAIR_BROKEN, EXIT_ENVIRONMENT = 0, 1, 2

# The fixed question. Three donors over four years give every verb a frame with
# more than one series and more than one period.
SEARCH_PART = {
    "variable": "gross ODA disbursements",
    "entities": [
        {"text": "France", "role": "from"},
        {"text": "Germany", "role": "from"},
        {"text": "Japan", "role": "from"},
    ],
    "time": "2019 to 2022",
}
VERBS = ("growth", "aggregate", "rank", "share_of", "compare", "filter")
# Tools this check may call. Every other tool, chart and export_data among them,
# can write and is refused.
READ_ONLY_TOOLS = frozenset({"search", "get_data", "run_steps", *VERBS})


class SetupError(Exception):
    """The check could not set up what it needs; exit 2."""


def _say(message: str) -> None:
    print(message, flush=True)


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    """Runs a command to completion; a non-zero exit is an environment fault."""
    done = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip()[-2000:]
        raise SetupError(f"`{' '.join(cmd[:4])} ...` exited {done.returncode}:\n{tail}")
    return done.stdout.strip()


# The ai commit and its worktree --------------------------------------------------


def _main_checkout() -> Path:
    common = _run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"])
    return Path(common).parent


def prod_ai_commit() -> str:
    """The commit in the image tag of dfo-prod-ai's service template."""
    image = _run(
        [
            "gcloud",
            "run",
            "services",
            "describe",
            PROD_AI_SERVICE,
            f"--project={PROD_PROJECT}",
            f"--region={PROD_REGION}",
            "--format=value(spec.template.spec.containers[0].image)",
        ]
    )
    tag = image.rsplit(":", 1)[-1] if "@" not in image else ""
    if not re.fullmatch(r"[0-9a-f]{40}", tag):
        raise SetupError(
            f"{PROD_AI_SERVICE}'s image {image!r} carries no commit tag; pass --ai-ref"
        )
    return tag


def resolve_commit(ref: str) -> str:
    """The full sha of `ref`, fetching origin once if the commit is not local."""
    probe = ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"]
    found = subprocess.run(probe, capture_output=True, text=True, check=False)
    if found.returncode != 0:
        _run(["git", "fetch", "--quiet", "origin"])
        found = subprocess.run(probe, capture_output=True, text=True, check=False)
    if found.returncode != 0:
        raise SetupError(f"no commit {ref!r} here or on origin")
    return found.stdout.strip()


def ensure_worktree(sha: str, root: Path) -> Path:
    """A detached worktree of `sha` under `root`, synced; reused when present."""
    path = root / f"pair-{sha[:9]}"
    if path.exists():
        head = _run(["git", "-C", str(path), "rev-parse", "HEAD"])
        if head != sha:
            raise SetupError(f"{path} holds {head[:9]}, not {sha[:9]}; remove it")
        _say(f"reusing worktree {path}")
    else:
        _run(["git", "worktree", "add", "--detach", str(path), sha])
        _say(f"made worktree {path}")
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    _say("uv sync --frozen --all-packages ...")
    _run(["uv", "sync", "--frozen", "--all-packages", "--quiet"], cwd=path, env=env)
    return path


# Processes ------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@dataclass
class Server:
    """A process this check started, in its own session so it can be stopped whole."""

    name: str
    process: subprocess.Popen[bytes]
    log: Path

    def tail(self, lines: int = LOG_TAIL_LINES) -> str:
        text = self.log.read_text(errors="replace") if self.log.exists() else ""
        return "\n".join(text.splitlines()[-lines:])

    def _group_alive(self) -> bool:
        self.process.poll()  # reap the leader, so only live members keep the group
        try:
            os.killpg(self.process.pid, 0)
        except ProcessLookupError:
            return False
        return True

    def stop(self) -> None:
        """Stops every process in the server's group, the leader's children too.

        The leader leads its own session and group (start_new_session), so the
        group holds only what this check started: gcloud and its cloud-run-proxy
        child, or uv and its harness child, which can outlive uv.
        """
        for sig, grace_s in ((signal.SIGTERM, 15.0), (signal.SIGKILL, 5.0)):
            if not self._group_alive():
                break
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, sig)
            deadline = time.monotonic() + grace_s
            while self._group_alive() and time.monotonic() < deadline:
                time.sleep(0.2)
        _say(f"stopped {self.name} (process group {self.process.pid})")


def start_server(
    name: str,
    cmd: list[str],
    *,
    stack: contextlib.ExitStack,
    log: Path,
    cwd: Path | None = None,
    env: dict[str, str],
) -> Server:
    """Starts `cmd` in its own session; `stack` stops it on exit."""
    with log.open("wb") as out:
        process = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    server = Server(name, process, log)
    stack.callback(server.stop)
    _say(f"started {name} (pid {process.pid}), log {log}")
    return server


def apis_build(apis_url: str) -> str:
    """The commit apis reports in its search health check's `build` field."""
    try:
        body = httpx2.get(f"{apis_url}{APIS_HEALTH_PATH}", timeout=10.0).json()
    except (httpx2.HTTPError, ValueError) as exc:
        return f"unknown ({type(exc).__name__})"
    return str(body.get("build") or "unknown (no build field)")


def _answers(url: str) -> bool:
    try:
        return httpx2.get(url, timeout=10.0).status_code == 200
    except httpx2.HTTPError:
        return False


def wait_ready(server: Server, url: str, *, timeout_s: float, ready: set[int]) -> None:
    """Polls `url` until it answers a status in `ready`; raises with the log tail."""
    deadline = time.monotonic() + timeout_s
    last = "no answer"
    while time.monotonic() < deadline:
        if server.process.poll() is not None:
            raise SetupError(
                f"{server.name} exited {server.process.returncode} before it was ready; "
                f"log tail:\n{server.tail()}"
            )
        try:
            status = httpx2.get(url, timeout=5.0).status_code
        except httpx2.HTTPError as exc:
            last = type(exc).__name__
        else:
            if status in ready:
                return
            last = f"HTTP {status}"
        time.sleep(1.0)
    raise SetupError(
        f"{server.name} not ready at {url} after {timeout_s:.0f} s ({last}); "
        f"log tail:\n{server.tail()}"
    )


def start_apis_proxy(stack: contextlib.ExitStack, log_dir: Path) -> tuple[Server, str]:
    port = free_port()
    gcloud = shutil.which("gcloud")
    if gcloud is None:
        raise SetupError("gcloud is not on PATH")
    server = start_server(
        "dev apis proxy",
        [
            gcloud,
            "run",
            "services",
            "proxy",
            DEV_APIS_SERVICE,
            f"--project={DEV_PROJECT}",
            f"--region={DEV_REGION}",
            f"--port={port}",
        ],
        stack=stack,
        log=log_dir / "apis-proxy.log",
        env=dict(os.environ),
    )
    url = f"http://127.0.0.1:{port}"
    wait_ready(server, f"{url}{APIS_PROBE_PATH}", timeout_s=PROXY_READY_S, ready={200})
    return server, url


@contextlib.contextmanager
def scratch_database(name: str) -> Iterator[str]:
    """A fresh database in the local Postgres container, dropped on exit."""
    psql = ["docker", "exec", PG_CONTAINER, "psql", "-U", "postgres", "-v", "ON_ERROR_STOP=1"]
    try:
        _run([*psql, "-c", f'CREATE DATABASE "{name}"'])
    except SetupError as exc:
        raise SetupError(f"cannot create database {name} (run `just pg-up`): {exc}") from exc
    _say(f"created database {name}")
    try:
        yield PG_URL.format(port=PG_HOST_PORT, database=name)
    finally:
        try:
            _run([*psql, "-c", f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'])
            _say(f"dropped database {name}")
        except SetupError as exc:
            _say(f"could not drop database {name}: {exc}")


def start_harness(
    worktree: Path,
    *,
    stack: contextlib.ExitStack,
    env_file: Path,
    apis_url: str,
    database_url: str,
    token: str,
    log_dir: Path,
) -> tuple[Server, str]:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    # `uv run --env-file` keeps a variable the environment already sets, so these
    # win over the .env's values.
    env |= {
        "PORT": str(port),
        "DFO_APIS_URL": apis_url,
        "SEARCH_API_URL": apis_url,
        "DATABASE_URL": database_url,
        "PRESENTATION_PUBLIC_URL": f"{base}/mcp/presentation",
        "MCP_API_TOKEN": token,
        # The local run sends nothing to Langfuse.
        "LANGFUSE_PUBLIC_KEY": "",
        "LANGFUSE_SECRET_KEY": "",
    }
    # The harness refuses to start on a model it has no surface for, and the
    # .env names today's models. Public /mcp calls no model, so the commit's own
    # .env.example defaults serve.
    example = dotenv_values(worktree / ".env.example")
    env |= {k: v for k, v in example.items() if k.endswith("MODEL_NAME") and v}
    server = start_server(
        "harness",
        ["uv", "run", "--frozen", "--env-file", str(env_file), "harness-server"],
        cwd=worktree,
        stack=stack,
        log=log_dir / "harness.log",
        env=env,
    )
    wait_ready(server, f"{base}/healthz", timeout_s=HARNESS_READY_S, ready={200})
    return server, base


# The flow -------------------------------------------------------------------------

FRANCE, GERMANY = "country/FRA", "country/DEU"
WINDOW = {"window_start": "2019", "window_end": "2022"}
# Arguments for each verb over the fixed frame, valid on both surfaces. A verb
# the surface offers that this table lacks is reported, so a new verb cannot
# pass unchecked.
VERB_ARGS: dict[str, dict[str, Any]] = {
    "growth": {**WINDOW, "entity_by": ["origin"]},
    "aggregate": {"aggregation": "sum", "group_by": ["time_period"]},
    "rank": {"rank_by": ["origin"], "aggregation": "sum", **WINDOW},
    "share_of": {"numerator_entity": {"origin": FRANCE}},
    "compare": {"left_entity": {"origin": FRANCE}, "right_entity": {"origin": GERMANY}},
    "filter": {
        "predicates": [{"kind": "ordered_threshold", "column": "value", "op": "gt", "value": 0}]
    },
    "top_n": {"by": "origin", "n": 2},
    "share_of_total": {"part": {"origin": FRANCE}, "over": "origin"},
    "change_over": {**WINDOW, "by": "origin"},
    "total_by": {},
}
# Ops a run_steps plan may hold that are no analysis verb over one frame.
NOT_VERBS = frozenset({"chart", "join"})


@dataclass
class Outcome:
    call: str
    ok: bool
    via: str = ""
    detail: str = ""
    elapsed_ms: int = 0


@dataclass
class FlowResult:
    label: str
    url: str
    tools: list[str] = field(default_factory=list)
    outcomes: list[Outcome] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.outcomes) and all(o.ok for o in self.outcomes)


def _text(result: Any) -> str:
    return "\n".join(getattr(block, "text", "") for block in result.content)


def _head(text: str, *, ok: bool = False) -> str:
    flat = " ".join(text.split())
    return flat[: DETAIL_CHARS[ok]]


# A digest's result line: indented, with a number straight after a colon, such as
# "  time_period=2019 [2019, 3 rows]: 60367070000" or
# "  financingProvider=France (country/FRA): +39.5% (...)".
_FIGURE_LINE = re.compile(r"^\s+\S.*?:\s*[-+]?\d[\d,]*(\.\d+)?\b")


def _figure_lines(text: str) -> list[str]:
    """The lines of a verb's digest that state a result figure."""
    return [line.strip() for line in text.splitlines() if _FIGURE_LINE.match(line)]


class Flow:
    """One MCP session over a harness's public /mcp, calling only read-only tools."""

    def __init__(self, client: Client) -> None:
        self.client = client
        self.transcript: list[dict[str, Any]] = []

    async def call(self, tool: str, args: dict[str, Any]) -> Any:
        if tool not in READ_ONLY_TOOLS:
            raise SystemExit(f"refusing MCP tool {tool!r}: not on the read-only list")
        steps = args.get("steps", []) if tool == "run_steps" else []
        if any(step.get("op") in NOT_VERBS for step in steps):
            raise SystemExit("refusing a run_steps plan with a chart or join step")
        result = await asyncio.wait_for(
            self.client.call_tool(tool, args, raise_on_error=False), CALL_TIMEOUT_S
        )
        self.transcript.append(
            {
                "tool": tool,
                "args": args,
                "is_error": result.is_error,
                "text": _text(result),
                "structured_content": result.structured_content,
            }
        )
        return result


def _run_steps_ops(tool: Any) -> list[str]:
    items = tool.input_schema.get("properties", {}).get("steps", {}).get("items", {})
    return list(items.get("properties", {}).get("op", {}).get("enum", []))


def _verb_outcome(verb: str, via: str, result: Any, start: float) -> Outcome:
    elapsed = int((time.monotonic() - start) * 1000)
    text = _text(result)
    if result.is_error:
        return Outcome(verb, False, via, _head(text), elapsed)
    figures = _figure_lines(text)
    if not figures:
        return Outcome(verb, False, via, f"no figure in the result: {_head(text)}", elapsed)
    return Outcome(verb, True, via, _head(figures[0], ok=True), elapsed)


async def run_flow(label: str, url: str, token: str, *, transcript: Path) -> FlowResult:
    """Runs the flow over `url` and writes every call and its result to `transcript`."""
    flow_result = FlowResult(label, url)
    transport = StreamableHttpTransport(url, auth=token)
    client = Client(transport, client_info=Implementation(name=CLIENT_NAME, version="1"))
    flow = Flow(client)
    try:
        async with client:
            await _flow_calls(flow, flow_result)
    finally:
        transcript.write_text(json.dumps(flow.transcript, indent=1, default=str))
    return flow_result


async def _flow_calls(flow: Flow, flow_result: FlowResult) -> None:
    """search -> get_data -> every analysis verb, recording an Outcome per call."""
    outcomes = flow_result.outcomes
    client = flow.client
    tools = {tool.name: tool for tool in await client.list_tools()}
    flow_result.tools = sorted(tools)

    start = time.monotonic()
    search = await flow.call("search", {"parts": [SEARCH_PART]})
    text = _text(search)
    spec_ids = re.findall(r"spec_[0-9a-f]{32}", text)
    ok = not search.is_error and bool(spec_ids)
    outcomes.append(
        Outcome("search", ok, "tool", _head(text, ok=ok), int((time.monotonic() - start) * 1000))
    )
    if not ok:
        return

    start = time.monotonic()
    data = await flow.call("get_data", {"spec_id": spec_ids[0]})
    text = _text(data)
    ref = re.search(r"spec_id=(spec_[0-9a-f]{32}), content_version=(cv_[0-9a-f]+)", text)
    ok = not data.is_error and ref is not None
    coverage = next((line for line in text.splitlines() if line.startswith("Coverage:")), "")
    outcomes.append(
        Outcome(
            "get_data",
            ok,
            "tool",
            coverage if ok else _head(text),
            int((time.monotonic() - start) * 1000),
        )
    )
    if ref is None or not ok:
        return
    frame_ref = {"spec_id": ref.group(1), "content_version": ref.group(2)}

    if "run_steps" in tools:
        verbs = [op for op in _run_steps_ops(tools["run_steps"]) if op not in NOT_VERBS]
        via = "run_steps"
    else:
        verbs = [name for name in VERB_ARGS if name in tools]
        via = "tool"
    if not verbs:
        outcomes.append(Outcome("verbs", False, via, "the surface offers no analysis verb"))
    for verb in verbs:
        if verb not in VERB_ARGS:
            outcomes.append(Outcome(verb, False, via, "this check holds no arguments for the verb"))
            continue
        args = {"frame_ref": frame_ref, **VERB_ARGS[verb]}
        start = time.monotonic()
        if via == "run_steps":
            plan = {"steps": [{"id": "s1", "op": verb, "args": args}]}
            result = await flow.call("run_steps", plan)
        else:
            result = await flow.call(verb, args)
        outcomes.append(_verb_outcome(verb, via, result, start))


def print_table(result: FlowResult) -> None:
    _say(f"\n{result.label}: {result.url}")
    _say(f"  tools: {', '.join(result.tools)}")
    width = max(len(o.call) for o in result.outcomes) if result.outcomes else 8
    for outcome in result.outcomes:
        mark = "ok  " if outcome.ok else "FAIL"
        _say(
            f"  {outcome.call:<{width}}  {mark}  {outcome.via:<9} {outcome.elapsed_ms:>6} ms  "
            f"{outcome.detail}"
        )


# Main -----------------------------------------------------------------------------


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--ai-ref", help="the ai commit to test (default: the commit dfo-prod-ai serves)"
    )
    parser.add_argument(
        "--env-file", type=Path, help="the .env to read (default: the main checkout's .env)"
    )
    parser.add_argument(
        "--worktrees",
        type=Path,
        help="where to make the commit's worktree (default: dfo-ai-worktrees beside the "
        "main checkout)",
    )
    return parser.parse_args()


def _control_url() -> str:
    url = _run(
        [
            "gcloud",
            "run",
            "services",
            "describe",
            DEV_AI_SERVICE,
            f"--project={DEV_PROJECT}",
            f"--region={DEV_REGION}",
            "--format=value(status.url)",
        ]
    )
    return f"{url}/mcp/"


def check(arguments: argparse.Namespace) -> int:
    main_checkout = _main_checkout()
    env_file = arguments.env_file or main_checkout / ".env"
    if not env_file.is_file():
        raise SetupError(f"no env file at {env_file}")
    dev_token = dotenv_values(env_file).get("MCP_API_TOKEN")
    if not dev_token:
        raise SetupError(f"{env_file} sets no MCP_API_TOKEN for the dev ai control")

    ref = arguments.ai_ref or prod_ai_commit()
    sha = resolve_commit(ref)
    _say(f"ai under test: {sha} ({'--ai-ref' if arguments.ai_ref else PROD_AI_SERVICE})")

    run_dir = Path(tempfile.mkdtemp(prefix="release-pair-check-"))
    _say(f"transcripts and logs: {run_dir}")
    try:
        control = asyncio.run(
            run_flow(
                "control (deployed dev ai)",
                _control_url(),
                dev_token,
                transcript=run_dir / "control.json",
            )
        )
    except (Exception, ExceptionGroup) as exc:
        raise SetupError(f"the control against dev ai raised {type(exc).__name__}: {exc}") from exc
    print_table(control)
    if not control.ok:
        raise SetupError("the control failed against dev ai, so a pair result means nothing")

    root = arguments.worktrees or main_checkout.parent / "dfo-ai-worktrees"
    worktree = ensure_worktree(sha, root)
    token = secrets.token_urlsafe(24)
    with contextlib.ExitStack() as stack:
        proxy, apis_url = start_apis_proxy(stack, run_dir)
        _say(f"dev apis build reached: {apis_build(apis_url)}")
        database = stack.enter_context(scratch_database(f"pair_{sha[:9]}_{int(time.time())}"))
        harness, base = start_harness(
            worktree,
            stack=stack,
            env_file=env_file,
            apis_url=apis_url,
            database_url=database,
            token=token,
            log_dir=run_dir,
        )
        try:
            pair = asyncio.run(
                run_flow(
                    f"pair (ai {sha[:9]} on dev apis)",
                    f"{base}/mcp/",
                    token,
                    transcript=run_dir / "pair.json",
                )
            )
        except (Exception, ExceptionGroup) as exc:
            raise SetupError(
                f"the pair flow raised {type(exc).__name__}: {exc}; harness log tail:\n"
                f"{harness.tail()}"
            ) from exc
        # A proxy that stopped forwarding mid-run fails every call the same way a
        # broken pairing does, so a red pair counts only while the proxy answers.
        if not pair.ok and not _answers(f"{apis_url}{APIS_PROBE_PATH}"):
            print_table(pair)
            raise SetupError(f"the dev apis proxy stopped answering; log tail:\n{proxy.tail()}")
    print_table(pair)
    _say(f"\ntranscripts and logs: {run_dir}")
    if not pair.ok:
        _say(f"\nFAIL: ai {sha[:9]} cannot serve every call against dev apis.")
        return EXIT_PAIR_BROKEN
    _say("\nPASS: every call returned a value.")
    return EXIT_OK


def main() -> int:
    arguments = _arguments()
    # SIGTERM unwinds like Ctrl-C, so the ExitStack stops the servers.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        return check(arguments)
    except SetupError as exc:
        _say(f"\nENVIRONMENT: {exc}")
        return EXIT_ENVIRONMENT
    except KeyboardInterrupt:
        _say("\ninterrupted; stopped what the check started")
        return EXIT_ENVIRONMENT


if __name__ == "__main__":
    sys.exit(main())

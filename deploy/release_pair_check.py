"""Run the ai commit prod serves against dev apis, and fail if any analysis call breaks.

    uv run --package harness python deploy/release_pair_check.py \
        --expect-apis <apis release sha> [--ai-ref SHA] [--v2-presentation]

Run it before merging an apis release to main, once dev apis serves the release
commit. Dev apis then serves the tree prod apis is about to get, and prod ai
must keep reading it during the window between the apis and ai releases.

The check:

1. Resolves the ai commit: `--ai-ref`, or the commit of every revision
   dfo-prod-ai's traffic split gives more than 0 percent (a `latestRevision`
   entry names the latest ready revision). A revision records its image by
   digest only, so a commit is readable for the revision the service template
   made, whose image tag names it; any other serving revision stops the run.
   With `--ai-ref` the serving commits are printed beside it.
2. Starts `gcloud run services proxy dfo-dev-apis` on a free port and prints
   the commit dev apis reports in the probe's `x-dfo-commit` header. The
   probe uses `/api/presentation/release` by default and `/v2` with
   `--v2-presentation`. It must return HTTP 200 with a full commit SHA. With
   `--expect-apis`, the commit must start with that sha.
3. Runs a control: the same flow against the deployed dev ai service.
4. Makes a detached worktree of the ai commit beside the other ai worktrees (a
   reused one must hold no change or untracked file outside .gitignore), runs
   `uv sync --frozen --all-packages` in it, and starts its harness on a free
   port, on a fresh database in the local Postgres (`just pg-up`), so an old
   commit's tables never meet a newer schema. The harness reaches apis through
   a local forwarder that checks the `x-dfo-commit` header apis stamps on every
   response against the expected build (`--expect-apis`, or the build step 2
   read), so a dev deploy that moves traffic mid-run cannot pass.
5. Through the harness's public `/mcp`, runs search, get_data, and each verb
   the surface offers, on the fetched frame: as tools on the 16-tool surface,
   one `run_steps` call per op on the 7-tool one. Each of growth, aggregate,
   rank, share_of, compare and filter must be offered, and a listed tool or op
   the check does not know fails the run. join, chart, export_data (download_data
   on the 7-tool surface) and every tool that writes are never called.

The run writes to dev apis through the calls the harness makes, as Studio and
public /mcp clients do: get_data's `POST /api/datasets` mints a dataset version
(a spec whose version is already stored reuses it), and each verb's
`POST /api/datasets/analysis` stores its derived frame and recipe, which
`GET /api/datasets/derived/{ops}/{ocv}` then reads. `POST /api/search/resolve`
and `POST /api/graph/nodes` only read. The control makes the same writes through
deployed dev ai. The scratch database isolates only the harness's own tables.
The forwarder prints every route the harness called.

Exit 0 when every call returns a value. Exit 1 when the pairing breaks: a call
answers isError or raises, a verb's digest states no figure in that verb's own
result shape, a required verb is missing, an unknown tool or op is listed, or
the ai's harness does not start or dies against dev apis. Exit 2 when the check
cannot judge: a setup step fails (env file, git, uv, gcloud, docker, the
database, a reused worktree with changes), the apis build does not match
`--expect-apis`, any apis response the harness got names another build or none,
the harness made no apis call, the control fails,
the proxy does not come up or stops answering, the commit needs a storage
bucket, the run is interrupted, or the check itself raises.

The harness gets the main checkout's `.env` (`--env-file`) and the shell
environment, keys upper-cased, less every key ending in `_BUCKET` or starting
with `SESSION_STORE_`, `LANGFUSE_` or `OTEL_`: storage stays local and in this
run's database, and nothing is traced. The control sends the .env's `MCP_API_TOKEN`
to the dev ai service.

SIGINT, SIGTERM and SIGHUP stop the servers and drop the database; a second
signal waits for that cleanup. SIGKILL leaves them running. Each run's MCP
transcripts and server logs go to a fresh temporary directory, printed at the
start.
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
import threading
import time
import traceback
from collections import Counter
from collections.abc import AsyncIterator, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx2
import uvicorn
from dotenv import dotenv_values
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from mcp.types import Implementation
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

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
# Readiness and build identity of the API behind the gcloud proxy.
APIS_PROBE_PATH = "/api/presentation/release"
V2_APIS_PROBE_PATH = "/v2"
COMMIT_HEADER = "x-dfo-commit"
_FULL_COMMIT = re.compile(r"[0-9a-f]{40}")
PROXY_READY_S = 60.0
HARNESS_READY_S = 240.0
CALL_TIMEOUT_S = 180.0
LOG_TAIL_LINES = 40
# Keys the harness never gets, besides every key ending in _BUCKET: storage stays
# local and in this run's database, and nothing is traced.
DROPPED_PREFIXES = ("SESSION_STORE_", "LANGFUSE_", "OTEL_")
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
# A frame of more than 20 periods, where a digest cuts its per-period list and
# states the series' first, latest, lowest and highest points in a series line.
LONG_SEARCH_PART = {
    "variable": "gross ODA disbursements",
    "entities": [{"text": "France", "role": "from"}],
    "time": "1990 to 2022",
}
# The verbs every surface must offer: the analysis tools of the 16-tool surface,
# and ops of run_steps on the 7-tool one.
VERBS = ("growth", "aggregate", "rank", "share_of", "compare", "filter")


class SetupError(Exception):
    """The check could not set up what it needs, or cannot judge; exit 2."""


class PairBrokenError(Exception):
    """The ai under test failed against dev apis outside a tool result; exit 1."""


class ToolRefusedError(RuntimeError):
    """The check tried to call a tool off its allowlist: a bug in the check."""


def _say(message: str) -> None:
    print(message, flush=True)


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    """Runs a command to completion; a missing binary or a non-zero exit is a SetupError."""
    try:
        done = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise SetupError(f"cannot run {cmd[0]}: {exc}") from exc
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip()[-2000:]
        raise SetupError(f"`{' '.join(cmd[:4])} ...` exited {done.returncode}:\n{tail}")
    return done.stdout.strip()


# The ai commit and its worktree --------------------------------------------------


def _main_checkout() -> Path:
    common = _run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"])
    return Path(common).parent


def _gcloud_json(*args: str, project: str, region: str) -> Any:
    out = _run(["gcloud", *args, f"--project={project}", f"--region={region}", "--format=json"])
    try:
        return json.loads(out)
    except ValueError as exc:
        raise SetupError(f"gcloud {' '.join(args[:3])} answered no JSON") from exc


def serving_revisions(service: str, status: dict[str, Any]) -> list[str]:
    """The revisions `status`'s traffic split gives more than 0 percent.

    A `latestRevision` entry names the latest ready revision. A service with no
    traffic split, or a serving entry that names no revision, is a SetupError.
    """
    if not status.get("traffic"):
        raise SetupError(f"{service} describes no status.traffic")
    revisions: dict[str, None] = {}
    for entry in status["traffic"]:
        if (entry.get("percent") or 0) <= 0:
            continue
        name = entry.get("revisionName")
        if not name and entry.get("latestRevision"):
            name = status.get("latestReadyRevisionName")
        if not name:
            raise SetupError(f"{service} serves a traffic entry that names no revision: {entry}")
        revisions[name] = None
    if not revisions:
        raise SetupError(f"{service} gives no revision any traffic")
    return list(revisions)


def prod_ai_commits() -> dict[str, str]:
    """Each revision dfo-prod-ai serves, mapped to the commit its image was tagged with.

    A revision records its image by digest only. The service template keeps the
    `<image>:<commit>` tag the deploy set, and that template made the latest
    created revision, so the tag names exactly that revision's commit. A serving
    revision that is not the latest created one has no readable commit.
    """
    described = _gcloud_json(
        "run", "services", "describe", PROD_AI_SERVICE, project=PROD_PROJECT, region=PROD_REGION
    )
    status = described.get("status") or {}
    revisions = serving_revisions(PROD_AI_SERVICE, status)
    containers = (((described.get("spec") or {}).get("template") or {}).get("spec") or {}).get(
        "containers"
    ) or [{}]
    image = containers[0].get("image") or ""
    tag = image.rsplit(":", 1)[-1] if "@" not in image else ""
    if _FULL_COMMIT.fullmatch(tag) is None:
        raise SetupError(f"{PROD_AI_SERVICE}'s template image {image!r} carries no commit tag")
    template_revision = status.get("latestCreatedRevisionName")
    unreadable = [revision for revision in revisions if revision != template_revision]
    if unreadable:
        raise SetupError(
            f"{PROD_AI_SERVICE} serves {', '.join(unreadable)}, which the template "
            f"({template_revision}, {tag[:9]}) did not make, so their commit cannot be read"
        )
    return dict.fromkeys(revisions, tag)


def resolve_ai_under_test(ai_ref: str | None) -> str:
    """`ai_ref`, or the one commit every serving revision of dfo-prod-ai runs."""
    try:
        commits = prod_ai_commits()
    except SetupError as exc:
        if ai_ref is None:
            raise SetupError(f"cannot read the commit prod ai serves: {exc}") from exc
        _say(f"{PROD_AI_SERVICE} serves: unreadable ({exc})")
        return ai_ref
    serving = ", ".join(f"{revision} -> {sha[:9]}" for revision, sha in commits.items())
    _say(f"{PROD_AI_SERVICE} serves: {serving}")
    if ai_ref is not None:
        return ai_ref
    distinct = set(commits.values())
    if len(distinct) != 1:
        raise SetupError(
            f"{PROD_AI_SERVICE} serves {len(distinct)} commits ({serving}); pass --ai-ref"
        )
    return distinct.pop()


def resolve_commit(ref: str) -> str:
    """The full sha of `ref`, fetching origin once if the commit is not local."""
    probe = ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"]
    try:
        return _run(probe)
    except SetupError:
        _run(["git", "fetch", "--quiet", "origin"])
    try:
        return _run(probe)
    except SetupError as exc:
        raise SetupError(f"no commit {ref!r} here or on origin") from exc


def ensure_worktree(sha: str, root: Path) -> Path:
    """A detached worktree of `sha` under `root`, synced; reused when present."""
    path = root / f"pair-{sha[:9]}"
    if path.exists():
        head = _run(["git", "-C", str(path), "rev-parse", "HEAD"])
        if head != sha:
            raise SetupError(f"{path} holds {head[:9]}, not {sha[:9]}; remove it")
        changed = _run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=all"])
        if changed:
            raise SetupError(f"{path} differs from {sha[:9]}; clean or remove it:\n{changed}")
        _say(f"reusing worktree {path}")
    else:
        _run(["git", "worktree", "add", "--detach", str(path), sha])
        _say(f"made worktree {path}")
    # pydantic-settings reads a .env in the working directory, which would bring
    # back every key `harness_env` drops.
    if (path / ".env").exists():
        raise SetupError(f"{path / '.env'} exists; remove it so the harness reads no .env")
    env = {k: v for k, v in os.environ.items() if k not in _UV_CHILD_DROPPED}
    _say("uv sync --frozen --all-packages ...")
    _run(["uv", "sync", "--frozen", "--all-packages", "--quiet"], cwd=path, env=env)
    return path


# Processes ------------------------------------------------------------------------

STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
# `deferring` counts open _signals_deferred blocks; `pending` holds a signal one
# of them held back; `raised` is set once a stop signal has unwound the run.
_signal_state: dict[str, Any] = {"deferring": 0, "pending": None, "raised": False}


def _on_stop_signal(signum: int, _frame: object) -> None:
    """The first SIGINT, SIGTERM or SIGHUP unwinds the run; later ones are ignored."""
    if _signal_state["raised"]:
        return
    if _signal_state["deferring"]:
        _signal_state["pending"] = signum
        return
    _signal_state["raised"] = True
    raise KeyboardInterrupt(signal.Signals(signum).name)


@contextlib.contextmanager
def _signals_deferred() -> Iterator[None]:
    """Holds stop signals until the block ends, so a step and its cleanup run whole.

    A flag, not a signal mask: Python runs handlers on the main thread whichever
    thread the kernel delivers to, and the apis forwarder runs its own thread.
    """
    _signal_state["deferring"] += 1
    try:
        yield
    finally:
        _signal_state["deferring"] -= 1
        pending = _signal_state["pending"]
        if not _signal_state["deferring"] and pending and not _signal_state["raised"]:
            _signal_state["raised"] = True
            raise KeyboardInterrupt(signal.Signals(pending).name)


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
        with _signals_deferred():
            self._stop()

    def _stop(self) -> None:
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
        if self._group_alive():
            _say(f"WARNING: {self.name}'s process group {self.process.pid} survived SIGKILL")
        else:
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
    with _signals_deferred(), log.open("wb") as out:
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


def apis_build(apis_url: str, *, probe_path: str) -> str:
    """Reads the full commit from the selected readiness probe."""
    url = f"{apis_url}{probe_path}"
    try:
        response = httpx2.get(url, timeout=10.0, follow_redirects=False)
    except httpx2.HTTPError as exc:
        raise SetupError(
            f"dev apis probe {probe_path} did not answer ({type(exc).__name__})"
        ) from exc
    if response.status_code != 200:
        raise SetupError(f"dev apis probe {probe_path} returned HTTP {response.status_code}")
    build = response.headers.get(COMMIT_HEADER)
    if build is None:
        raise SetupError(f"dev apis probe {probe_path} is missing {COMMIT_HEADER}")
    if _FULL_COMMIT.fullmatch(build) is None:
        raise SetupError(
            f"dev apis probe {probe_path} has invalid {COMMIT_HEADER} (expected a full SHA)"
        )
    return build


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


def start_apis_proxy(
    stack: contextlib.ExitStack, log_dir: Path, *, probe_path: str = APIS_PROBE_PATH
) -> tuple[Server, str]:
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
    wait_ready(server, f"{url}{probe_path}", timeout_s=PROXY_READY_S, ready={200})
    return server, url


# Headers a proxy hop owns; the forwarder neither passes them on nor copies them back.
_HOP_HEADERS = frozenset(
    {
        "host",
        "connection",
        "keep-alive",
        "transfer-encoding",
        "te",  # codespell:ignore te
        "trailer",
        "upgrade",
    }
)
# An id in a route, printed as its kind: spec_<hex> as {spec}, sha256:<hex> as {sha256}.
_ID_SEGMENT = re.compile(r"\b(spec|cv|ops|ocv|sha256)[_:][0-9a-f]+")


class ApisForwarder:
    """A local HTTP forwarder between the harness and the gcloud proxy.

    apis stamps its build commit on every response in `x-dfo-commit`. Each
    response the harness gets is checked against the expected build, so a dev
    deploy that moves traffic mid-run cannot pass as the release: a response with
    the header missing or naming another commit is a fault. It runs uvicorn on its
    own thread.
    """

    def __init__(self, upstream: str, expected: str) -> None:
        self.upstream = upstream
        self.expected = expected
        self.verified = 0
        self.faults: list[str] = []
        self.routes: Counter[str] = Counter()
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self._client: httpx2.AsyncClient | None = None
        app = Starlette(
            routes=[Route("/{path:path}", self._forward, methods=_METHODS)],
            lifespan=self._lifespan,
        )
        config = uvicorn.Config(
            app, host="127.0.0.1", port=self.port, log_level="warning", access_log=False
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, name="apis-forwarder")

    @contextlib.asynccontextmanager
    async def _lifespan(self, _app: Starlette) -> AsyncIterator[None]:
        async with httpx2.AsyncClient(timeout=httpx2.Timeout(CALL_TIMEOUT_S)) as client:
            self._client = client
            yield

    async def _forward(self, request: Request) -> Response:
        assert self._client is not None
        route = f"{request.method} {request.url.path}"
        self.routes[_ID_SEGMENT.sub(r"{\1}", route)] += 1
        url = f"{self.upstream}{request.url.path}"
        if request.url.query:
            url = f"{url}?{request.url.query}"
        headers = [
            (k, v)
            for k, v in request.headers.items()
            if k not in _HOP_HEADERS and k != "content-length"
        ]
        upstream_request = self._client.build_request(
            request.method, url, headers=headers, content=await request.body()
        )
        try:
            upstream = await self._client.send(upstream_request, stream=True)
        except httpx2.HTTPError as exc:
            self.faults.append(f"{route}: no answer ({type(exc).__name__})")
            return Response(status_code=502)
        commit = upstream.headers.get(COMMIT_HEADER)
        if commit and commit.startswith(self.expected):
            self.verified += 1
        else:
            self.faults.append(f"{route}: {COMMIT_HEADER} {commit or 'missing'}")
        response = StreamingResponse(
            self._body(upstream, route),
            status_code=upstream.status_code,
            background=BackgroundTask(upstream.aclose),
        )
        response.raw_headers = [
            (k.encode("latin-1"), v.encode("latin-1"))
            for k, v in upstream.headers.multi_items()
            if k.lower() not in _HOP_HEADERS
        ]
        return response

    async def _body(self, upstream: httpx2.Response, route: str) -> AsyncIterator[bytes]:
        """The upstream body as it arrives; a read that fails is a fault, then re-raised."""
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        except Exception as exc:
            self.faults.append(f"{route}: body read failed ({type(exc).__name__}: {exc})")
            raise

    def start(self, stack: contextlib.ExitStack) -> None:
        with _signals_deferred():
            self._thread.start()
            stack.callback(self.stop)
        deadline = time.monotonic() + 10.0
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() > deadline:
                raise SetupError("the apis forwarder did not start")
            time.sleep(0.05)
        _say(f"apis forwarder on {self.url}, checking {COMMIT_HEADER} {self.expected[:9]}")

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10.0)
        state = "still running" if self._thread.is_alive() else "stopped"
        _say(f"{state}: apis forwarder")

    def check_faults(self) -> None:
        """Raises SetupError when a response named another build or none, or broke off."""
        if self.faults:
            shown = "\n".join(self.faults[:10])
            raise SetupError(
                f"{len(self.faults)} apis responses named no build {self.expected[:9]}, "
                f"or broke off:\n{shown}"
            )

    def verdict(self) -> None:
        """Raises SetupError unless every response named the build, and some came."""
        self.check_faults()
        if self.verified == 0:
            raise SetupError("the harness made no apis call, so nothing bound the run to a build")
        _say(f"apis responses verified as build {self.expected[:9]}: {self.verified}")


_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]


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
        with _signals_deferred():
            try:
                _run([*psql, "-c", f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'])
                _say(f"dropped database {name}")
            except SetupError as exc:
                _say(f"could not drop database {name}: {exc}")


# VIRTUAL_ENV would point uv at this checkout's venv; UV_ENV_FILE would make uv
# load a dotenv into the child after harness_env filtered it.
_UV_CHILD_DROPPED = frozenset({"VIRTUAL_ENV", "UV_ENV_FILE"})


def _dropped(key: str) -> bool:
    return key.endswith("_BUCKET") or key.startswith(DROPPED_PREFIXES)


def harness_env(env_file: Path) -> dict[str, str]:
    """The .env and the shell environment, the shell winning, less every dropped key.

    Keys are upper-cased first, as the services' settings read them case-blind, so
    `frame_store_bucket` is dropped like `FRAME_STORE_BUCKET` and each forced
    override replaces every case variant.

    Dropped keys are unset, not blanked: the services test a bucket setting with
    `is not None`, so an empty value would name a bucket called "".
    """
    from_file = {k.upper(): v for k, v in dotenv_values(env_file).items() if v is not None}
    from_shell = {k.upper(): v for k, v in os.environ.items() if k.upper() not in _UV_CHILD_DROPPED}
    merged = from_file | from_shell
    return {k: v for k, v in merged.items() if not _dropped(k) and k not in _UV_CHILD_DROPPED}


def start_harness(
    worktree: Path,
    *,
    stack: contextlib.ExitStack,
    env_file: Path,
    apis_url: str,
    database_url: str,
    token: str,
    log_dir: Path,
    v2_presentation: bool = False,
) -> tuple[Server, str]:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = harness_env(env_file)
    # The harness derives its chart write tokens from this secret and refuses to
    # start without it, and apis refuses a principal it does not hold, so no
    # placeholder serves.
    if not env.get("DFO_CALLER_PRINCIPAL"):
        raise SetupError(
            f"{env_file} sets no DFO_CALLER_PRINCIPAL, which the harness needs to start; "
            "run `just env` to fill it from Secret Manager"
        )
    if v2_presentation and not env.get("LIVE_REFRESH_PRINCIPAL"):
        raise SetupError(
            f"{env_file} sets no LIVE_REFRESH_PRINCIPAL, which the harness needs to start "
            "with --v2-presentation; run `just env` to fill it from Secret Manager"
        )
    env |= {
        "PORT": str(port),
        "DFO_APIS_URL": apis_url,
        "SEARCH_API_URL": apis_url,
        "DATABASE_URL": database_url,
        "PRESENTATION_PUBLIC_URL": f"{base}/mcp/presentation",
        "MCP_API_TOKEN": token,
        "V2_GRAPH_ENABLED": "true" if v2_presentation else "false",
        "V2_PRESENTATION_ENABLED": "true" if v2_presentation else "false",
        "V2_COMPONENTS_ENABLED": "true" if v2_presentation else "false",
    }
    # The harness refuses to start on a model it has no surface for, and the
    # .env names today's models. Public /mcp calls no model, so the commit's own
    # .env.example defaults serve.
    example = dotenv_values(worktree / ".env.example")
    env |= {k.upper(): v for k, v in example.items() if k.upper().endswith("MODEL_NAME") and v}
    server = start_server(
        "harness",
        ["uv", "run", "--frozen", "--no-env-file", "harness-server"],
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
# Arguments for each verb over the fixed frame, valid on both surfaces. A run_steps
# op or a tool the check does not know fails the run, so a new verb cannot pass
# unchecked.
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
# Tools this check may call; calling any other raises ToolRefusedError.
READ_ONLY_TOOLS = frozenset(
    {"search", "get_data", "get_methodology", "describe", "run_steps"}
) | set(VERB_ARGS)
# Listed tools the check knows and leaves alone: they write, take two frames, or
# describe. Any listed tool in neither set fails the run.
KNOWN_OTHER_TOOLS = frozenset(
    {
        "chart",
        # The 16-tool surface lists `export_data`; the 7-tool one `download_data`.
        "export_data",
        "download_data",
        "write_component",
        "describe_component",
        "describe_frame",
        "sources",
        "join",
        # The guide tool: `get_methodology` on the 7-tool surface, `get_skill` on the
        # 16-tool one and on 7-tool builds before the rename.
        "get_methodology",
        "get_skill",
        "describe",
    }
)


def unknown_tools(names: Iterable[str]) -> list[str]:
    """The listed tool names in neither READ_ONLY_TOOLS nor KNOWN_OTHER_TOOLS, sorted."""
    return sorted(set(names) - READ_ONLY_TOOLS - KNOWN_OTHER_TOOLS)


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


_NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?"
# A money figure as the digests print it: "US$14.5 billion", "+US$7.5 billion", or
# a bare number.
_MONEY = rf"[-+]?(?:US\$)?{_NUMBER}(?:\s*(?:thousand|million|billion|trillion))?"
# A labelled value: "  time_period=2019 [2019, 3 rows]: 60367070000", or a kept
# row "  stat_var=dcid:..., time_period=2019: 26900500000 [CurrencyUSD]". The
# label before the last colon must hold an "=" or a year, which leaves out echoes
# such as "  rows: 0".
_VALUE = rf"^\s+.*(?:=|\b\d{{4}}\b)[^:]*:\s*{_NUMBER}(?:\s*\[[^\]]*\]|\s*\([^)]*\))?\s*$"
# The result lines each verb's digest states, in either of two wordings. In raw
# numbers: growth and change_over a percentage after the entity ("...(country/DEU):
# +49.3% (value 0.49...)"); rank and top_n a "#1" entity and its value ("#1
# ...(country/DEU): 135701510000 [...]"); share_of and share_of_total a period's
# quotient ("2019: 14543970000 / 60367070000 = 24.093%"); compare a period's two
# sides and delta ("2019: 145 -> 269 (delta 124)"). In scaled money: "2019: US$60.4
# billion", "1. Germany: US$135.7 billion (46.5%)", "2019: 24.0%, US$14.5 billion
# of US$60.4 billion", "first US$12.4 billion in 2019 (Germany ...)". The surface
# of the release under test may print either.
_SHARE_OLD = rf"^\s+\d{{4}}\S*:\s*{_NUMBER}\s*/\s*{_NUMBER}\s*=\s*{_NUMBER}%"
_SHARE_NEW = rf"^\s+\d{{4}}\S*:\s*{_NUMBER}%,\s*{_MONEY} of {_MONEY}"
_PERCENT = rf"^\s+\S[^:]*:\s*{_NUMBER}%"
_RANK_OLD = rf"^\s+#\d+\s[^:]*:\s*{_NUMBER}\b"
_RANK_NEW = rf"^\s+\d+\.\s[^:]*:\s*{_MONEY}"
_PERIOD_NEW = rf"^\s+\d{{4}}:\s*{_MONEY}\s*$"
# A kept row in scaled money: "  Germany, 2019: US$26.9 billion". The figure ends the
# line, so an echo such as "  Periods 2019 to 2022: 0 rows kept" states none.
_KEPT_NEW = rf"^\s+.*(?:=|\b\d{{4}}\b)[^:]*:\s*{_MONEY}\s*$"
# A list cut to its 20 largest entries prints one series line in place of its
# entries: "first US$313 (1990), latest ..." or "first 43.196% (1990), latest ...".
_CUT_SERIES = rf"^.*\bfirst\s+{_MONEY}%?\s+\(\d{{4}}\),\s+latest\s"
FIGURE_SHAPES: dict[str, tuple[re.Pattern[str], ...]] = {
    verb: tuple(re.compile(pattern) for pattern in patterns)
    for verb, patterns in {
        "growth": (_PERCENT,),
        "change_over": (_PERCENT,),
        "aggregate": (_VALUE, _PERIOD_NEW, _CUT_SERIES),
        "total_by": (_VALUE, _PERIOD_NEW, _CUT_SERIES),
        "filter": (_VALUE, _KEPT_NEW),
        "rank": (_RANK_OLD, _RANK_NEW),
        "top_n": (_RANK_OLD, _RANK_NEW),
        "share_of": (_SHARE_OLD, _SHARE_NEW, _CUT_SERIES),
        "share_of_total": (_SHARE_OLD, _SHARE_NEW, _CUT_SERIES),
        "compare": (
            rf"^\s+\d{{4}}\S*:\s*{_NUMBER}\s*->\s*{_NUMBER}\s*\(delta {_NUMBER}\)",
            rf"^\s+(?:first|latest)\s+{_MONEY}\s+in\s+\d{{4}}",
            _CUT_SERIES,
        ),
    }.items()
}
# A series line states four points, each a value and its year: "first US$60.4
# billion (2019)" or "first US$12.4 billion in 2019".
SERIES_POINTS = ("first", "latest", "lowest", "highest")
# A list of 20 periods or fewer prints whole, with the same series line, so a long
# series must also count more than 20 sums: "33 sums, by period." in the cut form.
LONG_SERIES_SUMS = 21


def _figure_lines(verb: str, text: str) -> list[str]:
    """The lines of `verb`'s digest that state a result figure in either wording."""
    shapes = FIGURE_SHAPES[verb]
    return [line.strip() for line in text.splitlines() if any(s.match(line) for s in shapes)]


def missing_series_points(text: str) -> list[str]:
    """The points of SERIES_POINTS that `text` does not state with a value and a year."""
    return [
        point
        for point in SERIES_POINTS
        if not re.search(rf"\b{point}\s+{_MONEY}%?\s*(?:\(\d{{4}}\)|in\s+\d{{4}})", text)
    ]


def long_series_fault(text: str) -> str | None:
    """Why `text` is no long series' digest: a point of SERIES_POINTS without a value
    and a year, or no count of LONG_SERIES_SUMS sums or more. None when it is one."""
    if missing := missing_series_points(text):
        return f"no value and year for {', '.join(missing)}"
    counts = [int(count.replace(",", "")) for count in re.findall(r"\b(\d[\d,]*) sums\b", text)]
    if not any(count >= LONG_SERIES_SUMS for count in counts):
        return f"no count of {LONG_SERIES_SUMS} sums or more"
    return None


class Flow:
    """One MCP session over a harness's public /mcp, calling only allowlisted tools."""

    def __init__(self, client: Client) -> None:
        self.client = client
        self.transcript: list[dict[str, Any]] = []

    async def call(self, tool: str, args: dict[str, Any]) -> Any:
        if tool not in READ_ONLY_TOOLS:
            raise ToolRefusedError(f"refusing MCP tool {tool!r}: not on the allowlist")
        steps = args.get("steps", []) if tool == "run_steps" else []
        if any(step.get("op") in NOT_VERBS for step in steps):
            raise ToolRefusedError("refusing a run_steps plan with a chart or join step")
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


def _ms(start: float) -> int:
    return int((time.monotonic() - start) * 1000)


async def _attempt(flow: Flow, tool: str, args: dict[str, Any]) -> tuple[Any, str]:
    """Calls a tool; an exception other than ToolRefusedError becomes the error string."""
    try:
        return await flow.call(tool, args), ""
    except ToolRefusedError:
        raise
    except Exception as exc:
        return None, f"call raised {type(exc).__name__}: {exc}"


def _verb_outcome(verb: str, via: str, result: Any, error: str, start: float) -> Outcome:
    if result is None:
        return Outcome(verb, False, via, _head(error), _ms(start))
    text = _text(result)
    if result.is_error:
        return Outcome(verb, False, via, _head(text), _ms(start))
    figures = _figure_lines(verb, text)
    if not figures:
        return Outcome(verb, False, via, f"no figure in the result: {_head(text)}", _ms(start))
    detail = f"{len(figures)} figure lines; {figures[0]}"
    return Outcome(verb, True, via, _head(detail, ok=True), _ms(start))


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


async def _load_frame(
    flow: Flow, outcomes: list[Outcome], part: dict[str, Any], *, suffix: str = ""
) -> dict[str, str] | None:
    """search -> get_data for `part`, recording both; the frame's ref, or None on a fault."""
    start = time.monotonic()
    search, error = await _attempt(flow, "search", {"parts": [part]})
    text = _text(search) if search else error
    spec_ids = re.findall(r"spec_[0-9a-f]{32}", text)
    ok = search is not None and not search.is_error and bool(spec_ids)
    outcomes.append(Outcome(f"search{suffix}", ok, "tool", _head(text, ok=ok), _ms(start)))
    if not ok:
        return None

    start = time.monotonic()
    data, error = await _attempt(flow, "get_data", {"spec_id": spec_ids[0]})
    text = _text(data) if data else error
    ref = re.search(r"spec_id=(spec_[0-9a-f]{32}), content_version=(cv_[0-9a-f]+)", text)
    ok = data is not None and not data.is_error and ref is not None
    coverage = next((line for line in text.splitlines() if line.startswith("Coverage:")), "")
    outcomes.append(
        Outcome(f"get_data{suffix}", ok, "tool", coverage if ok else _head(text), _ms(start))
    )
    if ref is None or not ok:
        return None
    return {"spec_id": ref.group(1), "content_version": ref.group(2)}


async def _flow_calls(flow: Flow, flow_result: FlowResult) -> None:
    """search -> get_data -> every analysis verb, then a long series, recording an Outcome per call."""
    outcomes = flow_result.outcomes
    tools = {tool.name: tool for tool in await flow.client.list_tools()}
    flow_result.tools = sorted(tools)

    frame_ref = await _load_frame(flow, outcomes, SEARCH_PART)
    if frame_ref is None:
        return

    if "run_steps" in tools:
        offered = [op for op in _run_steps_ops(tools["run_steps"]) if op not in NOT_VERBS]
        via = "run_steps"
    else:
        offered = [name for name in tools if name not in KNOWN_OTHER_TOOLS]
        via = "tool"
    if unknown := unknown_tools(tools):
        detail = f"listed tools this check does not know: {', '.join(unknown)}"
        outcomes.append(Outcome("surface", False, "tool", detail))
    for verb in VERBS:
        if verb not in offered:
            outcomes.append(Outcome(verb, False, via, "the surface does not offer this verb"))
    for verb in offered:
        if verb not in VERB_ARGS:
            if via == "run_steps":
                outcomes.append(Outcome(verb, False, via, "this check holds no arguments for it"))
            continue
        args = {"frame_ref": frame_ref, **VERB_ARGS[verb]}
        start = time.monotonic()
        if via == "run_steps":
            plan = {"steps": [{"id": "s1", "op": verb, "args": args}]}
            result, error = await _attempt(flow, "run_steps", plan)
        else:
            result, error = await _attempt(flow, verb, args)
        outcomes.append(_verb_outcome(verb, via, result, error, start))

    await _long_series(flow, outcomes, offered, via)


async def _long_series(flow: Flow, outcomes: list[Outcome], offered: list[str], via: str) -> None:
    """A per-period sum over more than 20 years must state its first, latest, lowest and
    highest, and count its sums, by `total_by`, else by `aggregate` where the surface
    does not offer `total_by`."""
    verb = next((verb for verb in ("total_by", "aggregate") if verb in offered), None)
    if verb is None:
        detail = "the surface offers neither total_by nor aggregate"
        outcomes.append(Outcome("total_by (long)", False, via, detail))
        return
    frame_ref = await _load_frame(flow, outcomes, LONG_SEARCH_PART, suffix=" (long)")
    if frame_ref is None:
        return
    args = {"frame_ref": frame_ref, **VERB_ARGS[verb]}
    start = time.monotonic()
    if via == "run_steps":
        result, error = await _attempt(
            flow, "run_steps", {"steps": [{"id": "s1", "op": verb, "args": args}]}
        )
    else:
        result, error = await _attempt(flow, verb, args)
    call = f"{verb} (long)"
    if result is None or result.is_error:
        detail = _head(error if result is None else _text(result))
        outcomes.append(Outcome(call, False, via, detail, _ms(start)))
        return
    text = _text(result)
    if (fault := long_series_fault(text)) is not None:
        detail = f"{fault}: {_head(text)}"
        outcomes.append(Outcome(call, False, via, detail, _ms(start)))
        return
    outcomes.append(
        Outcome(call, True, via, "first, latest, lowest, highest and count stated", _ms(start))
    )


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
    parser.add_argument(
        "--expect-apis",
        metavar="SHA",
        help="the apis release commit; exit 2 unless dev apis reports a build starting with it",
    )
    parser.add_argument(
        "--v2-presentation",
        action="store_true",
        help="probe /v2 and enable v2 Presentation in the harness (requires the refresh grant); "
        "an ai commit that reads /v2 alone needs it",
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


def _check_apis_build(build: str, expected: str | None) -> None:
    if expected is not None and not build.startswith(expected.lower()):
        raise SetupError(f"dev apis serves {build[:9]}, not the expected apis {expected}")


def _pair_fault(
    message: str,
    *,
    proxy: Server,
    apis_url: str,
    forwarder: ApisForwarder,
    probe_path: str = APIS_PROBE_PATH,
) -> Exception:
    """A pair-phase failure: exit 1, unless apis answered from another build or the
    proxy stopped answering."""
    try:
        forwarder.check_faults()
    except SetupError as exc:
        return exc
    if not _answers(f"{apis_url}{probe_path}"):
        return SetupError(f"the dev apis proxy stopped answering; log tail:\n{proxy.tail()}")
    return PairBrokenError(message)


def _recheck_prod(sha: str, ai_ref: str | None, *, strict: bool) -> None:
    """Reads the commit prod ai serves again and prints it beside the result.

    With `strict` and no `ai_ref`, a commit other than `sha`, or none readable, is a
    SetupError: the run tested something prod no longer serves.
    """
    _say("")
    if ai_ref is not None or not strict:
        resolve_ai_under_test(ai_ref or sha)
        return
    try:
        serving = resolve_ai_under_test(None)
    except SetupError as exc:
        raise SetupError(
            f"tested ai {sha[:9]}, but the commit prod ai serves can no longer be read: {exc}"
        ) from exc
    if serving != sha:
        raise SetupError(f"tested ai {sha[:9]}, but {PROD_AI_SERVICE} now serves {serving[:9]}")


def check(arguments: argparse.Namespace) -> int:
    main_checkout = _main_checkout()
    env_file = arguments.env_file or main_checkout / ".env"
    if not env_file.is_file():
        raise SetupError(f"no env file at {env_file}")
    dev_token = dotenv_values(env_file).get("MCP_API_TOKEN")
    if not dev_token:
        raise SetupError(f"{env_file} sets no MCP_API_TOKEN for the dev ai control")

    sha = resolve_commit(resolve_ai_under_test(arguments.ai_ref))
    _say(f"ai under test: {sha} ({'--ai-ref' if arguments.ai_ref else PROD_AI_SERVICE})")
    run_dir = Path(tempfile.mkdtemp(prefix="release-pair-check-"))
    _say(f"transcripts and logs: {run_dir}")

    probe_path = V2_APIS_PROBE_PATH if arguments.v2_presentation else APIS_PROBE_PATH
    with contextlib.ExitStack() as stack:
        proxy, apis_url = start_apis_proxy(stack, run_dir, probe_path=probe_path)
        build = apis_build(apis_url, probe_path=probe_path)
        _say(f"dev apis build reached: {build}")
        _check_apis_build(build, arguments.expect_apis)

        try:
            control = asyncio.run(
                run_flow(
                    "control (deployed dev ai)",
                    _control_url(),
                    dev_token,
                    transcript=run_dir / "control.json",
                )
            )
        except ToolRefusedError:
            raise
        except Exception as exc:
            raise SetupError(
                f"the control against dev ai raised {type(exc).__name__}: {exc}"
            ) from exc
        print_table(control)
        if not control.ok:
            raise SetupError("the control failed against dev ai, so a pair result means nothing")

        root = arguments.worktrees or main_checkout.parent / "dfo-ai-worktrees"
        worktree = ensure_worktree(sha, root)
        with _signals_deferred():
            database = stack.enter_context(scratch_database(f"pair_{sha[:9]}_{int(time.time())}"))
        forwarder = ApisForwarder(apis_url, arguments.expect_apis or build)
        forwarder.start(stack)
        token = secrets.token_urlsafe(24)
        try:
            harness, base = start_harness(
                worktree,
                stack=stack,
                env_file=env_file,
                apis_url=forwarder.url,
                database_url=database,
                token=token,
                log_dir=run_dir,
                v2_presentation=arguments.v2_presentation,
            )
        except SetupError as exc:
            if "bucket" in str(exc).lower():
                raise SetupError(
                    f"ai {sha[:9]} needs a storage bucket, which this check withholds: {exc}"
                ) from exc
            raise _pair_fault(
                f"ai {sha[:9]}'s harness did not start against dev apis: {exc}",
                proxy=proxy,
                apis_url=apis_url,
                forwarder=forwarder,
                probe_path=probe_path,
            ) from exc
        try:
            pair = asyncio.run(
                run_flow(
                    f"pair (ai {sha[:9]} on dev apis)",
                    f"{base}/mcp/",
                    token,
                    transcript=run_dir / "pair.json",
                )
            )
        except ToolRefusedError:
            raise
        except Exception as exc:
            raise _pair_fault(
                f"the pair flow raised {type(exc).__name__}: {exc}; harness log tail:\n"
                f"{harness.tail()}",
                proxy=proxy,
                apis_url=apis_url,
                forwarder=forwarder,
                probe_path=probe_path,
            ) from exc
        if not pair.ok:
            print_table(pair)
            forwarder.check_faults()
            _recheck_prod(sha, arguments.ai_ref, strict=False)
            _say(f"\ntranscripts and logs: {run_dir}")
            raise _pair_fault(
                f"ai {sha[:9]} cannot serve every call against dev apis {build[:9]}.",
                proxy=proxy,
                apis_url=apis_url,
                forwarder=forwarder,
                probe_path=probe_path,
            )
        forwarder.verdict()
        routes = ", ".join(f"{route} x{n}" for route, n in sorted(forwarder.routes.items()))
        _say(f"apis routes the harness called: {routes}")
    print_table(pair)
    _recheck_prod(sha, arguments.ai_ref, strict=True)
    _say(f"\ntranscripts and logs: {run_dir}")
    _say(
        f"\nPASS: every call returned a value, and all {forwarder.verified} apis responses "
        f"came from build {forwarder.expected[:9]}."
    )
    return EXIT_OK


def main() -> int:
    arguments = _arguments()
    for signum in STOP_SIGNALS:
        signal.signal(signum, _on_stop_signal)
    try:
        return check(arguments)
    except PairBrokenError as exc:
        _say(f"\nFAIL: {exc}")
        return EXIT_PAIR_BROKEN
    except SetupError as exc:
        _say(f"\nENVIRONMENT: {exc}")
        return EXIT_ENVIRONMENT
    except KeyboardInterrupt as exc:
        _say(f"\ninterrupted ({exc}); stopped what the check started")
        return EXIT_ENVIRONMENT
    except Exception:
        traceback.print_exc()
        _say("\nERROR: the check itself failed, so it cannot judge the pairing")
        return EXIT_ENVIRONMENT


if __name__ == "__main__":
    sys.exit(main())

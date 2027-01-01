"""`.github/scripts/deploy_needed.sh`, run with `gcloud` and `docker` stubbed on PATH against a temporary git
repository: whether a deploy run moves the service onto its commit, judged against the commit
of the image the latest ready revision serves."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

_SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "deploy_needed.sh"

# Each call is logged one argv per line. `run services describe` prints the file in $STUB_DIR
# named for the field its `--format` asks for (`latest_ready`, `latest_created` or
# `template_image`), and
# `run revisions describe REV` prints $STUB_DIR/revisions/REV, and fails when it is absent, as
# gcloud does for an unknown revision. A service field with no file prints nothing, as gcloud's
# `value()` does for a missing field.
_GCLOUD = """#!/usr/bin/env bash
printf '%s ' "$@" >> "$STUB_LOG"
echo >> "$STUB_LOG"
format=""
for arg in "$@"; do
  case "$arg" in --format=*) format="${arg#--format=}" ;; esac
done
if [ "$1 $2 $3" = "run services describe" ]; then
  case "$format" in
    'value(status.latestReadyRevisionName)') cat "$STUB_DIR/latest_ready" 2>/dev/null ;;
    'value(status.latestCreatedRevisionName)') cat "$STUB_DIR/latest_created" 2>/dev/null ;;
    'value(spec.template.spec.containers[0].image)') cat "$STUB_DIR/template_image" 2>/dev/null ;;
  esac
  exit 0
fi
if [ "$1 $2 $3" = "run revisions describe" ]; then
  [ -f "$STUB_DIR/revisions/$4" ] || exit 1
  if [ "$format" = 'value(spec.containers[0].image)' ]; then
    cat "$STUB_DIR/revisions/$4"
  fi
  exit 0
fi
exit 1
"""

# `buildx imagetools inspect REF` prints the config the registry holds for REF, and fails for
# an image it lacks.
_DOCKER = """#!/usr/bin/env bash
[ "$1 $2 $3" = "buildx imagetools inspect" ] || exit 1
[ "$5 $6" = "--format {{json .Image}}" ] || exit 1
cat "$STUB_DIR/registry/${4##*:}"
"""

_DIGEST = "5c" * 32

_REGISTRY = "northamerica-northeast1-docker.pkg.dev/dev-fin-observatory/ai/dfo-ai"

_GIT_ENV = {
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", *args],
        cwd=repo,
        env={**os.environ, **_GIT_ENV},
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def _commit(repo: Path, *paths: str) -> str:
    """Commit a change to each of `paths` and return the new commit."""
    for path in paths:
        file = repo / path
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("a") as handle:
            handle.write("change\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "change")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "dev")
    _commit(repo, "pyproject.toml", "packages/common/src/common/core.py")
    return repo


def _serve(
    stub: Path, commit: str | None, *, index: bool = True, template: str | None = None
) -> None:
    """Make revision `ai-00001` the latest ready revision, with the service template naming
    `template`. The revision names its image by digest, as Cloud Run does, and the registry
    holds that image's config, labelled with `commit` (unlabelled when `None`), under its
    platform for an `index`."""
    (stub / "revisions").mkdir(parents=True, exist_ok=True)
    (stub / "registry").mkdir(exist_ok=True)
    (stub / "latest_ready").write_text("ai-00001\n")
    (stub / "latest_created").write_text("ai-00001\n")
    (stub / "revisions" / "ai-00001").write_text(f"{_REGISTRY}@sha256:{_DIGEST}\n")
    labels = None if commit is None else {"org.opencontainers.image.revision": commit}
    config = {"os": "linux", "config": {"Env": ["PORT=8080"], "Labels": labels}}
    (stub / "registry" / _DIGEST).write_text(
        json.dumps({"linux/amd64": config} if index else config)
    )
    if template is not None:
        (stub / "template_image").write_text(template + "\n")


def _run(repo: Path, stub: Path, sha: str, *, event: str = "push") -> tuple[int, str | None, int]:
    """Run the script for commit `sha` and return its exit status, the `deploy` value it wrote
    (`None` when it wrote none), and how many gcloud calls it made."""
    bin_dir = stub / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name, script in (("gcloud", _GCLOUD), ("docker", _DOCKER)):
        (bin_dir / name).write_text(script)
        (bin_dir / name).chmod(0o755)
    log = stub / "gcloud.log"
    log.write_text("")
    output = stub / "github_output"
    output.write_text("")
    done = subprocess.run(
        ["bash", str(_SCRIPT)],
        cwd=repo,
        env={
            **_GIT_ENV,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "STUB_DIR": str(stub),
            "STUB_LOG": str(log),
            "EVENT": event,
            "SERVICE_AI": "dfo-dev-ai",
            "REGION": "northamerica-northeast1",
            "PROJECT_ID": "dev-fin-observatory",
            "GITHUB_SHA": sha,
            "GITHUB_OUTPUT": str(output),
            "RETRY_SECONDS": "0",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    decisions = [
        line.removeprefix("deploy=")
        for line in output.read_text().splitlines()
        if line.startswith("deploy=")
    ]
    assert len(decisions) <= 1
    calls = len([line for line in log.read_text().splitlines() if line.strip()])
    return done.returncode, (decisions[0] if decisions else None), calls


def test_a_dispatch_deploys_without_reading_the_service(repo: Path, tmp_path: Path):
    head = _git(repo, "rev-parse", "HEAD")
    _serve(tmp_path / "stub", head)

    assert _run(repo, tmp_path / "stub", head, event="workflow_dispatch") == (0, "true", 0)


@pytest.mark.parametrize("index", [True, False], ids=["index", "manifest"])
@pytest.mark.parametrize("serving_ahead", [True, False], ids=["serving-newer", "serving-same"])
def test_a_serving_commit_that_contains_this_one_skips(
    repo: Path, tmp_path: Path, serving_ahead: bool, index: bool
):
    """A re-run of an older run, or of the run that deployed, cannot roll the service back."""
    this = _commit(repo, "services/harness/src/harness/app.py")
    serving = _commit(repo, "services/harness/src/harness/app.py") if serving_ahead else this
    _serve(tmp_path / "stub", serving, index=index)

    assert _run(repo, tmp_path / "stub", this)[:2] == (0, "false")


@pytest.mark.parametrize(
    ("path", "deploy"),
    [
        pytest.param("docs/guide.md", "false", id="docs"),
        pytest.param("README.md", "false", id="root-markdown"),
        pytest.param("packages/common/tests/test_core.py", "false", id="member-tests"),
        pytest.param("packages/testkit/src/testkit/net.py", "false", id="testkit"),
        pytest.param("services/harness/tests/test_app.py", "false", id="service-tests"),
        pytest.param("packages/common/benchmarks/bench_frames.py", "false", id="benchmarks"),
        pytest.param("deploy/release_pair_check.py", "false", id="release-pair-check"),
        pytest.param("services/harness/README.md", "false", id="member-readme"),
        pytest.param("tests/test_x.py", "false", id="root-tests"),
        pytest.param(".github/dependabot.yml", "false", id="github-dot-dir"),
        pytest.param(".github/workflows/deploy-prod.yml", "false", id="prod-workflow"),
        pytest.param("packages/common/src/common/core.py", "true", id="member-src"),
        pytest.param("services/harness/src/harness/skills/guide.md", "true", id="src-markdown"),
        pytest.param("uv.lock", "true", id="lockfile"),
        pytest.param(".github/workflows/build-deploy.yml", "true", id="deploy-steps"),
        pytest.param("deploy/Dockerfile.ai", "true", id="dockerfile"),
    ],
)
def test_an_older_serving_commit_deploys_only_for_an_image_or_deploy_change(
    repo: Path, tmp_path: Path, path: str, deploy: str
):
    """The excluded pathspecs match with `glob`: `*.md` names root Markdown alone, so Markdown
    under src/ deploys; `packages/*/tests/**` names every member's tests and `tests/**` the
    workspace's own; `packages/testkit/**` names the test kit; and dot paths under `.github/`
    match."""
    serving = _git(repo, "rev-parse", "HEAD")
    this = _commit(repo, path)
    _serve(tmp_path / "stub", serving)

    assert _run(repo, tmp_path / "stub", this)[:2] == (0, deploy)


def test_a_test_only_push_that_replaced_a_pending_image_change_deploys_it(
    repo: Path, tmp_path: Path
):
    """A0 serves; push A changes src and waits; push B changes tests alone and replaces A's
    pending run. B's run compares against A0, so A's change deploys."""
    a0 = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "packages/common/src/common/core.py")
    b = _commit(repo, "packages/common/tests/test_core.py")
    _serve(tmp_path / "stub", a0)

    assert _run(repo, tmp_path / "stub", b)[:2] == (0, "true")


def test_a_diverged_serving_commit_with_an_image_difference_deploys(repo: Path, tmp_path: Path):
    base = _git(repo, "rev-parse", "HEAD")
    serving = _commit(repo, "services/harness/src/harness/app.py")
    _git(repo, "checkout", "-q", "-b", "other", base)
    this = _commit(repo, "services/harness/tests/test_app.py")
    _serve(tmp_path / "stub", serving)

    assert _run(repo, tmp_path / "stub", this)[:2] == (0, "true")


def test_the_latest_ready_revision_decides_and_the_template_is_ignored(repo: Path, tmp_path: Path):
    """A newer revision that failed to start leaves the template naming its image while the
    older one serves. A retry of a commit between the two deploys."""
    serving = _git(repo, "rev-parse", "HEAD")
    this = _commit(repo, "packages/common/src/common/core.py")
    failed = _commit(repo, "packages/common/src/common/core.py")
    _serve(tmp_path / "stub", serving, template=f"{_REGISTRY}:{failed}")

    assert _run(repo, tmp_path / "stub", this)[:2] == (0, "true")


def test_reverting_a_deploy_whose_revision_did_not_start_deploys(repo: Path, tmp_path: Path):
    """The failed deploy left the jobs and the template on its image, which only a deploy moves
    back. A re-run of the serving commit's own run still skips."""
    serving = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "packages/common/src/common/core.py")
    _git(repo, "revert", "--no-edit", "HEAD")
    this = _git(repo, "rev-parse", "HEAD")
    _serve(tmp_path / "stub", serving)
    (tmp_path / "stub" / "latest_created").write_text("ai-00002\n")

    assert _run(repo, tmp_path / "stub", this)[:2] == (0, "true")
    assert _run(repo, tmp_path / "stub", serving)[:2] == (0, "false")


def test_a_serving_image_that_names_no_commit_deploys(repo: Path, tmp_path: Path):
    head = _git(repo, "rev-parse", "HEAD")
    _serve(tmp_path / "stub", None)

    assert _run(repo, tmp_path / "stub", head)[:2] == (0, "true")


def test_a_service_with_no_ready_revision_deploys(repo: Path, tmp_path: Path):
    head = _git(repo, "rev-parse", "HEAD")

    assert _run(repo, tmp_path / "stub", head)[:2] == (0, "true")


def test_a_serving_image_the_registry_does_not_give_fails(repo: Path, tmp_path: Path):
    """The run cannot tell which commit is newer, so it neither deploys nor passes."""
    head = _git(repo, "rev-parse", "HEAD")
    _serve(tmp_path / "stub", head)
    (tmp_path / "stub" / "registry" / _DIGEST).unlink()

    assert _run(repo, tmp_path / "stub", head)[:2] == (1, None)


def test_a_serving_commit_the_repository_lacks_fails(repo: Path, tmp_path: Path):
    head = _git(repo, "rev-parse", "HEAD")
    _serve(tmp_path / "stub", "ab" * 20)

    assert _run(repo, tmp_path / "stub", head)[:2] == (1, None)


def test_the_build_sets_the_label_before_a_later_run_reads_it():
    """The label the script reads is the one `build-deploy.yml` sets, and the registry login
    comes before the script."""
    workflow = yaml.safe_load((_SCRIPT.parents[1] / "workflows" / "build-deploy.yml").read_text())
    steps = workflow["jobs"]["deploy"]["steps"]
    uses = [step.get("uses", "").split("@")[0] for step in steps]
    decide = next(i for i, step in enumerate(steps) if step.get("id") == "order")
    label, _, value = steps[uses.index("docker/build-push-action")]["with"]["labels"].partition("=")

    assert f'.Labels["{label}"]' in _SCRIPT.read_text()
    assert value == "${{ github.sha }}"
    assert uses.index("docker/login-action") < decide

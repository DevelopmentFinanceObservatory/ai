"""The harness build a stage runs against: the Cloud Run revision serving its base URL.

The harness's `/healthz` names a package version and no commit, and Cloud Run's front
end answers `/healthz` itself, so the build is read from Cloud Run on
`dev-fin-observatory`, read-only. The revision serving the base URL (the one tagged
for a tagged URL such as `x1---`) and its image digest are the build; the digest is
what `decide.py` compares. `commit` is the service template's image tag where the
serving revision is the service's latest, and `None` otherwise, since the template
then names a later image.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

PROJECT = "dev-fin-observatory"

_HOST = re.compile(
    r"^(?:(?P<tag>[a-z0-9-]+)---)?(?P<service>[a-z][a-z0-9-]*?)-\d+\.(?P<region>[a-z0-9-]+)\.run\.app$"
)
_COMMIT = re.compile(r":(?P<commit>[0-9a-f]{40})$")


class BuildUnknownError(SystemExit):
    """The build serving a base URL cannot be established."""


@dataclass(frozen=True)
class Build:
    revision: str
    image_digest: str
    commit: str | None


def service_of(base_url: str) -> tuple[str, str, str | None]:
    """The Cloud Run service, region and traffic tag a base URL names.

    Raises:
        BuildUnknownError: For a host not of the form `[tag---]service-number.region.run.app`.
    """
    match = _HOST.match(urlparse(base_url).hostname or "")
    if match is None:
        raise BuildUnknownError(f"{base_url} names no Cloud Run service by number and region")
    return match["service"], match["region"], match["tag"]


def build_of(
    service: Mapping[str, Any], revisions: Mapping[str, Mapping[str, Any]], *, tag: str | None
) -> Build:
    """The build `service` serves under `tag`, or under its traffic where `tag` is
    `None`, with `revisions` holding each revision's description by name.

    Raises:
        BuildUnknownError: Where no single revision serves, or its image has no digest.
    """
    traffic = service.get("status", {}).get("traffic") or []
    if tag is not None:
        serving = [t["revisionName"] for t in traffic if t.get("tag") == tag]
    else:
        serving = [t["revisionName"] for t in traffic if (t.get("percent") or 0) > 0]
    if len(serving) != 1:
        raise BuildUnknownError(f"{len(serving)} revisions serve tag={tag}: {serving}")
    revision = serving[0]
    image = revisions[revision]["spec"]["containers"][0]["image"]
    if "@sha256:" not in image:
        raise BuildUnknownError(f"revision {revision} runs {image}, which names no digest")
    commit = None
    if service.get("status", {}).get("latestCreatedRevisionName") == revision:
        template = service["spec"]["template"]["spec"]["containers"][0]["image"]
        commit = match["commit"] if (match := _COMMIT.search(template)) else None
    return Build(revision=revision, image_digest=image.split("@", 1)[1], commit=commit)


def _gcloud(args: Sequence[str]) -> dict[str, Any]:
    done = subprocess.run(
        ["gcloud", *args, "--project", PROJECT, "--format=json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise BuildUnknownError(f"gcloud {' '.join(args[:3])} failed: {done.stderr.strip()[:300]}")
    return json.loads(done.stdout)


def deployed_build(
    base_url: str, *, gcloud: Callable[[Sequence[str]], dict[str, Any]] = _gcloud
) -> Build:
    """The build serving `base_url` now."""
    name, region, tag = service_of(base_url)
    service = gcloud(["run", "services", "describe", name, "--region", region])
    traffic = service.get("status", {}).get("traffic") or []
    names = {t["revisionName"] for t in traffic if t.get("revisionName")}
    revisions = {
        rev: gcloud(["run", "revisions", "describe", rev, "--region", region]) for rev in names
    }
    return build_of(service, revisions, tag=tag)

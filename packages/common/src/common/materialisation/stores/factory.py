"""Picks the `MaterialisationStore` a service's lifespan installs."""

from __future__ import annotations

import logging
import os

from common.materialisation.content_version import (
    ContentVersionDeriverUnregistered,
    get_content_version_deriver,
)
from common.materialisation.store import MaterialisationStore
from common.materialisation.stores.gcs import GcsMaterialisationStore
from common.materialisation.stores.holder import set_store, store_is_set
from common.materialisation.stores.memory import InMemoryMaterialisationStore

logger = logging.getLogger(__name__)


def build_store(
    *, bucket_name: str | None, verify_content_version_on_read: bool = False
) -> MaterialisationStore:
    """A GCS store when a bucket is named, else an in-memory one.

    The content-version deriver comes from its registry and not from the caller, so every service
    gets the same one. Raises `ContentVersionDeriverUnregistered` when the check is asked for and
    none is registered, since a skipped check is worse than a refused startup. Ceilings stay the GCS
    store's defaults, so services sharing a bucket cannot diverge on what it serves.

    Called at most once per process, so it is where a missing bucket on Cloud Run is warned about:
    frames minted there are invisible to every other instance.
    """
    if bucket_name is None:
        if os.environ.get("K_SERVICE"):
            logger.warning(
                "FRAME_STORE_BUCKET is unset on a Cloud Run instance "
                "(K_SERVICE=%s); falling back to an in-memory frame store "
                "that other instances can't see.",
                os.environ["K_SERVICE"],
            )
        return InMemoryMaterialisationStore()
    derive_content_version = None
    if verify_content_version_on_read:
        derive_content_version = get_content_version_deriver()
        if derive_content_version is None:
            raise ContentVersionDeriverUnregistered()
    return GcsMaterialisationStore(
        bucket_name=bucket_name,
        verify_content_version_on_read=verify_content_version_on_read,
        derive_content_version=derive_content_version,
    )


def install_store_if_unset(
    *, bucket_name: str | None, verify_content_version_on_read: bool = False
) -> MaterialisationStore | None:
    """Install a store unless one is installed, and return it, or `None` if an earlier call won.

    Each service's lifespan calls this. A second in-memory store would silently discard what was
    written through the first, fixture seeding included.
    """
    if store_is_set():
        return None
    store = build_store(
        bucket_name=bucket_name, verify_content_version_on_read=verify_content_version_on_read
    )
    set_store(store)
    return store

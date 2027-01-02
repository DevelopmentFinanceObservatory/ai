"""The completion gate: a run completes once each derived (`ops_`) result is published with its
replay recipe. A root (`spec_`) frame does not need one.

A fault the publisher calls final fails the run. One still retryable after the last try holds it
`pending` with its results, so a later turn resumes publication. An `OSError` the publisher raises
is retryable, any other exception final.
"""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from common.materialisation.frame_ref import FrameRef

from harness.pipeline.execution.classify import (
    MAX_RETRY_AFTER_SECONDS,
    ExecutorCode,
    Jitter,
    jittered_retry_delay,
)
from harness.pipeline.execution.ledger import (
    Complete,
    Fail,
    Hold,
    Publication,
    Published,
    RunLedger,
    RunRecord,
    record_change,
)
from harness.pipeline.execution.outcomes import RefusalKind

logger = logging.getLogger(__name__)

PUBLISH_ATTEMPTS = 2


@dataclass(frozen=True, kw_only=True)
class FramePublished:
    replay_key: str


@dataclass(frozen=True, kw_only=True)
class PublishFault:
    """The frame is not published. `retryable` says a later try may succeed, after `retry_after_s`
    when the fault names a wait.
    """

    code: str
    reason: str
    retryable: bool
    retry_after_s: float | None = None


class ResultPublisher(Protocol):
    def __call__(self, frame: FrameRef) -> Awaitable[FramePublished | PublishFault]: ...


async def publish_results(
    run: RunRecord,
    *,
    ledger: RunLedger,
    publisher: ResultPublisher | None,
    sleep: Callable[[float], Awaitable[None]],
    jitter: Jitter = random.uniform,
) -> RunRecord:
    """Publish what `run` still awaits, and return it as the ledger then has it. With no
    `publisher`, a run that awaits publication is returned as it stands.
    """
    awaiting = [r.frame for r in run.results if r.publication is Publication.REQUIRED]
    if awaiting and publisher is None:
        return run
    for result in awaiting:
        assert publisher is not None
        answer = await _publish(
            FrameRef(spec_id=result.spec_id, content_version=result.content_version),
            publisher=publisher,
            sleep=sleep,
            jitter=jitter,
        )
        if isinstance(answer, FramePublished):
            run = await record_change(ledger, run.run_id, Published(result, answer.replay_key))
            continue
        logger.warning(
            "completion: publishing %s/%s failed (%s): %s",
            result.spec_id,
            result.content_version,
            answer.code,
            answer.reason,
        )
        if not answer.retryable:
            return await record_change(ledger, run.run_id, Fail(answer.code, answer.reason))
        hold = Hold(answer.code, answer.reason, retry_after_s=_named_wait(answer.retry_after_s))
        return await record_change(ledger, run.run_id, hold)
    return await record_change(ledger, run.run_id, Complete())


async def published_answers(
    answers: Mapping[str, FrameRef],
    *,
    publisher: ResultPublisher | None,
    sleep: Callable[[float], Awaitable[None]],
    jitter: Jitter = random.uniform,
) -> dict[str, FrameRef]:
    """The frames of a stopped run's `answers` that may be shown: each retrieved frame, and each
    derived one `publisher` publishes. One it cannot publish is logged and left out.
    """
    shown: dict[str, FrameRef] = {}
    for step_id, frame in answers.items():
        if frame.spec_id.startswith("ops_"):
            if publisher is None:
                continue
            answer = await _publish(frame, publisher=publisher, sleep=sleep, jitter=jitter)
            if isinstance(answer, PublishFault):
                logger.warning(
                    "completion: publishing %s/%s of a stopped run failed (%s): %s",
                    frame.spec_id,
                    frame.content_version,
                    answer.code,
                    answer.reason,
                )
                continue
        shown[step_id] = frame
    return shown


async def _publish(
    frame: FrameRef,
    *,
    publisher: ResultPublisher,
    sleep: Callable[[float], Awaitable[None]],
    jitter: Jitter,
) -> FramePublished | PublishFault:
    answer = await _answer(frame, publisher=publisher)
    for attempt in range(PUBLISH_ATTEMPTS - 1):
        if isinstance(answer, FramePublished) or not answer.retryable:
            return answer
        await sleep(
            jittered_retry_delay({"retry_after_s": answer.retry_after_s}, attempt, jitter=jitter)
        )
        answer = await _answer(frame, publisher=publisher)
    return answer


def _named_wait(retry_after_s: float | None) -> float | None:
    if retry_after_s is None or not math.isfinite(retry_after_s) or retry_after_s < 0:
        return None
    return min(retry_after_s, MAX_RETRY_AFTER_SECONDS)


async def _answer(frame: FrameRef, *, publisher: ResultPublisher) -> FramePublished | PublishFault:
    try:
        return await publisher(frame)
    except OSError as exc:
        return PublishFault(
            code=RefusalKind.TRANSPORT_FAILED.value, reason=str(exc), retryable=True
        )
    except Exception as exc:
        logger.exception("completion: publishing %s raised", frame.spec_id)
        return PublishFault(
            code=ExecutorCode.PUBLICATION_ERROR.value,
            reason=f"{type(exc).__name__}: {exc}",
            retryable=False,
        )


def run_hand_back(run: RunRecord) -> dict[str, Any]:
    """`run`'s standing as the orchestrator reads it. The ledger's reasons stay out: they have
    platform text and exception messages.
    """
    hand_back: dict[str, Any] = {"run_id": run.run_id, "status": run.status.value}
    if run.pending is not None:
        hand_back["code"] = run.pending.code
        if run.pending.retry_after_s is not None:
            hand_back["retry_after_s"] = run.pending.retry_after_s
    if run.failure is not None:
        hand_back["code"] = run.failure.code
    return hand_back


def unrecorded_hand_back(run_id: str | None) -> dict[str, Any]:
    """The standing of a run whose progress the ledger could not record: `unfinished`, for the
    conversation's next turn to carry on. With no `run_id` nothing was run and nothing carries
    on: `not_started`.
    """
    if run_id is None:
        return {"status": "not_started", "code": ExecutorCode.RUN_NOT_STARTED.value}
    return {
        "run_id": run_id,
        "status": "unfinished",
        "code": ExecutorCode.LEDGER_UNAVAILABLE.value,
    }

import re
from collections.abc import Mapping

from harness.cards.plan_card.sentence_tables import FAILURE_CLASS, MAX_SENTENCE_CHARS
from harness.cards.plan_card.sentences import failure_sentence

# A code, tool or field name joined by an underscore, a dcid, or hexadecimal digits such as a trace
# id.
_MACHINE_TEXT = re.compile(r"[a-z0-9]_[a-z0-9]|dcid|[0-9a-f]{8,}", re.IGNORECASE)


def is_user_sentence(detail: object) -> bool:
    """Whether `detail` is one line with no full stop before its end, within the Activity log's
    length, naming no identifier.
    """
    return (
        isinstance(detail, str)
        and 0 < len(detail) <= MAX_SENTENCE_CHARS
        and "\n" not in detail
        and not re.search(r"\.\s", detail)
        and not _MACHINE_TEXT.search(detail)
    )


def classed_sentence(
    code: object, retry_mode: object = None, fix: Mapping[str, object] | None = None
) -> str:
    """`failure_sentence` for a classed `code`. An unclassed one fails here, where
    `failure_sentence` would answer the sentence that names no cause.
    """
    assert code in FAILURE_CLASS, f"{code!r} has no failure class"
    return failure_sentence(code, retry_mode, fix)

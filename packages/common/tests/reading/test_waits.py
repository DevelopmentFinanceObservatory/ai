import pytest
from common.reading.waits import wait_words


@pytest.mark.parametrize(
    ("seconds", "said"),
    [
        (0.0, "1 second"),
        (-3.0, "1 second"),
        (0.2, "1 second"),
        (1.0, "1 second"),
        (12.3457, "13 seconds"),
        (120.0, "120 seconds"),
        (121.0, "about 3 minutes"),
        (900.0, "about 15 minutes"),
        (7_140.0, "about 119 minutes"),
        (7_200.0, "about 2 hours"),
        (52_200.0, "about 15 hours"),
    ],
)
def test_a_wait_reads_in_the_largest_unit_that_keeps_it_short(seconds: float, said: str) -> None:
    """Whole seconds up to two minutes, then minutes, then hours, each rounded up."""
    assert wait_words(seconds) == said

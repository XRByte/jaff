# ABOUTME: Capture the "JAFF" logger's records in a test: the logger does not propagate,
# ABOUTME: so caplog's root handler alone misses them (always on the first network built)

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager

import pytest


@contextmanager
def jaff_records(caplog: pytest.LogCaptureFixture) -> Generator[list[logging.LogRecord]]:
    """Collect the "JAFF" logger's records while the block runs.

    Re-enables logging (the autouse ``_quiet`` fixture disables it) and attaches
    ``caplog``'s handler to the "JAFF" logger itself, which sets
    ``propagate = False``.

    Parameters
    ----------
    caplog : pytest.LogCaptureFixture
        The test's ``caplog`` fixture.

    Yields
    ------
    list of logging.LogRecord
        ``caplog.records``, filled as the block logs.
    """
    logger = logging.getLogger("JAFF")
    logging.disable(logging.NOTSET)
    logger.addHandler(caplog.handler)
    try:
        yield caplog.records
    finally:
        logger.removeHandler(caplog.handler)
        logging.disable(logging.CRITICAL)

"""Checking an answer before it is written to the cache.

A verifier on the read side asks "does this cached answer fit the new
question?". It cannot fix an entry whose answer was already wrong for the
question it was written for: that entry is wrong for every paraphrase it is
matched to. In our research on real traffic, 30-88% of failed reuses were
inherited that way, and a check at write time ("does this answer fit its own
question?") combined with the read threshold roughly doubled what could be
served at a strict risk target on long, free-form answers. On short FAQ-style
answers it gained little, and a strict check loses coverage, because every
entry it rejects is never served.

So this is opt-in, and the check is yours: `write_check(question, answer)`
returns True to cache the answer, False to skip it, None to cache it without
an opinion. It runs with your own model or rules; nothing is sent to
CacheVerifier.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

WriteCheck = Callable[[str, str], "bool | None"]
"""`write_check(question, answer)`: True or None to cache the answer, False
to skip it."""

_log = logging.getLogger("cacheverifier.integrations")


class WriteGate:
    """Runs `write_check` and then the write, inline or on one background
    thread. A check that raises never blocks caching: the answer is written
    as it would have been without the check, and the error is logged."""

    def __init__(self, check: WriteCheck, *, background: bool = False) -> None:
        self._check = check
        self._lock = threading.Lock()
        self.checked = 0
        """Answers the check ran on."""
        self.skipped = 0
        """Answers it kept out of the cache."""
        self.background = background
        self._executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="cacheverifier-write-check") if background else None
        )

    def allows(self, question: str, answer: str) -> bool:
        try:
            verdict = self._check(question, answer)
        except Exception as exc:  # noqa: BLE001 -- the check is caller code; never raise into the request path
            _log.warning("cacheverifier: write_check raised %r; caching the answer anyway", exc)
            return True
        with self._lock:
            self.checked += 1
            if verdict is False:
                self.skipped += 1
        return verdict is not False

    def write(self, question: str, answer: str, do_write: Callable[[], None]) -> Future[None] | None:
        """Checks, then calls `do_write` if allowed. In the background when
        the gate was built with `background=True`."""
        if self._executor is None:
            if self.allows(question, answer):
                do_write()
            return None
        return self._executor.submit(self._run, question, answer, do_write)

    def _run(self, question: str, answer: str, do_write: Callable[[], None]) -> None:
        if self.allows(question, answer):
            try:
                do_write()
            except Exception as exc:  # noqa: BLE001 -- off the request path, nowhere to raise to
                _log.warning("cacheverifier: cache write after write_check failed: %s", exc)

    def close(self) -> None:
        """Wait for queued checks and writes to finish."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)

"""At-least-once delivery of outbox events to one consumer."""

from __future__ import annotations

from collections.abc import Callable

from mnemebrain_core.provider.models import Caller, Event


class OutboxRelay:
    """Push events after ``position`` to ``deliver``, in order.

    The position advances only after ``deliver`` returns, so a failure means
    the same event is delivered again on the next run (at least once). The
    consumer persists ``position`` and passes it back when it restarts.
    """

    def __init__(
        self,
        provider: object,
        caller: Caller,
        deliver: Callable[[Event], None],
        position: int = 0,
        batch: int = 500,
    ) -> None:
        self._provider = provider
        self._caller = caller
        self._deliver = deliver
        self.position = position
        self._batch = batch

    def run_once(self) -> int:
        """Deliver every pending event; return how many were acknowledged."""
        delivered = 0
        while True:
            events = self._provider.read_events(  # type: ignore[attr-defined]
                self._caller, self.position, self._batch
            )
            if not events:
                return delivered
            for event in events:
                self._deliver(event)
                self.position = event.position
                delivered += 1

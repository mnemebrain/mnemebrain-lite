"""BeliefProvider: keyed, scoped, versioned, auditable beliefs for Veyract.

Every public method takes the authenticated ``Caller`` first and checks the
scope before touching the store, so an out-of-scope request is refused the
same way whether or not anything exists there.
"""

from __future__ import annotations

from datetime import datetime, timezone

from mnemebrain_core.models import BeliefType
from mnemebrain_core.provider.models import (
    BeliefRecord,
    Caller,
    Claim,
    ScopeForbidden,
)
from mnemebrain_core.provider.store import ProviderStore, belief_pk


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _check_scope(caller: Caller, scope_id: str) -> None:
    if scope_id not in caller.scopes:
        raise ScopeForbidden()


def _record(row: dict) -> BeliefRecord:
    return BeliefRecord.model_validate(row)


class BeliefProvider:
    """Versioned belief provider over an embedded Kùzu database."""

    def __init__(self, db_path: str) -> None:
        self._store = ProviderStore(db_path)

    # -- step 1: identity ------------------------------------------------
    def ensure_belief(
        self,
        caller: Caller,
        scope_id: str,
        belief_key: str,
        claim: Claim,
        belief_type: BeliefType = BeliefType.FACT,
    ) -> BeliefRecord:
        """Create the keyed belief, or return it if it exists with the same claim."""
        _check_scope(caller, scope_id)
        pk = belief_pk(scope_id, belief_key)
        with self._store.transaction():
            row = self._store.get_belief_row(pk)
            if row is not None:
                existing = _record(row)
                if existing.claim != claim or existing.belief_type != belief_type:
                    raise ValueError(
                        f"belief key {belief_key!r} already holds a different claim"
                    )
                return existing
            data = {
                "scope_id": scope_id,
                "belief_key": belief_key,
                "claim": claim.model_dump(mode="json"),
                "belief_type": belief_type.value,
                "created_at": _now().isoformat(),
            }
            self._store.create_belief_row(pk, scope_id, belief_key, data)
            return _record({**data, "head_version": 0})

    def get_belief(
        self, caller: Caller, scope_id: str, belief_key: str
    ) -> BeliefRecord | None:
        """Return the belief, or None when it does not exist (None is not ``neither``)."""
        _check_scope(caller, scope_id)
        row = self._store.get_belief_row(belief_pk(scope_id, belief_key))
        return None if row is None else _record(row)

    def list_beliefs(self, caller: Caller, scope_id: str) -> list[BeliefRecord]:
        _check_scope(caller, scope_id)
        return [_record(r) for r in self._store.list_belief_rows(scope_id)]

    def search(self, caller: Caller, scope_id: str, text: str) -> list[BeliefRecord]:
        """Discovery only: case-insensitive match on the claim text, inside one scope."""
        _check_scope(caller, scope_id)
        needle = text.lower()
        return [
            b
            for b in self.list_beliefs(caller, scope_id)
            if needle in b.claim.text().lower()
        ]

    def close(self) -> None:
        self._store.close()

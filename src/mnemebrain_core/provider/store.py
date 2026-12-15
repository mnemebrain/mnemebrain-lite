"""Kùzu storage for the belief provider. Every Kùzu call lives in this module.

See docs/decisions/0001-kuzu-durability.md: a failing statement ends the
transaction itself, so ``transaction()`` treats any error as "nothing committed".
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import kuzu

from mnemebrain_core.provider.models import KEY_SEPARATOR

SCHEMA = (
    "CREATE NODE TABLE IF NOT EXISTS PBelief("
    "pk STRING, scope_id STRING, belief_key STRING, data STRING, "
    "head_version INT64, PRIMARY KEY(pk))",
    "CREATE NODE TABLE IF NOT EXISTS PBeliefVersion("
    "pk STRING, belief_pk STRING, version INT64, data STRING, digest STRING, "
    "PRIMARY KEY(pk))",
    "CREATE NODE TABLE IF NOT EXISTS PEvidence("
    "pk STRING, evidence_id STRING, belief_pk STRING, revision INT64, data STRING, "
    "PRIMARY KEY(pk))",
    "CREATE NODE TABLE IF NOT EXISTS PIntake("
    "pk STRING, payload_digest STRING, evidence_id STRING, result STRING, "
    "PRIMARY KEY(pk))",
    "CREATE NODE TABLE IF NOT EXISTS POutbox("
    "position INT64, event_id STRING, data STRING, PRIMARY KEY(position))",
    "CREATE NODE TABLE IF NOT EXISTS PPin("
    "pk STRING, run_id STRING, belief_pk STRING, from_version INT64, PRIMARY KEY(pk))",
)


def belief_pk(scope_id: str, belief_key: str) -> str:
    if KEY_SEPARATOR in scope_id or KEY_SEPARATOR in belief_key:
        raise ValueError("scope_id and belief_key may not contain the unit separator")
    if not scope_id or not belief_key:
        raise ValueError("scope_id and belief_key must be non-empty")
    return f"{scope_id}{KEY_SEPARATOR}{belief_key}"


class ProviderStore:
    """One embedded database, one connection, writes serialized by a lock."""

    def __init__(self, db_path: str) -> None:
        self._db = kuzu.Database(db_path)
        self._conn = kuzu.Connection(self._db)
        self._lock = threading.RLock()
        self._depth = 0
        for stmt in SCHEMA:
            self._conn.execute(stmt)

    # -- low level -------------------------------------------------------
    def q(
        self, statement: str, params: dict[str, Any] | None = None
    ) -> list[list[Any]]:
        with self._lock:
            res = self._conn.execute(statement, params or {})
            assert isinstance(res, kuzu.QueryResult)
            rows: list[list[Any]] = []
            while res.has_next():
                rows.append(cast(list[Any], res.get_next()))
            return rows

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Run the block in one write transaction. Nested use joins the outer one."""
        with self._lock:
            if self._depth:
                self._depth += 1
                try:
                    yield
                finally:
                    self._depth -= 1
                return
            self._conn.execute("BEGIN TRANSACTION")
            self._depth = 1
            try:
                yield
            except BaseException:
                self._depth = 0
                try:
                    self._conn.execute("ROLLBACK")
                except RuntimeError as exc:  # Kùzu already ended it (decision 0001)
                    if "No active transaction" not in str(exc):
                        raise
                raise
            self._depth = 0
            self._conn.execute("COMMIT")

    # -- beliefs ---------------------------------------------------------
    def get_belief_row(self, pk: str) -> dict[str, Any] | None:
        rows = self.q(
            "MATCH (b:PBelief {pk: $pk}) RETURN b.data, b.head_version", {"pk": pk}
        )
        if not rows:
            return None
        data = json.loads(rows[0][0])
        data["head_version"] = rows[0][1]
        return cast(dict[str, Any], data)

    def create_belief_row(
        self, pk: str, scope_id: str, key: str, data: dict[str, Any]
    ) -> None:
        self.q(
            "CREATE (:PBelief {pk: $pk, scope_id: $s, belief_key: $k, data: $d, head_version: 0})",
            {"pk": pk, "s": scope_id, "k": key, "d": json.dumps(data, sort_keys=True)},
        )

    def set_head(self, pk: str, version: int) -> None:
        self.q(
            "MATCH (b:PBelief {pk: $pk}) SET b.head_version = $v",
            {"pk": pk, "v": version},
        )

    def list_belief_rows(self, scope_id: str) -> list[dict[str, Any]]:
        rows = self.q(
            "MATCH (b:PBelief) WHERE b.scope_id = $s RETURN b.data, b.head_version "
            "ORDER BY b.belief_key",
            {"s": scope_id},
        )
        out = []
        for data, head in rows:
            d = json.loads(data)
            d["head_version"] = head
            out.append(d)
        return out

    def all_belief_pks(self) -> list[str]:
        return [r[0] for r in self.q("MATCH (b:PBelief) RETURN b.pk ORDER BY b.pk")]

    def insert_belief_row_for_test(self, scope_id: str, key: str) -> None:
        """Insert without any application check (used to prove store-level uniqueness)."""
        self.create_belief_row(belief_pk(scope_id, key), scope_id, key, {})

    def close(self) -> None:
        with self._lock:
            self._conn.close()
            self._db.close()

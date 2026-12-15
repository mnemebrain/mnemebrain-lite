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
    "position INT64, event_id STRING, scope_id STRING, data STRING, PRIMARY KEY(position))",
    "CREATE NODE TABLE IF NOT EXISTS PPin("
    "pk STRING, run_id STRING, belief_pk STRING, from_version INT64, PRIMARY KEY(pk))",
)


def _quote(path: str) -> str:
    if "'" in path:
        raise ValueError("paths with a single quote are not supported")
    return path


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

    # -- versions --------------------------------------------------------
    def insert_version_row(
        self, pk: str, version: int, data: dict[str, Any], dig: str
    ) -> None:
        self.q(
            "CREATE (:PBeliefVersion {pk: $pk, belief_pk: $b, version: $v, data: $d, digest: $g})",
            {
                "pk": f"{pk}#{version}",
                "b": pk,
                "v": version,
                "d": json.dumps(data),
                "g": dig,
            },
        )

    def get_version_row(self, pk: str, version: int) -> dict[str, Any] | None:
        rows = self.q(
            "MATCH (v:PBeliefVersion {pk: $pk}) RETURN v.data, v.digest",
            {"pk": f"{pk}#{version}"},
        )
        if not rows:
            return None
        data = json.loads(rows[0][0])
        data["digest"] = rows[0][1]
        return cast(dict[str, Any], data)

    def version_numbers(self, pk: str) -> list[int]:
        rows = self.q(
            "MATCH (v:PBeliefVersion) WHERE v.belief_pk = $b RETURN v.version ORDER BY v.version",
            {"b": pk},
        )
        return [int(r[0]) for r in rows]

    def delete_version_row(self, pk: str, version: int) -> None:
        self.q("MATCH (v:PBeliefVersion {pk: $pk}) DELETE v", {"pk": f"{pk}#{version}"})

    # -- evidence --------------------------------------------------------
    def insert_evidence_row(
        self, pk: str, evidence_id: str, revision: int, data: dict[str, Any]
    ) -> None:
        self.q(
            "CREATE (:PEvidence {pk: $pk, evidence_id: $e, belief_pk: $b, revision: $r, data: $d})",
            {
                "pk": f"{evidence_id}#{revision}",
                "e": evidence_id,
                "b": pk,
                "r": revision,
                "d": json.dumps(data),
            },
        )

    def get_evidence_row(
        self, evidence_id: str, revision: int
    ) -> dict[str, Any] | None:
        rows = self.q(
            "MATCH (e:PEvidence {pk: $pk}) RETURN e.data",
            {"pk": f"{evidence_id}#{revision}"},
        )
        return None if not rows else cast(dict[str, Any], json.loads(rows[0][0]))

    def evidence_rows_for(self, pk: str) -> list[dict[str, Any]]:
        rows = self.q(
            "MATCH (e:PEvidence) WHERE e.belief_pk = $b RETURN e.data "
            "ORDER BY e.evidence_id, e.revision",
            {"b": pk},
        )
        return [cast(dict[str, Any], json.loads(r[0])) for r in rows]

    # -- intake ----------------------------------------------------------
    def get_intake_row(self, scope_id: str, external_id: str) -> dict[str, Any] | None:
        rows = self.q(
            "MATCH (i:PIntake {pk: $pk}) RETURN i.payload_digest, i.evidence_id, i.result",
            {"pk": belief_pk(scope_id, external_id)},
        )
        if not rows:
            return None
        return {
            "payload_digest": rows[0][0],
            "evidence_id": rows[0][1],
            **json.loads(rows[0][2]),
        }

    def insert_intake_row(
        self,
        scope_id: str,
        external_id: str,
        payload_digest: str,
        evidence_id: str,
        result: dict[str, Any],
    ) -> None:
        self.q(
            "CREATE (:PIntake {pk: $pk, payload_digest: $d, evidence_id: $e, result: $r})",
            {
                "pk": belief_pk(scope_id, external_id),
                "d": payload_digest,
                "e": evidence_id,
                "r": json.dumps(result),
            },
        )

    # -- outbox ----------------------------------------------------------
    def append_event(self, data: dict[str, Any]) -> int:
        rows = self.q("MATCH (o:POutbox) RETURN max(o.position)")
        position = int(rows[0][0] or 0) + 1
        self.q(
            "CREATE (:POutbox {position: $p, event_id: $e, scope_id: $s, data: $d})",
            {
                "s": data["scope_id"],
                "p": position,
                "e": data["event_id"],
                "d": json.dumps({**data, "position": position}),
            },
        )
        return position

    def events_after(
        self, position: int, limit: int, scopes: frozenset[str]
    ) -> list[dict[str, Any]]:
        rows = self.q(
            "MATCH (o:POutbox) WHERE o.position > $p AND list_contains($scopes, o.scope_id) "
            "RETURN o.data ORDER BY o.position LIMIT $n",
            {"p": position, "n": limit, "scopes": sorted(scopes)},
        )
        return [cast(dict[str, Any], json.loads(r[0])) for r in rows]

    def max_position(self, scopes: frozenset[str] | None = None) -> int:
        if scopes is None:
            rows = self.q("MATCH (o:POutbox) RETURN max(o.position)")
        else:
            rows = self.q(
                "MATCH (o:POutbox) WHERE list_contains($scopes, o.scope_id) "
                "RETURN max(o.position)",
                {"scopes": sorted(scopes)},
            )
        return int(rows[0][0] or 0)

    # -- retention pins --------------------------------------------------
    def insert_pin(self, run_id: str, pk: str, from_version: int) -> None:
        self.q(
            "MERGE (p:PPin {pk: $pk}) SET p.run_id = $r, p.belief_pk = $b, p.from_version = $v",
            {
                "pk": f"{run_id}{KEY_SEPARATOR}{pk}",
                "r": run_id,
                "b": pk,
                "v": from_version,
            },
        )

    def delete_pins(self, run_id: str, scopes: frozenset[str]) -> None:
        rows = self.q(
            "MATCH (p:PPin) WHERE p.run_id = $r RETURN p.pk, p.belief_pk", {"r": run_id}
        )
        for pin_pk, bpk in rows:
            if bpk.split(KEY_SEPARATOR, 1)[0] in scopes:
                self.q("MATCH (p:PPin {pk: $pk}) DELETE p", {"pk": pin_pk})

    def min_pinned_version(self, pk: str) -> int | None:
        rows = self.q(
            "MATCH (p:PPin) WHERE p.belief_pk = $b RETURN min(p.from_version)",
            {"b": pk},
        )
        return None if not rows or rows[0][0] is None else int(rows[0][0])

    # -- legacy and backup -----------------------------------------------
    def legacy_rows(self) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
        try:
            beliefs = self.q("MATCH (b:Belief) RETURN b.id, b.data ORDER BY b.id")
        except RuntimeError:
            return []  # no legacy tables in this database
        out = []
        for bid, data in beliefs:
            evs = self.q(
                "MATCH (b:Belief {id: $id})-[:HAS_EVIDENCE]->(e:EvidenceNode) RETURN e.data "
                "ORDER BY e.id",
                {"id": bid},
            )
            out.append((json.loads(data), [json.loads(e[0]) for e in evs]))
        return out

    def export_to(self, directory: str) -> None:
        with self._lock:
            self._conn.execute(f"EXPORT DATABASE '{_quote(directory)}'")

    @staticmethod
    def import_from(directory: str, db_path: str) -> None:
        db = kuzu.Database(db_path)
        conn = kuzu.Connection(db)
        conn.execute(f"IMPORT DATABASE '{_quote(directory)}'")
        conn.close()
        db.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
            self._db.close()

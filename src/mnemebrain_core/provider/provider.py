"""BeliefProvider: keyed, scoped, versioned, auditable beliefs for Veyract.

Every public method that touches a scope takes the authenticated ``Caller``
first and checks the scope before touching the store, so an out-of-scope
request is refused the same way whether or not anything exists there.

Every mutation that can change a value writes, in one transaction: the
evidence revision (if any), the next ``BeliefVersion``, the head update and
one outbox event.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

from mnemebrain_core.models import BeliefType, Polarity
from mnemebrain_core.provider import calc
from mnemebrain_core.provider.canonical import digest
from mnemebrain_core.provider.models import (
    SnapshotIntegrityError,
    RESERVED_PREFIXES,
    NotAuthorized,
    BeliefRetracted,
    EvaluationContext,
    LedgerVerificationError,
    LedgerVerifier,
    OperationApprovalNotEvidence,
    QualificationPolicy,
    QualifiedResult,
    BeliefRecord,
    BeliefVersion,
    Caller,
    CallerClass,
    Claim,
    Event,
    EvidenceIntake,
    EvidenceRecord,
    EvidenceRef,
    IntakeConflict,
    Lifecycle,
    ProvenanceLevel,
    ScopeForbidden,
    SyncStatus,
    VersionNotFound,
    VersionUnavailable,
)
from mnemebrain_core.provider.store import ProviderStore, belief_pk

Clock = Callable[[], datetime]
LEGACY_SCOPE = "legacy"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _check_scope(caller: Caller, scope_id: str) -> None:
    if scope_id not in caller.scopes:
        raise ScopeForbidden()


def _record(row: dict[str, Any]) -> BeliefRecord:
    return BeliefRecord.model_validate(row)


def _assign_provenance(
    caller: Caller,
    scope_id: str,
    belief_key: str,
    intake: EvidenceIntake,
    verifier: LedgerVerifier | None,
) -> ProvenanceLevel:
    """Provenance from the authenticated caller class; the payload never sets it (I02, R02, R13)."""
    if intake.approval_kind == "operation_approval":
        raise OperationApprovalNotEvidence(
            "an operation approval is not evidence for a claim"
        )
    cls = caller.caller_class
    if cls == CallerClass.HUMAN_APPROVAL:
        if intake.approval_kind != "claim_confirmation":
            raise OperationApprovalNotEvidence(
                "human evidence must be a confirmation of this claim"
            )
        return ProvenanceLevel.HUMAN_CONFIRMED
    if cls == CallerClass.VEYRACT_KERNEL and intake.ledger_event_ref is not None:
        if intake.approval_kind is not None:
            raise LedgerVerificationError("a ledger event is not an approval")
        if verifier is None or not verifier.verify(
            intake.ledger_event_ref,
            scope_id,
            intake.artifact_digest,
            belief_key,
            intake.polarity.value,
        ):
            raise LedgerVerificationError(
                "ledger event unknown, uncommitted or mismatched"
            )
        return ProvenanceLevel.LEDGER_VERIFIED
    return {
        CallerClass.AGENT: ProvenanceLevel.AGENT_ASSERTED,
        CallerClass.EXTERNAL_OBSERVER: ProvenanceLevel.EXTERNAL_OBSERVED,
        CallerClass.VEYRACT_OBSERVE: ProvenanceLevel.EXTERNAL_OBSERVED,
        CallerClass.VEYRACT_KERNEL: ProvenanceLevel.EXTERNAL_OBSERVED,
        CallerClass.MIGRATION: ProvenanceLevel.UNVERIFIED,
        CallerClass.CONSOLIDATION: ProvenanceLevel.AGENT_ASSERTED,
    }.get(cls) or _refuse_class()


def _refuse_class() -> ProvenanceLevel:
    raise ScopeForbidden()


def _ref(record: EvidenceRecord) -> EvidenceRef:
    """Pointer to a revision plus a digest of its full content (R04)."""
    return EvidenceRef(
        evidence_id=record.evidence_id,
        revision=record.revision,
        digest=digest("evidence-revision", record.model_dump(mode="json")),
    )


def _refs(records: list[EvidenceRecord]) -> list[EvidenceRef]:
    return [_ref(r) for r in records]


# Authority (second review, finding 11). Trusted evidence can only be withdrawn
# by the class that can create it; other evidence by its producer or an operator.
_TRUSTED_WITHDRAWERS = {
    ProvenanceLevel.LEDGER_VERIFIED: CallerClass.VEYRACT_KERNEL,
    ProvenanceLevel.HUMAN_CONFIRMED: CallerClass.HUMAN_APPROVAL,
}
_LIFECYCLE_AUTHORITIES = {
    CallerClass.HUMAN_APPROVAL,
    CallerClass.OPERATOR,
    CallerClass.VEYRACT_KERNEL,
}


def _check_may_withdraw(caller: Caller, record: EvidenceRecord) -> None:
    owner = _TRUSTED_WITHDRAWERS.get(record.provenance_level)
    if owner is not None:
        allowed = caller.caller_class == owner
    else:
        allowed = (
            caller.caller_class == CallerClass.OPERATOR
            or caller.caller_id == record.caller_id
        )
    if not allowed:
        raise NotAuthorized("not authorized to withdraw this evidence")


def _check_may_change_lifecycle(caller: Caller, belief: BeliefRecord) -> None:
    if caller.caller_class in _LIFECYCLE_AUTHORITIES:
        return
    if belief.created_by is not None and belief.created_by == caller.caller_id:
        return
    raise NotAuthorized("not authorized to retract or reinstate this belief")


def _reserved_owner(belief_key: str) -> CallerClass | None:
    lowered = belief_key.lower()
    return next(
        (c for pre, c in RESERVED_PREFIXES.items() if lowered.startswith(pre)), None
    )


def _check_reserved_mutation(caller: Caller, belief_key: str) -> None:
    """Evidence on a reserved belief is written only by the class that owns its namespace."""
    owner = _reserved_owner(belief_key)
    if owner is not None and caller.caller_class != owner:
        raise NotAuthorized(
            f"evidence on these beliefs is written only by {owner.value}"
        )


def _check_key_namespace(caller: Caller, belief_key: str) -> None:
    lowered = belief_key.lower()
    owner = next(
        (c for pre, c in RESERVED_PREFIXES.items() if lowered.startswith(pre)), None
    )
    if owner is not None and caller.caller_class != owner:
        raise NotAuthorized(f"keys with this prefix are reserved for {owner.value}")
    if owner is None and caller.caller_class == CallerClass.CONSOLIDATION:
        raise NotAuthorized("the consolidation class writes only semantic: keys")


def _verify_commitments(version: BeliefVersion, records: list[EvidenceRecord]) -> None:
    """Every evidence revision must still match the digest its version committed to."""
    for ref, rec in zip(version.evidence, records, strict=True):
        if ref.digest is not None and ref.digest != _ref(rec).digest:
            raise SnapshotIntegrityError(
                f"evidence {ref.evidence_id}#{ref.revision} does not match its committed digest"
            )


def _partition(
    records: list[EvidenceRecord],
    policy: QualificationPolicy,
    context: EvaluationContext,
) -> tuple[list[EvidenceRecord], list[EvidenceRecord]]:
    """Split evidence into what the policy counts and what it excludes."""
    included: list[EvidenceRecord] = []
    excluded: list[EvidenceRecord] = []
    for rec in records:
        own_support = (
            context.run_id is not None
            and rec.producer_run_id == context.run_id
            and rec.polarity == Polarity.SUPPORTS
        )
        ok = rec.provenance_level in policy.accepted_levels and not own_support
        (included if ok else excluded).append(rec)
    return included, excluded


class BeliefProvider:  # pylint: disable=too-many-public-methods  # the provider API facade
    """Versioned belief provider over an embedded Kùzu database."""

    def __init__(
        self,
        db_path: str,
        *,
        clock: Clock = _utc_now,
        ledger_verifier: LedgerVerifier | None = None,
    ) -> None:
        self._store = ProviderStore(db_path)
        self._clock = clock
        self._ledger = ledger_verifier

    # ------------------------------------------------------------------
    # step 1: identity
    # ------------------------------------------------------------------
    def ensure_belief(
        self,
        caller: Caller,
        scope_id: str,
        belief_key: str,
        claim: Claim,
        belief_type: BeliefType = BeliefType.FACT,
    ) -> BeliefRecord:
        """Create the keyed belief at version 0, or return it if it exists with the same claim."""
        _check_scope(caller, scope_id)
        _check_key_namespace(caller, belief_key)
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
            now = self._clock()
            data = {
                "scope_id": scope_id,
                "belief_key": belief_key,
                "claim": claim.model_dump(mode="json"),
                "belief_type": belief_type.value,
                "created_at": now.isoformat(),
                "created_by": caller.caller_id,
            }
            self._store.create_belief_row(pk, scope_id, belief_key, data)
            self._write_version(
                pk,
                scope_id,
                belief_key,
                belief_type,
                [],
                "created",
                now,
                0,
                actor=caller,
            )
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

    # ------------------------------------------------------------------
    # step 2: versions
    # ------------------------------------------------------------------
    def _require(self, scope_id: str, belief_key: str) -> tuple[str, BeliefRecord]:
        pk = belief_pk(scope_id, belief_key)
        row = self._store.get_belief_row(pk)
        if row is None:
            raise LookupError("belief not found")
        return pk, _record(row)

    def _version(self, pk: str, version: int) -> BeliefVersion:
        row = self._store.get_version_row(pk, version)
        if row is None:
            belief = self._store.get_belief_row(pk)
            if belief is not None and 0 <= version < belief["head_version"]:
                raise VersionUnavailable(f"version {version} was removed by retention")
            raise VersionNotFound(f"version {version} not found")
        return BeliefVersion.model_validate(row)

    def _evidence(self, refs: list[EvidenceRef]) -> list[EvidenceRecord]:
        out = []
        for r in refs:
            row = self._store.get_evidence_row(r.evidence_id, r.revision)
            if row is None:
                raise LookupError(f"evidence {r.evidence_id}#{r.revision} missing")
            out.append(EvidenceRecord.model_validate(row))
        return out

    def _write_version(
        self,
        pk: str,
        scope_id: str,
        belief_key: str,
        belief_type: BeliefType,
        refs: list[EvidenceRef],
        cause: str,
        as_of: datetime,
        version: int,
        **meta: Any,
    ) -> BeliefVersion:
        """Compute and commit the next version (caller holds the transaction).

        Evidence rows written earlier in the same transaction are visible here.
        ``meta``: ``lifecycle`` (default active), ``note``, ``actor`` (the Caller,
        None for system jobs) and ``reason_code``.
        """
        actor: Caller | None = meta.get("actor")
        params = calc.current_parameters(belief_type)
        value, confidence = calc.compute(self._evidence(refs), params, as_of)
        draft = BeliefVersion(
            scope_id=scope_id,
            belief_key=belief_key,
            version=version,
            cause=cause,
            value=value,
            confidence=confidence,
            lifecycle=meta.get("lifecycle", Lifecycle.ACTIVE),
            evidence=refs,
            as_of=as_of,
            calculation=params,
            note=meta.get("note"),
            actor_id=actor.caller_id if actor else None,
            actor_class=actor.caller_class.value if actor else None,
            reason_code=meta.get("reason_code"),
            digest="",
        )
        return self._commit_version(pk, draft)

    def _commit_version(self, pk: str, draft: BeliefVersion) -> BeliefVersion:
        """Insert the version, move the head and append its event (one transaction)."""
        body = draft.model_dump(mode="json", exclude={"digest"})
        dig = digest("belief-version", body)
        self._store.insert_version_row(pk, draft.version, body, dig)
        self._store.set_head(pk, draft.version)
        event_type = {
            "retracted": "belief.retracted",
            "reinstated": "belief.reinstated",
        }.get(draft.cause, "belief.revised")
        self._store.append_event(
            {
                "event_id": str(
                    uuid5(NAMESPACE_URL, f"mnemebrain:{pk}#{draft.version}")
                ),
                "type": event_type,
                "scope_id": draft.scope_id,
                "belief_key": draft.belief_key,
                "version": draft.version,
                "snapshot_digest": dig,
            }
        )
        return draft.model_copy(update={"digest": dig})

    def get_version(
        self, caller: Caller, scope_id: str, belief_key: str, version: int
    ) -> BeliefVersion:
        """Read a stored version exactly as written (values never change at read time)."""
        _check_scope(caller, scope_id)
        return self._version(belief_pk(scope_id, belief_key), version)

    def head(self, caller: Caller, scope_id: str, belief_key: str) -> BeliefVersion:
        _check_scope(caller, scope_id)
        pk, rec = self._require(scope_id, belief_key)
        return self._version(pk, rec.head_version)

    def verify_version(
        self, caller: Caller, scope_id: str, belief_key: str, version: int
    ) -> bool:
        """Recompute a version from its immutable inputs and check value and digest."""
        v = self.get_version(caller, scope_id, belief_key, version)
        records = self._evidence(v.evidence)
        try:
            _verify_commitments(v, records)
        except SnapshotIntegrityError:
            return False
        value, confidence = calc.compute(records, v.calculation, v.as_of)
        body = v.model_dump(mode="json", exclude={"digest"})
        return (
            value == v.value
            and confidence == v.confidence
            and digest("belief-version", body) == v.digest
        )

    def add_evidence(
        self, caller: Caller, scope_id: str, belief_key: str, intake: EvidenceIntake
    ) -> BeliefVersion:
        """Record evidence and the revision it causes, atomically and idempotently.

        ``external_id`` is unique per scope. A retry with the same payload returns
        the version the first submission committed; another payload is a conflict.
        """
        _check_scope(caller, scope_id)
        _check_reserved_mutation(caller, belief_key)
        level = _assign_provenance(caller, scope_id, belief_key, intake, self._ledger)
        payload_digest = digest("payload", intake.model_dump(mode="json"))
        with self._store.transaction():
            pk, rec = self._require(scope_id, belief_key)
            seen = self._store.get_intake_row(scope_id, intake.external_id)
            if seen is not None:
                if (
                    seen["payload_digest"] != payload_digest
                    or seen["belief_key"] != belief_key
                    or seen.get("caller_id") != caller.caller_id
                    or seen.get("run_id") != caller.run_id
                    or seen.get("provenance_level") != level.value
                ):
                    raise IntakeConflict(
                        "external_id already used by another producer or payload"
                    )
                if "receipt" in seen:
                    return BeliefVersion.model_validate(seen["receipt"])
                return self._version(pk, seen["version"])
            head = self._version(pk, rec.head_version)
            if head.lifecycle == Lifecycle.RETRACTED:
                raise BeliefRetracted("belief is retracted")
            now = self._clock()
            record = EvidenceRecord(
                evidence_id=str(uuid4()),
                revision=1,
                scope_id=scope_id,
                belief_key=belief_key,
                external_id=intake.external_id,
                payload_digest=payload_digest,
                source_ref=intake.source_ref,
                content=intake.content,
                polarity=intake.polarity,
                weight=intake.weight,
                reliability=intake.reliability,
                recorded_at=now,
                time_validity=intake.time_validity,
                provenance_level=level,
                caller_id=caller.caller_id,
                producer_run_id=caller.run_id,
                ledger_event_ref=intake.ledger_event_ref,
                artifact_digest=intake.artifact_digest,
            )
            self._store.insert_evidence_row(
                pk, record.evidence_id, 1, record.model_dump(mode="json")
            )
            refs = [*head.evidence, _ref(record)]
            version = self._write_version(
                pk,
                scope_id,
                belief_key,
                rec.belief_type,
                refs,
                "evidence_added",
                now,
                head.version + 1,
                actor=caller,
            )
            # The receipt keeps the committed result, so a retry after retention
            # pruned that version still gets it back (second review, finding 17).
            self._store.insert_intake_row(
                scope_id,
                intake.external_id,
                payload_digest,
                record.evidence_id,
                {
                    "belief_key": belief_key,
                    "version": version.version,
                    "caller_id": caller.caller_id,
                    "run_id": caller.run_id,
                    "provenance_level": level.value,
                    "receipt": version.model_dump(mode="json"),
                },
            )
            return version

    def withdraw_evidence(
        self,
        caller: Caller,
        scope_id: str,
        belief_key: str,
        evidence_id: str,
        reason: str,
    ) -> BeliefVersion:
        """Withdraw evidence by writing a new, withdrawn revision of it."""
        _check_scope(caller, scope_id)
        _check_reserved_mutation(caller, belief_key)
        with self._store.transaction():
            pk, rec = self._require(scope_id, belief_key)
            head = self._version(pk, rec.head_version)
            if head.lifecycle == Lifecycle.RETRACTED:
                raise BeliefRetracted("belief is retracted")
            current = next(
                (r for r in head.evidence if r.evidence_id == str(evidence_id)), None
            )
            if current is None:
                raise LookupError("evidence not found on this belief")
            old = self._evidence([current])[0]
            _check_may_withdraw(caller, old)
            if old.withdrawn:
                return head
            now = self._clock()
            new = old.model_copy(
                update={
                    "revision": old.revision + 1,
                    "withdrawn": True,
                    "withdrawal_reason": reason,
                }
            )
            self._store.insert_evidence_row(
                pk, new.evidence_id, new.revision, new.model_dump(mode="json")
            )
            refs = [
                _ref(new) if r.evidence_id == new.evidence_id else r
                for r in head.evidence
            ]
            return self._write_version(
                pk,
                scope_id,
                belief_key,
                rec.belief_type,
                refs,
                "evidence_withdrawn",
                now,
                head.version + 1,
                actor=caller,
            )

    def retract_belief(
        self,
        caller: Caller,
        scope_id: str,
        belief_key: str,
        reason: str,
        reason_code: str | None = None,
    ) -> BeliefVersion:
        """Retract the belief as a new version; history is never deleted (N13).

        Retraction is a lifecycle state, not the value ``false``: the version
        keeps the value its evidence gives and emits ``belief.retracted``.
        """
        _check_scope(caller, scope_id)
        with self._store.transaction():
            pk, rec = self._require(scope_id, belief_key)
            _check_may_change_lifecycle(caller, rec)
            head = self._version(pk, rec.head_version)
            if head.lifecycle == Lifecycle.RETRACTED:
                return head
            return self._write_version(
                pk,
                scope_id,
                belief_key,
                rec.belief_type,
                head.evidence,
                "retracted",
                self._clock(),
                head.version + 1,
                lifecycle=Lifecycle.RETRACTED,
                note=reason,
                actor=caller,
                reason_code=reason_code,
            )

    def reinstate_belief(
        self,
        caller: Caller,
        scope_id: str,
        belief_key: str,
        reason: str,
        reason_code: str | None = None,
    ) -> BeliefVersion:
        """Make a retracted belief active again as a new version (history kept).

        Same authority as retraction. Emits ``belief.reinstated``.
        """
        _check_scope(caller, scope_id)
        with self._store.transaction():
            pk, rec = self._require(scope_id, belief_key)
            _check_may_change_lifecycle(caller, rec)
            head = self._version(pk, rec.head_version)
            if head.lifecycle == Lifecycle.ACTIVE:
                return head
            return self._write_version(
                pk,
                scope_id,
                belief_key,
                rec.belief_type,
                head.evidence,
                "reinstated",
                self._clock(),
                head.version + 1,
                note=reason,
                actor=caller,
                reason_code=reason_code,
            )

    def get_evidence(
        self,
        caller: Caller,
        scope_id: str,
        belief_key: str,
        evidence_id: str,
        revision: int,
    ) -> EvidenceRecord:
        _check_scope(caller, scope_id)
        row = self._store.get_evidence_row(str(evidence_id), revision)
        if (
            row is None
            or row["scope_id"] != scope_id
            or row["belief_key"] != belief_key
        ):
            raise LookupError("evidence not found")
        return EvidenceRecord.model_validate(row)

    def list_evidence(
        self, caller: Caller, scope_id: str, belief_key: str
    ) -> list[EvidenceRecord]:
        """Evidence revisions referenced by the head version."""
        _check_scope(caller, scope_id)
        pk = belief_pk(scope_id, belief_key)
        row = self._store.get_belief_row(pk)
        if row is None:
            return []
        return self._evidence(self._version(pk, row["head_version"]).evidence)

    def apply_decay(self, as_of: datetime) -> list[BeliefVersion]:
        """Scheduled decay: write a revision wherever decay moved the value.

        A revision is written when the value changes or confidence moves by at
        least ``decay_confidence_step``. This is a system job, not a caller op.
        """
        written = []
        for pk in self._store.all_belief_pks():
            with self._store.transaction():
                row = self._store.get_belief_row(pk)
                if row is None:
                    continue
                rec = _record(row)
                head = self._version(pk, rec.head_version)
                if head.lifecycle != Lifecycle.ACTIVE or as_of <= head.as_of:
                    continue
                value, conf = calc.compute(
                    self._evidence(head.evidence), head.calculation, as_of
                )
                step = head.calculation["decay_confidence_step"]
                if value == head.value and abs(conf - head.confidence) < step:
                    continue
                written.append(
                    self._write_version(
                        pk,
                        rec.scope_id,
                        rec.belief_key,
                        rec.belief_type,
                        head.evidence,
                        "decay",
                        as_of,
                        head.version + 1,
                    )
                )
        return written

    # ------------------------------------------------------------------
    # events
    # ------------------------------------------------------------------
    def read_events(
        self, caller: Caller, after_position: int, limit: int = 1000
    ) -> list[Event]:
        """Events after ``after_position``, in order, limited to the caller's scopes."""
        rows = self._store.events_after(after_position, limit, caller.scopes)
        return [Event.model_validate(row) for row in rows]

    def qualified_read(
        self,
        caller: Caller,
        scope_id: str,
        belief_key: str,
        version: int,
        policy: QualificationPolicy,
        context: EvaluationContext,
    ) -> QualifiedResult:
        """Value of one version counting only evidence the policy accepts (N1).

        Computed from that version's immutable evidence revisions at its
        ``as_of`` with its stored calculation, so the same version, policy and
        context always give the same result and digest. A run's own supporting
        evidence (``producer_run_id == context.run_id``) never counts for it.
        """
        v = self.get_version(caller, scope_id, belief_key, version)
        records = self._evidence(v.evidence)
        _verify_commitments(v, records)
        included, excluded = _partition(self._evidence(v.evidence), policy, context)
        value, confidence = calc.compute(included, v.calculation, v.as_of)
        result = QualifiedResult(
            scope_id=scope_id,
            belief_key=belief_key,
            version=v.version,
            value=value,
            confidence=confidence,
            lifecycle=v.lifecycle,
            as_of=v.as_of,
            included=_refs(included),
            excluded=_refs(excluded),
            policy_digest=digest(
                "qualification-policy",
                {
                    "name": policy.name,
                    "accepted_levels": sorted(
                        lv.value for lv in policy.accepted_levels
                    ),
                },
            ),
            context_digest=digest(
                "evaluation-context", context.model_dump(mode="json")
            ),
            digest="",
        )
        body = {
            **result.model_dump(mode="json", exclude={"digest"}),
            "version_digest": v.digest,
        }
        return result.model_copy(
            update={"digest": digest("qualified-evaluation", body)}
        )

    def sync_status(self, caller: Caller) -> SyncStatus:
        """Head position, watermark and heartbeat for a consumer.

        Positions are global; the head is the last position in the caller's
        scopes. Writes are serialized and each position is assigned inside the
        transaction that commits it, so every position up to the head is
        committed: the watermark equals the head position.
        """
        position = self._store.max_position(caller.scopes)
        return SyncStatus(
            head_position=position, watermark=position, heartbeat_at=self._clock()
        )

    def versions_since(
        self, caller: Caller, scope_id: str, belief_key: str, from_version: int
    ) -> list[BeliefVersion]:
        """Every version from ``from_version`` to the head (bootstrap and backfill, F01).

        Raises VersionUnavailable if any of them was pruned: the consumer must
        report its history as not establishable, never as synchronized.
        """
        _check_scope(caller, scope_id)
        pk, rec = self._require(scope_id, belief_key)
        return [self._version(pk, n) for n in range(from_version, rec.head_version + 1)]

    def pin(
        self,
        caller: Caller,
        run_id: str,
        scope_id: str,
        belief_key: str,
        from_version: int,
    ) -> None:
        """Keep versions from ``from_version`` onward while ``run_id`` is active (R12).

        The pin belongs to the caller. A run-bound credential may pin only its own run.
        """
        _check_scope(caller, scope_id)
        if caller.run_id is not None and caller.run_id != run_id:
            raise NotAuthorized("a run-bound credential pins only its own run")
        with self._store.transaction():
            pk, rec = self._require(scope_id, belief_key)
            stored = self._store.version_numbers(pk)
            if from_version > rec.head_version:
                raise VersionNotFound(f"version {from_version} not found")
            if not stored or from_version < stored[0]:
                raise VersionUnavailable(
                    f"version {from_version} was removed by retention"
                )
            self._store.insert_pin(run_id, pk, from_version, caller.caller_id)

    def unpin(self, caller: Caller, run_id: str) -> int:
        """Release the caller's own pins of ``run_id`` (operators: all). Returns the count."""
        owner = (
            None if caller.caller_class == CallerClass.OPERATOR else caller.caller_id
        )
        with self._store.transaction():
            return self._store.delete_pins(run_id, caller.scopes, owner)

    def prune(
        self, caller: Caller, scope_id: str, belief_key: str, keep_from_version: int
    ) -> list[int]:
        """Delete versions older than ``keep_from_version``, except pinned ones and the head.

        Operators only. Writes a ``belief.pruned`` event so consumers learn of it.
        """
        _check_scope(caller, scope_id)
        if caller.caller_class != CallerClass.OPERATOR:
            raise ScopeForbidden()
        with self._store.transaction():
            pk, rec = self._require(scope_id, belief_key)
            limit = min(keep_from_version, rec.head_version)
            pinned = self._store.min_pinned_version(pk)
            if pinned is not None:
                limit = min(limit, pinned)
            removed = [n for n in self._store.version_numbers(pk) if n < limit]
            for n in removed:
                self._store.delete_version_row(pk, n)
            if removed:
                head = self._version(pk, rec.head_version)
                self._store.append_event(
                    {
                        "event_id": str(
                            uuid5(NAMESPACE_URL, f"mnemebrain:{pk}#pruned<{limit}")
                        ),
                        "type": "belief.pruned",
                        "scope_id": scope_id,
                        "belief_key": belief_key,
                        "version": head.version,
                        "snapshot_digest": head.digest,
                        "pruned_below": limit,
                    }
                )
            return removed

    # ------------------------------------------------------------------
    # migration and backup (R09)
    # ------------------------------------------------------------------
    def migrate_legacy(self) -> int:
        """Give every legacy BeliefMemory belief version 1 in scope ``legacy``.

        Legacy evidence is copied as unverified, so it can never qualify for a gate.
        Idempotent: beliefs already migrated are skipped.
        """
        migrated = 0
        for data, evidence in self._store.legacy_rows():
            key = f"legacy:{data['id']}"
            pk = belief_pk(LEGACY_SCOPE, key)
            if self._store.get_belief_row(pk) is not None:
                continue
            btype = BeliefType(data.get("belief_type", BeliefType.INFERENCE.value))
            now = self._clock()
            claim = Claim(
                subject="legacy", predicate="claims", object=data.get("claim", "")
            )
            with self._store.transaction():
                row = {
                    "scope_id": LEGACY_SCOPE,
                    "belief_key": key,
                    "claim": claim.model_dump(mode="json"),
                    "belief_type": btype.value,
                    "created_at": now.isoformat(),
                }
                self._store.create_belief_row(pk, LEGACY_SCOPE, key, row)
                self._write_version(pk, LEGACY_SCOPE, key, btype, [], "created", now, 0)
                records = []
                for ev in evidence:
                    rec = EvidenceRecord(
                        evidence_id=str(ev["id"]),
                        revision=1,
                        scope_id=LEGACY_SCOPE,
                        belief_key=key,
                        external_id=f"legacy:{ev['id']}",
                        payload_digest=digest("payload", ev),
                        source_ref=ev.get("source_ref", ""),
                        content=ev.get("content", ""),
                        polarity=Polarity(ev["polarity"]),
                        weight=ev["weight"],
                        reliability=ev["reliability"],
                        recorded_at=ev["timestamp"],
                        time_validity=ev.get("time_validity"),
                        provenance_level=ProvenanceLevel.UNVERIFIED,
                        caller_id="migration",
                        withdrawn=not ev.get("valid", True),
                    )
                    self._store.insert_evidence_row(
                        pk, rec.evidence_id, 1, rec.model_dump(mode="json")
                    )
                    records.append(rec)
                refs = [_ref(r) for r in records]
                self._write_version(
                    pk,
                    LEGACY_SCOPE,
                    key,
                    btype,
                    refs,
                    "migrated",
                    now,
                    1,
                )
            migrated += 1
        return migrated

    def backup(self, directory: str) -> None:
        """Export the whole database, version history and outbox included."""
        self._store.export_to(directory)

    @classmethod
    def restore(
        cls, directory: str, db_path: str, *, clock: Clock = _utc_now
    ) -> BeliefProvider:
        ProviderStore.import_from(directory, db_path)
        return cls(db_path, clock=clock)

    def close(self) -> None:
        self._store.close()

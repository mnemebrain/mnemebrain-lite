"""Typed records for the belief provider."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from mnemebrain_core.models import BeliefType, Polarity, TruthState

KEY_SEPARATOR = "\x1f"


class ScopeForbidden(PermissionError):
    """The caller may not use this scope. Never says whether anything exists there."""

    def __init__(self) -> None:
        super().__init__("forbidden")


class CallerClass(str, Enum):
    """Authenticated class of a caller, set by the server, never by a payload."""

    AGENT = "agent"
    EXTERNAL_OBSERVER = "external_observer"
    VEYRACT_OBSERVE = "veyract_observe"
    VEYRACT_KERNEL = "veyract_kernel"
    HUMAN_APPROVAL = "human_approval"
    MIGRATION = "migration"
    OPERATOR = "operator"  # retention and maintenance; never creates evidence
    CONSOLIDATION = "consolidation"  # the Phase 5 daemon; owns semantic: keys


class Caller(BaseModel):
    """The authenticated identity behind a request."""

    model_config = ConfigDict(frozen=True)

    caller_id: str
    caller_class: CallerClass
    scopes: frozenset[str]
    run_id: str | None = None  # the run this credential acts for, set by the server


class Claim(BaseModel):
    """A structured claim: subject, predicate, object, optionally negated."""

    model_config = ConfigDict(frozen=True)

    subject: str
    predicate: str
    object: str
    negated: bool = False

    def text(self) -> str:
        neg = "not " if self.negated else ""
        return f"{self.subject} {neg}{self.predicate} {self.object}"


class BeliefRecord(BaseModel):
    """A keyed belief's identity (its values live in versions)."""

    model_config = ConfigDict(frozen=True)

    scope_id: str
    belief_key: str
    claim: Claim
    belief_type: BeliefType
    created_at: datetime
    head_version: int = Field(ge=0)
    created_by: str | None = None


class Lifecycle(str, Enum):
    """Belief lifecycle. ``retracted`` is a state, not the value ``false``."""

    ACTIVE = "active"
    RETRACTED = "retracted"


class ProvenanceLevel(str, Enum):
    """How far evidence can be trusted. Assigned by the server, never by a payload."""

    UNVERIFIED = "unverified"
    AGENT_ASSERTED = "agent_asserted"
    EXTERNAL_OBSERVED = "external_observed"
    LEDGER_VERIFIED = "ledger_verified"
    HUMAN_CONFIRMED = "human_confirmed"


class SnapshotIntegrityError(ValueError):
    """Stored evidence no longer matches the digest its version committed to."""


class NotAuthorized(PermissionError):
    """The caller is in scope but lacks authority for this operation."""


# Key prefixes only one caller class may create.
RESERVED_PREFIXES: dict[str, "CallerClass"] = {}


class BeliefRetracted(ValueError):
    """The belief is retracted and takes no new evidence."""


class IntakeConflict(ValueError):
    """An external id was reused with a different payload or for another belief."""


class VersionNotFound(LookupError):
    """The requested version does not exist."""


class VersionUnavailable(VersionNotFound):
    """The version existed but was removed by retention: history is not establishable."""


class SyncStatus(BaseModel):
    """What a consumer needs to judge its own synchronization."""

    model_config = ConfigDict(frozen=True)

    head_position: int
    watermark: int  # every event up to this position is committed and readable
    heartbeat_at: datetime

    def state_for(self, consumer_position: int) -> str:
        return "synchronized" if consumer_position >= self.watermark else "catching_up"


class EvidenceIntake(BaseModel):
    """Evidence as submitted. Has no provenance field: the server assigns it."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    external_id: str = Field(min_length=1)
    source_ref: str
    content: str
    polarity: Polarity
    weight: float = Field(default=0.7, ge=0.0, le=1.0)
    reliability: float = Field(default=0.8, ge=0.0, le=1.0)
    time_validity: AwareDatetime | None = None
    ledger_event_ref: str | None = None
    artifact_digest: str | None = None
    approval_kind: str | None = None  # "claim_confirmation" or "operation_approval"

    @field_validator("time_validity")
    @classmethod
    def _to_utc(cls, v: datetime | None) -> datetime | None:
        return None if v is None else v.astimezone(timezone.utc)


class EvidenceRef(BaseModel):
    """Pointer to one immutable evidence revision."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str
    revision: int
    digest: str | None = None  # commitment to the revision's full content


class EvidenceRecord(BaseModel):
    """One immutable evidence revision."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str
    revision: int
    scope_id: str
    belief_key: str
    external_id: str
    payload_digest: str
    source_ref: str
    content: str
    polarity: Polarity
    weight: float
    reliability: float
    recorded_at: datetime
    time_validity: datetime | None = None
    provenance_level: ProvenanceLevel
    caller_id: str
    producer_run_id: str | None = None
    ledger_event_ref: str | None = None
    artifact_digest: str | None = None
    withdrawn: bool = False
    withdrawal_reason: str | None = None

    @field_validator("recorded_at", "time_validity")
    @classmethod
    def _utc(cls, v: datetime | None) -> datetime | None:
        """Store UTC; a naive time (legacy data) is taken to be UTC."""
        if v is None:
            return None
        return (
            v.replace(tzinfo=timezone.utc)
            if v.tzinfo is None
            else v.astimezone(timezone.utc)
        )


class BeliefVersion(BaseModel):
    """An immutable, reproducible belief revision."""

    model_config = ConfigDict(frozen=True)

    scope_id: str
    belief_key: str
    version: int
    cause: str
    value: TruthState
    confidence: float
    lifecycle: Lifecycle
    evidence: list[EvidenceRef]
    as_of: datetime
    calculation: dict[str, Any]
    note: str | None = None
    actor_id: str | None = None  # who caused this version (None: system job)
    actor_class: str | None = None
    reason_code: str | None = None  # structured reason for lifecycle changes
    digest: str


class Event(BaseModel):
    """Outbox event: identifiers only, never content."""

    model_config = ConfigDict(frozen=True)

    position: int
    event_id: str
    type: str
    scope_id: str
    belief_key: str
    version: int
    snapshot_digest: str
    pruned_below: int | None = None


class LedgerVerificationError(PermissionError):
    """Ledger-verified evidence must reference a committed ledger event that matches."""


class OperationApprovalNotEvidence(ValueError):
    """An operation approval is never evidence for a claim (R13)."""


class LedgerVerifier(Protocol):
    """Checks that a committed ledger event vouches for this claim in this scope."""

    def verify(
        self,
        ledger_event_ref: str,
        scope_id: str,
        artifact_digest: str | None,
        belief_key: str,
        polarity: str,
    ) -> bool:
        """True only if the event is committed and is about this belief and polarity."""


class QualificationPolicy(BaseModel):
    """Which provenance levels count toward a gate."""

    model_config = ConfigDict(frozen=True)

    name: str
    accepted_levels: frozenset[ProvenanceLevel]


class EvaluationContext(BaseModel):
    """Who is asking: the run being gated, plus free attributes included in the digest."""

    model_config = ConfigDict(frozen=True)

    run_id: str | None = None
    attributes: dict[str, str] = Field(default_factory=dict)


class QualifiedResult(BaseModel):
    """A qualified view of one belief version, reproducible from its digest inputs."""

    model_config = ConfigDict(frozen=True)

    scope_id: str
    belief_key: str
    version: int
    value: TruthState
    confidence: float
    lifecycle: Lifecycle
    as_of: datetime
    included: list[EvidenceRef]
    excluded: list[EvidenceRef]
    policy_digest: str
    context_digest: str
    digest: str


RESERVED_PREFIXES.update(
    {"semantic:": CallerClass.CONSOLIDATION, "legacy:": CallerClass.MIGRATION}
)

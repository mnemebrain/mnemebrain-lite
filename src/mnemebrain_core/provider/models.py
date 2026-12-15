"""Typed records for the belief provider."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from mnemebrain_core.models import BeliefType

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


class Caller(BaseModel):
    """The authenticated identity behind a request."""

    model_config = ConfigDict(frozen=True)

    caller_id: str
    caller_class: CallerClass
    scopes: frozenset[str]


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

"""Step 6: belief lifecycle (N13)."""

from __future__ import annotations

import pytest

from mnemebrain_core.models import TruthState
from mnemebrain_core.provider import (
    BeliefRetracted,
    Claim,
    EvaluationContext,
    EvidenceIntake,
    Lifecycle,
    ProvenanceLevel,
    QualificationPolicy,
    ScopeForbidden,
)

from .conftest import caller

S = "s"
A = caller(S)
CLAIM = Claim(subject="svc", predicate="passes", object="unit")


def ev(ext: str) -> EvidenceIntake:
    return EvidenceIntake(
        external_id=ext,
        source_ref="ci",
        content=ext,
        polarity="supports",
        weight=0.9,
        reliability=1.0,
    )


def test_retraction_writes_a_version_and_emits_belief_retracted(provider) -> None:
    provider.ensure_belief(A, S, "k", CLAIM)
    provider.add_evidence(A, S, "k", ev("e1"))
    r = provider.retract_belief(A, S, "k", reason="claim withdrawn by owner")
    assert (r.version, r.lifecycle, r.cause) == (2, Lifecycle.RETRACTED, "retracted")
    assert provider.read_events(A, 0)[-1].type == "belief.retracted"
    assert (
        provider.get_version(A, S, "k", 1).lifecycle == Lifecycle.ACTIVE
    )  # history kept
    assert provider.get_version(A, S, "k", 1).value == TruthState.TRUE


def test_reads_tell_retracted_from_missing_and_from_neither(provider) -> None:
    provider.ensure_belief(A, S, "gone", CLAIM)
    provider.ensure_belief(A, S, "empty", CLAIM.model_copy(update={"object": "e2e"}))
    provider.retract_belief(A, S, "gone", reason="r")
    assert provider.head(A, S, "gone").lifecycle == Lifecycle.RETRACTED
    empty = provider.head(A, S, "empty")
    assert (empty.lifecycle, empty.value) == (Lifecycle.ACTIVE, TruthState.NEITHER)
    assert provider.get_belief(A, S, "never") is None


def test_qualified_read_of_a_retracted_version_reports_it(provider) -> None:
    provider.ensure_belief(A, S, "k", CLAIM)
    r = provider.retract_belief(A, S, "k", reason="r")
    policy = QualificationPolicy(name="all", accepted_levels=frozenset(ProvenanceLevel))
    q = provider.qualified_read(A, S, "k", r.version, policy, EvaluationContext())
    assert q.lifecycle == Lifecycle.RETRACTED


def test_a_retracted_belief_takes_no_new_evidence(provider) -> None:
    provider.ensure_belief(A, S, "k", CLAIM)
    provider.retract_belief(A, S, "k", reason="r")
    with pytest.raises(BeliefRetracted):
        provider.add_evidence(A, S, "k", ev("late"))


def test_retraction_is_idempotent(provider) -> None:
    provider.ensure_belief(A, S, "k", CLAIM)
    first = provider.retract_belief(A, S, "k", reason="r")
    assert provider.retract_belief(A, S, "k", reason="r") == first


def test_retraction_is_scope_checked(provider) -> None:
    provider.ensure_belief(A, S, "k", CLAIM)
    with pytest.raises(ScopeForbidden):
        provider.retract_belief(caller("other"), S, "k", reason="r")

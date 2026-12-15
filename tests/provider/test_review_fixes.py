"""Fixes for the whole-branch review (I1–I4)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from mnemebrain_core.models import TruthState
from mnemebrain_core.provider import (
    BeliefProvider,
    CallerClass,
    Claim,
    EvaluationContext,
    EvidenceIntake,
    LedgerVerificationError,
    ProvenanceLevel,
    QualificationPolicy,
    ScopeForbidden,
    VersionUnavailable,
)
from mnemebrain_core.provider.models import Caller

from .conftest import caller

S = "s"
CLAIM = Claim(subject="build:42", predicate="passes", object="suite:unit")
AGENT = caller(S)
OPERATOR = caller(S, cls=CallerClass.OPERATOR, cid="ops")


def ev(ext: str, **kw) -> EvidenceIntake:
    return EvidenceIntake(
        external_id=ext,
        source_ref="ci",
        content=ext,
        polarity="supports",
        weight=0.9,
        reliability=1.0,
        **kw,
    )


def _three(p: BeliefProvider) -> None:
    p.ensure_belief(AGENT, S, "k", CLAIM)
    p.add_evidence(AGENT, S, "k", ev("e1"))
    p.add_evidence(AGENT, S, "k", ev("e2"))


# I1 -------------------------------------------------------------------------
def test_only_operators_may_prune(provider: BeliefProvider) -> None:
    _three(provider)
    with pytest.raises(ScopeForbidden):
        provider.prune(AGENT, S, "k", keep_from_version=2)
    assert provider.prune(OPERATOR, S, "k", keep_from_version=2) == [0, 1]


def test_pruning_is_recorded_as_an_event(provider: BeliefProvider) -> None:
    _three(provider)
    provider.prune(OPERATOR, S, "k", keep_from_version=2)
    last = provider.read_events(AGENT, 0)[-1]
    assert (last.type, last.pruned_below) == ("belief.pruned", 2)


def test_a_pin_on_already_pruned_versions_is_refused(provider: BeliefProvider) -> None:
    _three(provider)
    provider.prune(OPERATOR, S, "k", keep_from_version=2)
    with pytest.raises(VersionUnavailable):
        provider.pin(AGENT, "run-1", S, "k", from_version=1)


# I2 -------------------------------------------------------------------------
def test_the_producing_run_comes_from_the_authenticated_caller(tmp_path: Path) -> None:
    class Ok:
        def verify(self, *args) -> bool:
            return True

    p = BeliefProvider(str(tmp_path / "db"), ledger_verifier=Ok())
    try:
        p.ensure_belief(AGENT, S, "k", CLAIM)
        kernel_run1 = Caller(
            caller_id="veyract",
            caller_class=CallerClass.VEYRACT_KERNEL,
            scopes=frozenset({S}),
            run_id="run-1",
        )
        sneaky = EvidenceIntake.model_validate(
            {
                "external_id": "x",
                "source_ref": "ci",
                "content": "c",
                "polarity": "supports",
                "weight": 0.9,
                "reliability": 1.0,
                "ledger_event_ref": "ledger:1",
                "artifact_digest": "artifact:sha256:aa",
                "producer_run_id": None,
            }
        )
        v = p.add_evidence(kernel_run1, S, "k", sneaky)
        (rec,) = p.list_evidence(AGENT, S, "k")
        assert rec.producer_run_id == "run-1"
        policy = QualificationPolicy(
            name="slice", accepted_levels=frozenset({ProvenanceLevel.LEDGER_VERIFIED})
        )
        own = p.qualified_read(
            AGENT, S, "k", v.version, policy, EvaluationContext(run_id="run-1")
        )
        assert own.value == TruthState.NEITHER
    finally:
        p.close()


# I3 -------------------------------------------------------------------------
def test_a_naive_time_validity_is_a_validation_error_not_a_crash() -> None:
    with pytest.raises(ValidationError):
        ev("x", time_validity=datetime(2027, 1, 1))


def test_time_validity_is_normalised_to_utc(provider: BeliefProvider) -> None:
    provider.ensure_belief(AGENT, S, "k", CLAIM)
    plus_one = timezone(timedelta(hours=1))
    provider.add_evidence(
        AGENT, S, "k", ev("x", time_validity=datetime(2027, 1, 1, 1, tzinfo=plus_one))
    )
    (rec,) = provider.list_evidence(AGENT, S, "k")
    assert rec.time_validity == datetime(2027, 1, 1, tzinfo=timezone.utc)
    assert rec.time_validity.utcoffset() == timedelta(0)


# I4 -------------------------------------------------------------------------
def test_the_ledger_verifier_sees_the_claim_it_is_vouching_for(tmp_path: Path) -> None:
    seen: list[tuple] = []

    class OnlyBelief:
        def verify(self, ref, scope, artifact, belief_key, polarity) -> bool:
            seen.append((ref, scope, artifact, belief_key, polarity))
            return belief_key == "k-ok"

    p = BeliefProvider(str(tmp_path / "db"), ledger_verifier=OnlyBelief())
    kernel = caller(S, cls=CallerClass.VEYRACT_KERNEL)
    try:
        p.ensure_belief(AGENT, S, "k-ok", CLAIM)
        p.ensure_belief(AGENT, S, "k-other", CLAIM.model_copy(update={"object": "e2e"}))
        lev = ev("a", ledger_event_ref="ledger:1", artifact_digest="artifact:sha256:aa")
        p.add_evidence(kernel, S, "k-ok", lev)
        with pytest.raises(LedgerVerificationError):
            p.add_evidence(
                kernel, S, "k-other", lev.model_copy(update={"external_id": "b"})
            )
        assert seen[0] == ("ledger:1", S, "artifact:sha256:aa", "k-ok", "supports")
    finally:
        p.close()


def test_a_ledger_event_cannot_carry_an_approval(tmp_path: Path) -> None:
    class Ok:
        def verify(self, *args) -> bool:
            return True

    p = BeliefProvider(str(tmp_path / "db"), ledger_verifier=Ok())
    kernel = caller(S, cls=CallerClass.VEYRACT_KERNEL)
    try:
        p.ensure_belief(AGENT, S, "k", CLAIM)
        with pytest.raises(LedgerVerificationError):
            p.add_evidence(
                kernel,
                S,
                "k",
                ev(
                    "a", ledger_event_ref="ledger:1", approval_kind="claim_confirmation"
                ),
            )
    finally:
        p.close()

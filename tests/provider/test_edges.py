"""Error paths and edge cases of the provider."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mnemebrain_core.models import Polarity, TruthState
from mnemebrain_core.provider import (
    BeliefProvider,
    Claim,
    EvidenceIntake,
    ProvenanceLevel,
)
from mnemebrain_core.provider import calc
from mnemebrain_core.provider.canonical import canonical_json
from mnemebrain_core.provider.models import EvidenceRecord
from mnemebrain_core.provider.store import belief_pk

from .conftest import caller

S = "s"
A = caller(S)
CLAIM = Claim(subject="svc", predicate="passes", object="unit")
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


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


def rec(**kw) -> EvidenceRecord:
    base = dict(
        evidence_id="e",
        revision=1,
        scope_id=S,
        belief_key="k",
        external_id="x",
        payload_digest="p",
        source_ref="r",
        content="c",
        polarity=Polarity.SUPPORTS,
        weight=0.9,
        reliability=1.0,
        recorded_at=T0,
        provenance_level=ProvenanceLevel.AGENT_ASSERTED,
        caller_id="a",
    )
    return EvidenceRecord(**{**base, **kw})


def test_expired_evidence_counts_for_nothing() -> None:
    params = calc.current_parameters(next(iter(calc.DECAY_HALFLIFE)))
    r = rec(time_validity=T0 + timedelta(days=1))
    assert calc.compute([r], params, T0)[0] == TruthState.TRUE
    assert calc.compute([r], params, T0 + timedelta(days=2))[0] == TruthState.NEITHER


def test_an_unknown_calculation_is_refused() -> None:
    with pytest.raises(ValueError, match="unsupported calculation"):
        calc.compute([], {"name": "other", "version": 9}, T0)


def test_canonical_json_refuses_unknown_types() -> None:
    with pytest.raises(TypeError):
        canonical_json(object())


@pytest.mark.parametrize(("scope", "key"), [("", "k"), ("s", ""), ("s", "a\x1fb")])
def test_invalid_keys_are_refused(scope: str, key: str) -> None:
    with pytest.raises(ValueError):
        belief_pk(scope, key)


def test_backup_path_with_a_quote_is_refused(provider: BeliefProvider) -> None:
    with pytest.raises(ValueError):
        provider.backup("/tmp/it's")


def test_operations_on_a_missing_belief_raise_lookup_error(
    provider: BeliefProvider,
) -> None:
    with pytest.raises(LookupError):
        provider.add_evidence(A, S, "missing", ev("e"))
    with pytest.raises(LookupError):
        provider.head(A, S, "missing")
    assert provider.list_evidence(A, S, "missing") == []


def test_withdraw_unknown_or_already_withdrawn_evidence(
    provider: BeliefProvider,
) -> None:
    provider.ensure_belief(A, S, "k", CLAIM)
    v1 = provider.add_evidence(A, S, "k", ev("e"))
    eid = v1.evidence[0].evidence_id
    with pytest.raises(LookupError):
        provider.withdraw_evidence(A, S, "k", "nope", reason="r")
    v2 = provider.withdraw_evidence(A, S, "k", eid, reason="r")
    assert provider.withdraw_evidence(A, S, "k", eid, reason="again") == v2


def test_evidence_of_another_belief_is_not_readable_through_this_one(provider) -> None:
    provider.ensure_belief(A, S, "k1", CLAIM)
    provider.ensure_belief(A, S, "k2", CLAIM.model_copy(update={"object": "e2e"}))
    eid = provider.add_evidence(A, S, "k1", ev("e")).evidence[0].evidence_id
    with pytest.raises(LookupError):
        provider.get_evidence(A, S, "k2", eid, 1)


def test_decay_skips_retracted_beliefs_and_past_times(provider: BeliefProvider) -> None:
    provider.ensure_belief(A, S, "k", CLAIM)
    provider.add_evidence(A, S, "k", ev("e"))
    provider.retract_belief(A, S, "k", reason="r")
    future = datetime.now(timezone.utc) + timedelta(days=3650)
    assert provider.apply_decay(future) == []
    provider.ensure_belief(A, S, "k2", CLAIM.model_copy(update={"object": "e2e"}))
    assert provider.apply_decay(T0) == []  # earlier than the head's as_of

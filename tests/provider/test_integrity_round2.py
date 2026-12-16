"""Second-round review of lite #11: findings 15–18 and structured lifecycle actors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mnemebrain_core.provider import (
    BeliefProvider,
    CallerClass,
    Claim,
    EvaluationContext,
    EvidenceIntake,
    NotAuthorized,
    ProvenanceLevel,
    QualificationPolicy,
    SnapshotIntegrityError,
)

from .conftest import caller

S = "s"
CLAIM = Claim(subject="build:42", predicate="passes", object="suite:unit")
AGENT = caller(S, cid="agent-1")
OTHER = caller(S, cid="agent-2")
OPS = caller(S, cls=CallerClass.OPERATOR, cid="ops")
HUMAN = caller(S, cls=CallerClass.HUMAN_APPROVAL, cid="alice")
DAEMON = caller(S, cls=CallerClass.CONSOLIDATION, cid="consolidation-daemon")
ALL = QualificationPolicy(name="all", accepted_levels=frozenset(ProvenanceLevel))


@pytest.fixture
def p(tmp_path: Path):
    prov = BeliefProvider(str(tmp_path / "db"))
    prov.ensure_belief(AGENT, S, "k", CLAIM)
    prov.ensure_belief(DAEMON, S, "semantic:x", CLAIM)
    yield prov
    prov.close()


def ev(ext: str, polarity: str = "supports") -> EvidenceIntake:
    return EvidenceIntake(
        external_id=ext,
        source_ref="ci",
        content=ext,
        polarity=polarity,
        weight=0.9,
        reliability=1.0,
    )


def tamper(p: BeliefProvider, ref, **changes) -> None:
    row = p._store.get_evidence_row(ref.evidence_id, ref.revision)
    row.update(changes)
    p._store.q(
        "MATCH (e:PEvidence {pk: $pk}) SET e.data = $d",
        {"pk": f"{ref.evidence_id}#{ref.revision}", "d": json.dumps(row)},
    )


# 15 -------------------------------------------------------------------------------
@pytest.mark.parametrize("who", [AGENT, OPS, HUMAN])
def test_only_the_owning_class_adds_evidence_to_reserved_beliefs(p, who) -> None:
    with pytest.raises(NotAuthorized):
        p.add_evidence(who, S, "semantic:x", ev("a", "attacks"))
    p.add_evidence(DAEMON, S, "semantic:x", ev("member"))
    assert p.head(AGENT, S, "semantic:x").version == 1  # reading stays allowed


# 16 -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "change", [{"provenance_level": "ledger_verified"}, {"weight": 0.01}]
)
def test_qualified_read_refuses_a_tampered_snapshot(p, change) -> None:
    v = p.add_evidence(AGENT, S, "k", ev("e"))
    tamper(p, v.evidence[0], **change)
    with pytest.raises(SnapshotIntegrityError):
        p.qualified_read(AGENT, S, "k", v.version, ALL, EvaluationContext())


# 17 -------------------------------------------------------------------------------
def test_a_retry_after_retention_returns_the_original_result(p) -> None:
    first = p.add_evidence(AGENT, S, "k", ev("run-1"))
    p.add_evidence(AGENT, S, "k", ev("run-2"))
    p.add_evidence(AGENT, S, "k", ev("run-3"))
    assert p.prune(OPS, S, "k", keep_from_version=3) == [0, 1, 2]
    assert p.add_evidence(AGENT, S, "k", ev("run-1")) == first


# 18 -------------------------------------------------------------------------------
def test_pins_belong_to_their_owner(p) -> None:
    for i in range(3):
        p.add_evidence(AGENT, S, "k", ev(f"e{i}"))
    p.pin(AGENT, "run-7", S, "k", from_version=1)
    assert p.unpin(OTHER, "run-7") == 0  # another principal releases nothing
    assert p.prune(OPS, S, "k", keep_from_version=3) == [0]
    assert p.unpin(OPS, "run-7") == 1  # retention authority may release
    p.pin(AGENT, "run-8", S, "k", from_version=2)
    assert p.unpin(AGENT, "run-8") == 1


def test_a_run_bound_credential_pins_only_its_own_run(p) -> None:
    run9 = AGENT.model_copy(update={"run_id": "run-9"})
    with pytest.raises(NotAuthorized):
        p.pin(run9, "run-7", S, "k", from_version=0)
    p.pin(run9, "run-9", S, "k", from_version=0)


# lifecycle actors (for core finding 20) ------------------------------------------
def test_lifecycle_versions_record_who_and_why(p) -> None:
    r = p.retract_belief(
        HUMAN, S, "semantic:x", reason="claim is wrong", reason_code="invalid"
    )
    assert (r.actor_id, r.actor_class, r.reason_code) == (
        "alice",
        "human_approval",
        "invalid",
    )
    back = p.reinstate_belief(HUMAN, S, "semantic:x", reason="ok after all")
    assert (back.actor_class, back.reason_code) == ("human_approval", None)
    added = p.add_evidence(AGENT, S, "k", ev("e"))
    assert added.actor_id == "agent-1"

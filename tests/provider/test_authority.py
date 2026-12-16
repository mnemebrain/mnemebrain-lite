"""Second review: authority over evidence and beliefs, reserved keys, idempotency
identity, evidence commitments in version digests, reinstatement."""

from __future__ import annotations

from pathlib import Path

import pytest

from mnemebrain_core.provider import (
    BeliefProvider,
    BeliefRetracted,
    CallerClass,
    Claim,
    EvidenceIntake,
    IntakeConflict,
    Lifecycle,
    NotAuthorized,
    ProvenanceLevel,
)
from mnemebrain_core.provider.canonical import digest

from .conftest import caller

S = "s"
CLAIM = Claim(subject="build:42", predicate="passes", object="suite:unit")
AGENT = caller(S, cid="agent-1")
OTHER_AGENT = caller(S, cid="agent-2")
HUMAN = caller(S, cls=CallerClass.HUMAN_APPROVAL, cid="alice")
KERNEL = caller(S, cls=CallerClass.VEYRACT_KERNEL, cid="veyract")
OPS = caller(S, cls=CallerClass.OPERATOR, cid="ops")
DAEMON = caller(S, cls=CallerClass.CONSOLIDATION, cid="consolidation-daemon")


class Ok:
    def verify(self, *args) -> bool:
        return True


@pytest.fixture
def p(tmp_path: Path):
    prov = BeliefProvider(str(tmp_path / "db"), ledger_verifier=Ok())
    prov.ensure_belief(AGENT, S, "k", CLAIM)
    yield prov
    prov.close()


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


def eid_of(p: BeliefProvider, level: ProvenanceLevel) -> str:
    return next(
        e.evidence_id
        for e in p.list_evidence(AGENT, S, "k")
        if e.provenance_level == level
    )


# 11: withdrawal and retraction authority ---------------------------------------
def test_an_agent_cannot_withdraw_human_confirmed_or_ledger_verified_evidence(
    p,
) -> None:
    p.add_evidence(HUMAN, S, "k", ev("h", approval_kind="claim_confirmation"))
    p.add_evidence(KERNEL, S, "k", ev("l", ledger_event_ref="ledger:1"))
    for level in (ProvenanceLevel.HUMAN_CONFIRMED, ProvenanceLevel.LEDGER_VERIFIED):
        for who in (AGENT, OPS):
            with pytest.raises(NotAuthorized):
                p.withdraw_evidence(who, S, "k", eid_of(p, level), reason="r")
    p.withdraw_evidence(
        HUMAN, S, "k", eid_of(p, ProvenanceLevel.HUMAN_CONFIRMED), reason="r"
    )
    p.withdraw_evidence(
        KERNEL, S, "k", eid_of(p, ProvenanceLevel.LEDGER_VERIFIED), reason="r"
    )


def test_agents_withdraw_only_their_own_evidence_operators_any_untrusted(p) -> None:
    p.add_evidence(AGENT, S, "k", ev("mine"))
    eid = eid_of(p, ProvenanceLevel.AGENT_ASSERTED)
    with pytest.raises(NotAuthorized):
        p.withdraw_evidence(OTHER_AGENT, S, "k", eid, reason="r")
    p.withdraw_evidence(OPS, S, "k", eid, reason="r")


def test_only_the_creator_or_an_authority_may_retract_or_reinstate(p) -> None:
    with pytest.raises(NotAuthorized):
        p.retract_belief(OTHER_AGENT, S, "k", reason="r")
    p.retract_belief(AGENT, S, "k", reason="mine")
    with pytest.raises(NotAuthorized):
        p.reinstate_belief(OTHER_AGENT, S, "k", reason="r")
    for who in (HUMAN, OPS, KERNEL):
        assert p.reinstate_belief(who, S, "k", reason="r").lifecycle == Lifecycle.ACTIVE
        assert (
            p.retract_belief(who, S, "k", reason="r").lifecycle == Lifecycle.RETRACTED
        )


# 5 (lite part): reinstatement ---------------------------------------------------
def test_reinstatement_is_a_new_version_and_keeps_history(p) -> None:
    p.add_evidence(AGENT, S, "k", ev("e"))
    r = p.retract_belief(AGENT, S, "k", reason="r")
    with pytest.raises(BeliefRetracted):
        p.add_evidence(AGENT, S, "k", ev("late"))
    back = p.reinstate_belief(AGENT, S, "k", reason="evidence holds again")
    assert (back.version, back.cause, back.lifecycle) == (
        r.version + 1,
        "reinstated",
        Lifecycle.ACTIVE,
    )
    assert p.get_version(AGENT, S, "k", r.version).lifecycle == Lifecycle.RETRACTED
    assert p.read_events(AGENT, 0)[-1].type == "belief.reinstated"
    assert p.reinstate_belief(AGENT, S, "k", reason="again") == back  # idempotent
    p.add_evidence(AGENT, S, "k", ev("late"))


# 8: reserved namespaces ---------------------------------------------------------
@pytest.mark.parametrize("key", ["semantic:abc", "legacy:abc", "SEMANTIC:abc"])
def test_reserved_key_prefixes_need_the_owning_class(p, key) -> None:
    with pytest.raises(NotAuthorized):
        p.ensure_belief(AGENT, S, key, CLAIM)


def test_the_consolidation_class_owns_semantic_keys_and_asserts_nothing_trusted(
    p,
) -> None:
    p.ensure_belief(DAEMON, S, "semantic:abc", CLAIM)
    p.add_evidence(DAEMON, S, "semantic:abc", ev("m1"))
    (rec,) = p.list_evidence(AGENT, S, "semantic:abc")
    assert rec.provenance_level == ProvenanceLevel.AGENT_ASSERTED
    with pytest.raises(NotAuthorized):
        p.ensure_belief(
            DAEMON, S, "plain-key", CLAIM
        )  # the daemon writes only its namespace


# 12: idempotency is bound to the producer ---------------------------------------
def test_the_same_payload_from_another_principal_is_not_a_duplicate(p) -> None:
    p.add_evidence(AGENT, S, "k", ev("run-1"))
    with pytest.raises(IntakeConflict):
        p.add_evidence(OTHER_AGENT, S, "k", ev("run-1"))
    run_a = AGENT.model_copy(update={"run_id": "run-a"})
    with pytest.raises(IntakeConflict):
        p.add_evidence(run_a, S, "k", ev("run-1"))  # same caller id, other run
    assert len(p.list_evidence(AGENT, S, "k")) == 1


# 14: version digests commit to evidence contents --------------------------------
def test_version_digest_commits_to_each_evidence_revision(p) -> None:
    v = p.add_evidence(AGENT, S, "k", ev("e"))
    (ref,) = v.evidence
    rec = p.get_evidence(AGENT, S, "k", ref.evidence_id, ref.revision)
    assert ref.digest == digest("evidence-revision", rec.model_dump(mode="json"))


def test_tampered_evidence_content_fails_verification(p) -> None:
    import json

    v = p.add_evidence(AGENT, S, "k", ev("e"))
    (ref,) = v.evidence
    row = p._store.get_evidence_row(ref.evidence_id, ref.revision)
    row["content"] = "tampered"  # same weight, so value and confidence do not move
    p._store.q(
        "MATCH (e:PEvidence {pk: $pk}) SET e.data = $d",
        {"pk": f"{ref.evidence_id}#{ref.revision}", "d": json.dumps(row)},
    )
    assert p.verify_version(AGENT, S, "k", v.version) is False

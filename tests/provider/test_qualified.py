"""Step 5: minimal qualified snapshot (N1, I02, R02, R13, F04)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mnemebrain_core.models import TruthState
from mnemebrain_core.provider import (
    BeliefProvider,
    CallerClass,
    Claim,
    EvaluationContext,
    EvidenceIntake,
    LedgerVerificationError,
    OperationApprovalNotEvidence,
    ProvenanceLevel,
    QualificationPolicy,
)

from .conftest import caller

S = "tenant-a/proj"
CLAIM = Claim(subject="build:42", predicate="passes", object="suite:unit")
AGENT = caller(S)
KERNEL = caller(S, cls=CallerClass.VEYRACT_KERNEL, cid="veyract")
OBSERVE = caller(S, cls=CallerClass.VEYRACT_OBSERVE, cid="observe")
HUMAN = caller(S, cls=CallerClass.HUMAN_APPROVAL, cid="alice")
SLICE = QualificationPolicy(
    name="slice",
    accepted_levels=frozenset(
        {ProvenanceLevel.LEDGER_VERIFIED, ProvenanceLevel.HUMAN_CONFIRMED}
    ),
)
LEDGER = {
    ("ledger:evt-1", S, "artifact:sha256:aa"),
    ("ledger:evt-2", S, "artifact:sha256:bb"),
}


class Verifier:
    def verify(
        self, ledger_event_ref, scope_id, artifact_digest, belief_key, polarity
    ) -> bool:
        return (ledger_event_ref, scope_id, artifact_digest) in LEDGER


@pytest.fixture
def prov(tmp_path: Path) -> BeliefProvider:
    p = BeliefProvider(str(tmp_path / "db"), ledger_verifier=Verifier())
    p.ensure_belief(AGENT, S, "k", CLAIM)
    yield p
    p.close()


def ev(ext: str, polarity: str = "supports", **kw) -> EvidenceIntake:
    return EvidenceIntake(
        external_id=ext,
        source_ref="ci",
        content=ext,
        polarity=polarity,
        weight=0.9,
        reliability=1.0,
        **kw,
    )


def ledger_ev(ext: str, ref: str, art: str, **kw) -> EvidenceIntake:
    return ev(ext, ledger_event_ref=ref, artifact_digest=art, **kw)


def levels(p: BeliefProvider) -> list[ProvenanceLevel]:
    return [e.provenance_level for e in p.list_evidence(AGENT, S, "k")]


def test_provenance_comes_from_the_caller_class_not_the_payload(prov) -> None:
    sneaky = EvidenceIntake.model_validate(
        {
            "external_id": "x",
            "source_ref": "a",
            "content": "c",
            "polarity": "supports",
            "provenance_level": "ledger_verified",
        }
    )
    prov.add_evidence(AGENT, S, "k", sneaky)
    assert levels(prov) == [ProvenanceLevel.AGENT_ASSERTED]


def test_only_kernel_callers_with_a_committed_ledger_event_get_ledger_verified(
    prov,
) -> None:
    prov.add_evidence(
        KERNEL, S, "k", ledger_ev("a", "ledger:evt-1", "artifact:sha256:aa")
    )
    prov.add_evidence(
        OBSERVE, S, "k", ledger_ev("b", "ledger:evt-2", "artifact:sha256:bb")
    )
    prov.add_evidence(KERNEL, S, "k", ev("c"))
    assert levels(prov) == [
        ProvenanceLevel.LEDGER_VERIFIED,
        ProvenanceLevel.EXTERNAL_OBSERVED,
        ProvenanceLevel.EXTERNAL_OBSERVED,
    ]


@pytest.mark.parametrize(
    ("ref", "art"),
    [("ledger:unknown", "artifact:sha256:aa"), ("ledger:evt-1", "artifact:sha256:zz")],
)
def test_unknown_or_mismatched_ledger_event_is_refused(prov, ref, art) -> None:
    with pytest.raises(LedgerVerificationError):
        prov.add_evidence(KERNEL, S, "k", ledger_ev("a", ref, art))
    assert prov.head(AGENT, S, "k").version == 0


def test_ledger_event_from_another_scope_is_refused(prov) -> None:
    kernel_b = caller("tenant-b/proj", cls=CallerClass.VEYRACT_KERNEL)
    prov.ensure_belief(kernel_b, "tenant-b/proj", "k", CLAIM)
    with pytest.raises(LedgerVerificationError):
        prov.add_evidence(
            kernel_b,
            "tenant-b/proj",
            "k",
            ledger_ev("a", "ledger:evt-1", "artifact:sha256:aa"),
        )


def test_human_confirmation_comes_only_from_the_human_approval_path(prov) -> None:
    prov.add_evidence(HUMAN, S, "k", ev("h", approval_kind="claim_confirmation"))
    prov.add_evidence(AGENT, S, "k", ev("a", approval_kind="claim_confirmation"))
    assert levels(prov) == [
        ProvenanceLevel.HUMAN_CONFIRMED,
        ProvenanceLevel.AGENT_ASSERTED,
    ]


def test_human_evidence_must_be_a_claim_confirmation(prov) -> None:
    with pytest.raises(OperationApprovalNotEvidence):
        prov.add_evidence(HUMAN, S, "k", ev("h"))


@pytest.mark.parametrize("who", [HUMAN, AGENT, KERNEL])
def test_an_operation_approval_is_never_claim_evidence(prov, who) -> None:
    with pytest.raises(OperationApprovalNotEvidence):
        prov.add_evidence(who, S, "k", ev("op", approval_kind="operation_approval"))


def test_untrusted_evidence_cannot_change_the_qualified_value_or_set(prov) -> None:
    v1 = prov.add_evidence(
        KERNEL, S, "k", ledger_ev("a", "ledger:evt-1", "artifact:sha256:aa")
    )
    before = prov.qualified_read(AGENT, S, "k", v1.version, SLICE, EvaluationContext())
    v2 = prov.add_evidence(AGENT, S, "k", ev("noise", "attacks"))
    after = prov.qualified_read(AGENT, S, "k", v2.version, SLICE, EvaluationContext())
    assert v2.value == TruthState.BOTH  # the general value moved
    assert (
        (after.value, after.included)
        == (before.value, before.included)
        == (TruthState.TRUE, before.included)
    )
    assert len(after.excluded) == 1


def test_a_run_cannot_qualify_on_its_own_supporting_evidence(prov) -> None:
    kernel_run9 = KERNEL.model_copy(update={"run_id": "run-9"})
    v = prov.add_evidence(
        kernel_run9, S, "k", ledger_ev("a", "ledger:evt-1", "artifact:sha256:aa")
    )
    own = prov.qualified_read(
        AGENT, S, "k", v.version, SLICE, EvaluationContext(run_id="run-9")
    )
    other = prov.qualified_read(
        AGENT, S, "k", v.version, SLICE, EvaluationContext(run_id="run-1")
    )
    assert own.value == TruthState.NEITHER and own.included == []
    assert other.value == TruthState.TRUE


def test_two_policies_get_separate_results(prov) -> None:
    v = prov.add_evidence(AGENT, S, "k", ev("a"))
    loose = QualificationPolicy(
        name="loose", accepted_levels=frozenset(ProvenanceLevel)
    )
    strict = prov.qualified_read(AGENT, S, "k", v.version, SLICE, EvaluationContext())
    lenient = prov.qualified_read(AGENT, S, "k", v.version, loose, EvaluationContext())
    assert (strict.value, lenient.value) == (TruthState.NEITHER, TruthState.TRUE)
    assert strict.digest != lenient.digest


def test_same_version_policy_and_context_always_give_the_same_result(prov) -> None:
    v = prov.add_evidence(
        KERNEL, S, "k", ledger_ev("a", "ledger:evt-1", "artifact:sha256:aa")
    )
    ctx = EvaluationContext(run_id="run-1", attributes={"gate": "merge"})
    first = prov.qualified_read(AGENT, S, "k", v.version, SLICE, ctx)
    prov.add_evidence(AGENT, S, "k", ev("later"))
    assert prov.qualified_read(AGENT, S, "k", v.version, SLICE, ctx) == first
    assert first.digest.startswith("qualified-evaluation:sha256:")
    assert first.policy_digest.startswith("qualification-policy:sha256:")

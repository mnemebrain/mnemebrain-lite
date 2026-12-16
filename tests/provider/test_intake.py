"""Step 3: atomic, idempotent intake (I03)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from mnemebrain_core.models import TruthState
from mnemebrain_core.provider import (
    BeliefProvider,
    Claim,
    EvidenceIntake,
    IntakeConflict,
)

from .conftest import caller

S = "s"
A = caller(S, "other")
CLAIM = Claim(subject="svc", predicate="passes", object="unit")


def obs(ext: str, weight: float = 0.2, content: str = "run 1") -> EvidenceIntake:
    return EvidenceIntake(
        external_id=ext,
        source_ref="ci",
        content=content,
        polarity="supports",
        weight=weight,
        reliability=1.0,
    )


def test_a_retried_observation_creates_one_record_and_cannot_change_the_value(
    provider: BeliefProvider,
) -> None:
    provider.ensure_belief(A, S, "k", CLAIM)
    first = provider.add_evidence(A, S, "k", obs("run-1"))
    retry = provider.add_evidence(A, S, "k", obs("run-1"))
    assert first.value == TruthState.NEITHER  # 0.2 < threshold 0.3
    assert retry == first
    assert len(provider.list_evidence(A, S, "k")) == 1
    assert provider.head(A, S, "k").version == 1


def test_same_external_id_with_another_payload_is_a_conflict(
    provider: BeliefProvider,
) -> None:
    provider.ensure_belief(A, S, "k", CLAIM)
    provider.add_evidence(A, S, "k", obs("run-1"))
    with pytest.raises(IntakeConflict):
        provider.add_evidence(A, S, "k", obs("run-1", content="run 1 (edited)"))
    assert provider.head(A, S, "k").version == 1


def test_external_ids_are_namespaced_per_scope(provider: BeliefProvider) -> None:
    provider.ensure_belief(A, S, "k", CLAIM)
    provider.ensure_belief(A, "other", "k", CLAIM)
    provider.add_evidence(A, S, "k", obs("run-1"))
    provider.add_evidence(A, "other", "k", obs("run-1"))
    assert len(provider.list_evidence(A, "other", "k")) == 1


def test_one_external_id_cannot_be_reused_for_another_belief(
    provider: BeliefProvider,
) -> None:
    provider.ensure_belief(A, S, "k1", CLAIM)
    provider.ensure_belief(A, S, "k2", CLAIM.model_copy(update={"object": "e2e"}))
    provider.add_evidence(A, S, "k1", obs("run-1"))
    with pytest.raises(IntakeConflict):
        provider.add_evidence(A, S, "k2", obs("run-1"))


def test_structured_observation_fields_are_stored(provider: BeliefProvider) -> None:
    provider.ensure_belief(A, S, "k", CLAIM)
    intake = obs("run-1").model_copy(
        update={
            "ledger_event_ref": "ledger:evt-9",
            "artifact_digest": "artifact:sha256:ab",
        }
    )
    provider.add_evidence(A, S, "k", intake)
    (rec,) = provider.list_evidence(A, S, "k")
    assert (rec.ledger_event_ref, rec.artifact_digest) == (
        "ledger:evt-9",
        "artifact:sha256:ab",
    )


CHILD = textwrap.dedent(
    """
    import os, signal, sys
    from mnemebrain_core.provider import BeliefProvider, Caller, CallerClass, EvidenceIntake
    from mnemebrain_core.provider import store as st
    path, where = sys.argv[1], sys.argv[2]
    p = BeliefProvider(path)
    c = Caller(caller_id="a", caller_class=CallerClass.AGENT, scopes=frozenset({"s"}))
    orig = getattr(st.ProviderStore, where)
    def boom(self, *a, **k):
        orig(self, *a, **k)
        os.kill(os.getpid(), signal.SIGKILL)
    setattr(st.ProviderStore, where, boom)
    p.add_evidence(c, "s", "k", EvidenceIntake(external_id="run-1", source_ref="ci",
                   content="run 1", polarity="supports", weight=0.9, reliability=1.0))
    """
)


@pytest.mark.parametrize(
    "where",
    ["insert_intake_row", "insert_evidence_row", "insert_version_row", "append_event"],
)
def test_a_crash_anywhere_in_intake_is_completed_by_a_retry(
    tmp_path: Path, where: str
) -> None:
    db = tmp_path / "db"
    p = BeliefProvider(str(db))
    c = caller("s")
    p.ensure_belief(c, "s", "k", CLAIM)
    p.close()
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[2] / "src")}
    assert (
        subprocess.run(
            [sys.executable, str(script), str(db), where], env=env, timeout=120
        ).returncode
        == -9
    )
    p = BeliefProvider(str(db))
    try:
        assert p.head(c, "s", "k").version == 0
        retry = p.add_evidence(
            c,
            "s",
            "k",
            EvidenceIntake(
                external_id="run-1",
                source_ref="ci",
                content="run 1",
                polarity="supports",
                weight=0.9,
                reliability=1.0,
            ),
        )
        assert retry.version == 1 and retry.value == TruthState.TRUE
        assert len(p.list_evidence(c, "s", "k")) == 1
        assert [e.version for e in p.read_events(c, 0)] == [0, 1]
    finally:
        p.close()

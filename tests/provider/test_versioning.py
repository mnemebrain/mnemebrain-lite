"""Step 2: versioned revisions with frozen values (N11, N16, I05, R04, R09)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

import pytest

from mnemebrain_core.engine import compute_confidence, compute_truth_state
from mnemebrain_core.models import BeliefType, Evidence, Polarity, TruthState
from mnemebrain_core.provider import (
    BeliefProvider,
    Claim,
    EvidenceIntake,
    Lifecycle,
    ProvenanceLevel,
)
from mnemebrain_core.provider.canonical import digest

from .conftest import caller

S = "tenant-a/proj"
CLAIM = Claim(subject="svc", predicate="passes", object="unit")
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def ev(ext: str, polarity: str = "supports", weight: float = 0.9) -> EvidenceIntake:
    return EvidenceIntake(
        external_id=ext,
        source_ref="ci",
        content=ext,
        polarity=polarity,
        weight=weight,
        reliability=0.9,
    )


@pytest.fixture
def clock() -> Clock:
    return Clock(T0)


@pytest.fixture
def prov(tmp_path: Path, clock: Clock) -> BeliefProvider:
    p = BeliefProvider(str(tmp_path / "db"), clock=clock)
    yield p
    p.close()


A = caller(S)


def test_engine_computes_at_an_explicit_time() -> None:
    e = Evidence(
        source_ref="s",
        content="c",
        polarity=Polarity.SUPPORTS,
        reliability=1.0,
        weight=0.4,
        timestamp=T0,
    )
    later = T0 + timedelta(days=60)
    assert compute_truth_state([e], BeliefType.PREDICTION, as_of=T0) == TruthState.TRUE
    assert (
        compute_truth_state([e], BeliefType.PREDICTION, as_of=later)
        == TruthState.NEITHER
    )
    assert compute_confidence(
        [e], BeliefType.PREDICTION, as_of=T0
    ) != compute_confidence([e], BeliefType.PREDICTION, as_of=later)


def test_ensure_writes_version_zero_as_neither(prov: BeliefProvider) -> None:
    prov.ensure_belief(A, S, "k", CLAIM)
    v0 = prov.get_version(A, S, "k", 0)
    assert v0.value == TruthState.NEITHER
    assert v0.lifecycle == Lifecycle.ACTIVE
    assert v0.cause == "created"


def test_every_mutation_writes_the_next_version(
    prov: BeliefProvider, clock: Clock
) -> None:
    prov.ensure_belief(A, S, "k", CLAIM)
    r1 = prov.add_evidence(A, S, "k", ev("e1"))
    clock.now += timedelta(minutes=1)
    r2 = prov.add_evidence(A, S, "k", ev("e2", "attacks"))
    assert (r1.version, r2.version) == (1, 2)
    assert r1.value == TruthState.TRUE
    assert r2.value == TruthState.BOTH
    assert prov.get_belief(A, S, "k").head_version == 2
    assert prov.head(A, S, "k").version == 2


def test_a_version_read_on_two_days_returns_the_same_value_and_digest(
    prov: BeliefProvider, clock: Clock
) -> None:
    prov.ensure_belief(A, S, "k", CLAIM, BeliefType.PREDICTION)
    first = prov.add_evidence(A, S, "k", ev("e1"))
    clock.now += timedelta(days=365)
    again = prov.get_version(A, S, "k", first.version)
    assert again == first
    assert (
        again.value == TruthState.TRUE
    )  # frozen, although decay would now say neither


def test_version_stores_every_calculation_parameter(prov: BeliefProvider) -> None:
    prov.ensure_belief(A, S, "k", CLAIM, BeliefType.PREFERENCE)
    v = prov.add_evidence(A, S, "k", ev("e1"))
    assert v.calculation == {
        "name": "mnemebrain-lite/belnap-threshold",
        "version": 1,
        "support_threshold": 0.3,
        "attack_threshold": 0.3,
        "halflife_days": 90.0,
        "conflict_policy": "surface",
        "decay_confidence_step": 0.01,
    }


def test_digest_is_reproducible_from_the_stored_record(prov: BeliefProvider) -> None:
    prov.ensure_belief(A, S, "k", CLAIM)
    v = prov.add_evidence(A, S, "k", ev("e1"))
    body = v.model_dump(mode="json", exclude={"digest"})
    assert v.digest == digest("belief-version", body)
    assert prov.verify_version(A, S, "k", v.version) is True


def test_withdrawal_is_a_new_evidence_revision_and_old_versions_keep_their_inputs(
    prov: BeliefProvider, clock: Clock
) -> None:
    prov.ensure_belief(A, S, "k", CLAIM)
    v1 = prov.add_evidence(A, S, "k", ev("e1"))
    eid = v1.evidence[0].evidence_id
    clock.now += timedelta(minutes=1)
    v2 = prov.withdraw_evidence(A, S, "k", eid, reason="flaky run")
    assert v2.value == TruthState.NEITHER
    assert v1.evidence[0].revision == 1 and v2.evidence[0].revision == 2
    assert prov.get_evidence(A, S, "k", eid, revision=1).withdrawn is False
    assert prov.get_evidence(A, S, "k", eid, revision=2).withdrawn is True
    assert prov.verify_version(A, S, "k", 1) and prov.verify_version(A, S, "k", 2)


def test_decay_is_an_explicit_scheduled_revision(
    prov: BeliefProvider, clock: Clock
) -> None:
    prov.ensure_belief(A, S, "k", CLAIM, BeliefType.PREDICTION)
    prov.add_evidence(A, S, "k", ev("e1", weight=0.4))
    assert prov.apply_decay(as_of=clock.now) == []  # nothing moved
    later = clock.now + timedelta(days=30)
    clock.now = later
    revised = prov.apply_decay(as_of=later)
    assert [(r.belief_key, r.version, r.cause) for r in revised] == [("k", 2, "decay")]
    assert prov.head(A, S, "k").value == TruthState.NEITHER
    assert prov.head(A, S, "k").as_of == later


def test_each_version_has_one_outbox_event_in_order(prov: BeliefProvider) -> None:
    prov.ensure_belief(A, S, "k", CLAIM)
    prov.add_evidence(A, S, "k", ev("e1"))
    events = prov.read_events(A, after_position=0)
    assert [(e.position, e.version, e.type) for e in events] == [
        (1, 0, "belief.revised"),
        (2, 1, "belief.revised"),
    ]
    assert events[1].snapshot_digest == prov.get_version(A, S, "k", 1).digest


CRASH_CHILD = textwrap.dedent(
    """
    import os, signal, sys
    from mnemebrain_core.provider import BeliefProvider, Caller, CallerClass, Claim, EvidenceIntake
    from mnemebrain_core.provider import store as st
    path, where = sys.argv[1], sys.argv[2]
    p = BeliefProvider(path)
    c = Caller(caller_id="a", caller_class=CallerClass.AGENT, scopes=frozenset({"s"}))
    orig = getattr(st.ProviderStore, where)
    def boom(self, *a, **k):
        orig(self, *a, **k)
        os.kill(os.getpid(), signal.SIGKILL)
    setattr(st.ProviderStore, where, boom)
    p.add_evidence(c, "s", "k", EvidenceIntake(external_id="x", source_ref="r", content="c",
                   polarity="supports", weight=0.9, reliability=0.9))
    """
)


@pytest.mark.parametrize(
    "where", ["insert_evidence_row", "insert_version_row", "set_head", "append_event"]
)
def test_a_crash_mid_write_leaves_the_old_version_never_a_mix(
    tmp_path: Path, where: str
) -> None:
    db = tmp_path / "db"
    p = BeliefProvider(str(db))
    c = caller("s")
    p.ensure_belief(c, "s", "k", CLAIM)
    p.close()
    script = tmp_path / "child.py"
    script.write_text(CRASH_CHILD)
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[2] / "src")}
    proc = subprocess.run(
        [sys.executable, str(script), str(db), where], env=env, timeout=120
    )
    assert proc.returncode == -9
    p = BeliefProvider(str(db))
    try:
        assert p.get_belief(c, "s", "k").head_version == 0
        assert p.head(c, "s", "k").version == 0
        assert [e.version for e in p.read_events(c, 0)] == [0]
        with pytest.raises(LookupError):
            p.get_version(c, "s", "k", 1)
        assert p.list_evidence(c, "s", "k") == []
    finally:
        p.close()


def test_migration_gives_legacy_beliefs_version_one_with_unverified_evidence(
    tmp_path: Path,
) -> None:
    from mnemebrain_core.store import KuzuGraphStore
    from mnemebrain_core.models import Belief

    db = tmp_path / "db"
    legacy = KuzuGraphStore(str(db))
    b = Belief(claim="the sky is blue", belief_type=BeliefType.FACT)
    b.evidence.append(
        Evidence(
            belief_id=b.id,
            source_ref="eye",
            content="saw it",
            polarity=Polarity.SUPPORTS,
            reliability=0.9,
            weight=0.9,
        )
    )
    b.truth_state = TruthState.TRUE
    legacy.upsert(b)
    legacy._conn.close()
    legacy._db.close()

    p = BeliefProvider(str(db))
    try:
        mig = caller("legacy")
        assert p.migrate_legacy() == 1
        assert p.migrate_legacy() == 0  # idempotent
        key = f"legacy:{b.id}"
        rec = p.get_belief(mig, "legacy", key)
        assert rec.head_version == 1
        v1 = p.get_version(mig, "legacy", key, 1)
        assert v1.cause == "migrated"
        evs = p.list_evidence(mig, "legacy", key)
        assert [e.provenance_level for e in evs] == [ProvenanceLevel.UNVERIFIED]
        assert UUID(str(evs[0].evidence_id)) == b.evidence[0].id
    finally:
        p.close()


def test_backup_and_restore_cover_the_full_version_history(
    prov: BeliefProvider, tmp_path: Path, clock: Clock
) -> None:
    prov.ensure_belief(A, S, "k", CLAIM)
    prov.add_evidence(A, S, "k", ev("e1"))
    clock.now += timedelta(minutes=1)
    prov.add_evidence(A, S, "k", ev("e2", "attacks"))
    original = [prov.get_version(A, S, "k", n) for n in range(3)]
    prov.backup(str(tmp_path / "backup"))
    restored = BeliefProvider.restore(
        str(tmp_path / "backup"), str(tmp_path / "restored")
    )
    try:
        assert [restored.get_version(A, S, "k", n) for n in range(3)] == original
        assert [e.position for e in restored.read_events(A, 0)] == [1, 2, 3]
    finally:
        restored.close()


def test_calculation_one_matches_the_lite_engine() -> None:
    from mnemebrain_core.provider import calc
    from mnemebrain_core.provider.models import EvidenceRecord

    recs = [
        EvidenceRecord(
            evidence_id=str(i),
            revision=1,
            scope_id="s",
            belief_key="k",
            external_id=str(i),
            payload_digest="p",
            source_ref="r",
            content="c",
            polarity=Polarity.SUPPORTS if i % 2 else Polarity.ATTACKS,
            weight=0.2 * i,
            reliability=0.9,
            recorded_at=T0 - timedelta(days=i),
            provenance_level=ProvenanceLevel.AGENT_ASSERTED,
            caller_id="a",
            withdrawn=i == 3,
        )
        for i in range(1, 5)
    ]
    engine_ev = [
        Evidence(
            source_ref="r",
            content="c",
            polarity=r.polarity,
            reliability=r.reliability,
            weight=r.weight,
            timestamp=r.recorded_at,
            valid=not r.withdrawn,
        )
        for r in recs
    ]
    for bt in BeliefType:
        value, conf = calc.compute(recs, calc.current_parameters(bt), T0)
        assert value == compute_truth_state(engine_ev, bt, as_of=T0)
        assert conf == round(compute_confidence(engine_ev, bt, as_of=T0), 9)

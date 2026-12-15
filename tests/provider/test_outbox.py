"""Step 4: outbox delivery, replay and synchronization (N14, N16, I04, F01, R07, R12)."""

from __future__ import annotations

import pytest

from mnemebrain_core.provider import (
    BeliefProvider,
    Claim,
    EvidenceIntake,
    OutboxRelay,
    VersionNotFound,
    VersionUnavailable,
)

from mnemebrain_core.provider import CallerClass

from .conftest import caller

S = "s"
A = caller(S)
OPS = caller(S, cls=CallerClass.OPERATOR, cid="ops")
CLAIM = Claim(subject="svc", predicate="passes", object="unit")


def obs(ext: str) -> EvidenceIntake:
    return EvidenceIntake(
        external_id=ext,
        source_ref="ci",
        content=ext,
        polarity="supports",
        weight=0.5,
        reliability=1.0,
    )


def _three_versions(p: BeliefProvider) -> None:
    p.ensure_belief(A, S, "k", CLAIM)
    p.add_evidence(A, S, "k", obs("e1"))
    p.add_evidence(A, S, "k", obs("e2"))


def test_events_carry_identifiers_only_and_are_ordered_per_belief(provider) -> None:
    _three_versions(provider)
    events = provider.read_events(A, 0)
    assert [e.version for e in events] == [0, 1, 2]
    assert set(events[0].model_dump()) == {
        "position",
        "event_id",
        "type",
        "scope_id",
        "belief_key",
        "version",
        "snapshot_digest",
        "pruned_below",
    }
    assert len({e.event_id for e in events}) == 3


def test_relay_delivers_at_least_once_and_resumes_after_a_failure(provider) -> None:
    _three_versions(provider)
    delivered: list[int] = []
    fail = {"once": True}

    def sink(event) -> None:
        if event.version == 1 and fail["once"]:
            fail["once"] = False
            raise ConnectionError("consumer down")
        delivered.append(event.version)

    relay = OutboxRelay(provider, A, sink)
    with pytest.raises(ConnectionError):
        relay.run_once()
    assert relay.position == 1  # only event 1 acknowledged
    assert relay.run_once() == 2
    assert delivered == [0, 1, 2]
    assert relay.run_once() == 0


def test_consumer_can_tell_catching_up_from_synchronized(provider) -> None:
    _three_versions(provider)
    status = provider.sync_status(A)
    assert status.head_position == 3
    assert status.watermark == 3
    assert status.state_for(1) == "catching_up"
    assert status.state_for(3) == "synchronized"
    assert status.heartbeat_at is not None


def test_replay_after_disconnect_loses_no_revision(provider) -> None:
    _three_versions(provider)
    seen = [e.version for e in provider.read_events(A, 1)]
    provider.add_evidence(A, S, "k", obs("e3"))
    seen += [e.version for e in provider.read_events(A, 3)]
    assert seen == [1, 2, 3]


def test_bootstrap_from_a_locked_version_returns_every_later_version(provider) -> None:
    _three_versions(provider)
    assert [v.version for v in provider.versions_since(A, S, "k", 1)] == [1, 2]


def test_pinned_versions_survive_retention_and_unpinning_releases_them(
    provider,
) -> None:
    _three_versions(provider)
    provider.pin(A, "run-7", S, "k", from_version=1)
    assert provider.prune(OPS, S, "k", keep_from_version=2) == [0]
    assert provider.get_version(A, S, "k", 1).version == 1
    provider.unpin(A, "run-7")
    assert provider.prune(OPS, S, "k", keep_from_version=2) == [1]


def test_a_pruned_version_is_unavailable_never_silently_missing(provider) -> None:
    _three_versions(provider)
    provider.prune(OPS, S, "k", keep_from_version=2)
    with pytest.raises(VersionUnavailable):
        provider.get_version(A, S, "k", 0)
    with pytest.raises(VersionUnavailable):
        provider.versions_since(A, S, "k", 0)  # history not establishable
    with pytest.raises(VersionNotFound):
        provider.get_version(A, S, "k", 99)


def test_the_head_is_never_pruned(provider) -> None:
    _three_versions(provider)
    provider.prune(OPS, S, "k", keep_from_version=99)
    assert provider.head(A, S, "k").version == 2


def test_relay_is_not_stalled_by_a_full_batch_of_other_scopes_events(provider) -> None:
    other = caller("other")
    provider.ensure_belief(other, "other", "k", CLAIM)
    for i in range(5):
        provider.add_evidence(other, "other", "k", obs(f"o{i}"))
    provider.ensure_belief(A, S, "k", CLAIM)
    got: list[str] = []
    relay = OutboxRelay(provider, A, lambda e: got.append(e.scope_id), batch=2)
    assert relay.run_once() == 1
    assert got == [S]


def test_sync_status_is_relative_to_the_callers_scopes(provider) -> None:
    other = caller("other")
    provider.ensure_belief(A, S, "k", CLAIM)
    provider.ensure_belief(other, "other", "k", CLAIM)
    provider.add_evidence(other, "other", "k", obs("o1"))
    status = provider.sync_status(A)
    assert status.head_position == 1
    assert status.state_for(1) == "synchronized"

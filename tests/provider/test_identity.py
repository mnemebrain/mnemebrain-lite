"""Step 1: stable belief key and scope partition (N12, R03)."""

from __future__ import annotations

import threading

import pytest

from mnemebrain_core.provider import BeliefProvider, Claim, ScopeForbidden

from .conftest import caller

A = "tenant-a/proj"
B = "tenant-b/proj"
CLAIM = Claim(subject="service:api", predicate="passes", object="suite:unit")


def test_keyed_claim_and_its_negation_stay_two_beliefs(
    provider: BeliefProvider, agent
) -> None:
    pos = provider.ensure_belief(agent, A, "api-passes-unit", CLAIM)
    neg = provider.ensure_belief(
        agent, A, "api-not-passes-unit", CLAIM.model_copy(update={"negated": True})
    )
    assert pos.belief_key != neg.belief_key
    assert provider.get_belief(agent, A, "api-passes-unit").claim == CLAIM
    assert provider.get_belief(agent, A, "api-not-passes-unit").claim.negated is True


def test_same_key_in_two_scopes_is_two_beliefs(provider: BeliefProvider, agent) -> None:
    provider.ensure_belief(agent, A, "k", CLAIM)
    provider.ensure_belief(agent, B, "k", CLAIM)
    assert provider.get_belief(agent, A, "k").scope_id == A
    assert provider.get_belief(agent, B, "k").scope_id == B
    assert len(provider.list_beliefs(agent, A)) == 1
    assert len(provider.list_beliefs(agent, B)) == 1


def test_ensure_is_idempotent_and_rejects_a_different_claim_for_the_same_key(
    provider: BeliefProvider, agent
) -> None:
    first = provider.ensure_belief(agent, A, "k", CLAIM)
    again = provider.ensure_belief(agent, A, "k", CLAIM)
    assert first == again
    with pytest.raises(ValueError, match="different claim"):
        provider.ensure_belief(
            agent, A, "k", CLAIM.model_copy(update={"object": "suite:e2e"})
        )


def test_concurrent_creation_of_one_key_produces_one_belief(
    provider: BeliefProvider, agent
) -> None:
    results = []

    def make() -> None:
        results.append(provider.ensure_belief(agent, A, "race", CLAIM))

    threads = [threading.Thread(target=make) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 8
    assert len({(r.scope_id, r.belief_key, r.created_at) for r in results}) == 1
    assert len(provider.list_beliefs(agent, A)) == 1


def test_uniqueness_is_enforced_by_the_store(provider: BeliefProvider, agent) -> None:
    provider.ensure_belief(agent, A, "k", CLAIM)
    with pytest.raises(RuntimeError):
        provider._store.insert_belief_row_for_test(
            A, "k"
        )  # bypasses application checks


def test_missing_belief_reads_as_none_not_neither(
    provider: BeliefProvider, agent
) -> None:
    assert provider.get_belief(agent, A, "never") is None


def test_search_is_discovery_only_and_never_crosses_scopes(
    provider: BeliefProvider, agent
) -> None:
    provider.ensure_belief(agent, A, "k1", CLAIM)
    provider.ensure_belief(agent, B, "k2", CLAIM)
    hits = provider.search(agent, A, "service:api")
    assert [h.belief_key for h in hits] == ["k1"]


def test_every_read_and_write_refuses_an_out_of_scope_caller(
    provider: BeliefProvider,
) -> None:
    owner = caller(A)
    outsider = caller(B)
    provider.ensure_belief(owner, A, "k", CLAIM)
    for op in (
        lambda: provider.get_belief(outsider, A, "k"),
        lambda: provider.get_belief(outsider, A, "missing"),
        lambda: provider.ensure_belief(outsider, A, "k2", CLAIM),
        lambda: provider.list_beliefs(outsider, A),
        lambda: provider.search(outsider, A, "service"),
    ):
        with pytest.raises(ScopeForbidden) as exc:
            op()
        assert "k" not in str(exc.value)  # never reveals existence


def test_scope_id_cannot_smuggle_the_key_separator(provider: BeliefProvider) -> None:
    c = caller("a\x1fb")
    with pytest.raises(ValueError):
        provider.ensure_belief(c, "a\x1fb", "k", CLAIM)

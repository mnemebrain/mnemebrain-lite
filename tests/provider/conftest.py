from __future__ import annotations

from pathlib import Path

import pytest

from mnemebrain_core.provider import BeliefProvider, Caller, CallerClass


@pytest.fixture
def provider(tmp_path: Path) -> BeliefProvider:
    p = BeliefProvider(str(tmp_path / "db"))
    yield p
    p.close()


def caller(
    *scopes: str, cls: CallerClass = CallerClass.AGENT, cid: str = "agent-1"
) -> Caller:
    return Caller(caller_id=cid, caller_class=cls, scopes=frozenset(scopes))


@pytest.fixture
def agent() -> Caller:
    return caller("tenant-a/proj", "tenant-b/proj")

"""Versioned truth calculation.

Each BeliefVersion stores the calculation name, version and every parameter it
used, so the value can be recomputed after the engine changes. Calculation 1 is
the lite engine's Belnap threshold rule, parameterized.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from datetime import datetime
from typing import Any

from mnemebrain_core.models import (
    ATTACK_THRESHOLD,
    DECAY_HALFLIFE,
    SUPPORT_THRESHOLD,
    BeliefType,
    Polarity,
    TruthState,
)
from mnemebrain_core.provider.models import EvidenceRecord

CALC_NAME = "mnemebrain-lite/belnap-threshold"
CALC_VERSION = 1
DECAY_CONFIDENCE_STEP = 0.01


def current_parameters(belief_type: BeliefType) -> dict[str, Any]:
    return {
        "name": CALC_NAME,
        "version": CALC_VERSION,
        "support_threshold": SUPPORT_THRESHOLD,
        "attack_threshold": ATTACK_THRESHOLD,
        "halflife_days": DECAY_HALFLIFE[belief_type],
        "conflict_policy": "surface",
        "decay_confidence_step": DECAY_CONFIDENCE_STEP,
    }


def _effective(e: EvidenceRecord, halflife_days: float, as_of: datetime) -> float:
    if e.withdrawn:
        return 0.0
    if e.time_validity and as_of > e.time_validity:
        return 0.0
    age_days = (as_of - e.recorded_at).total_seconds() / 86400.0
    return e.weight * e.reliability * 0.5 ** (age_days / halflife_days)


def compute(
    records: Iterable[EvidenceRecord], params: dict[str, Any], as_of: datetime
) -> tuple[TruthState, float]:
    """Return (value, confidence) for these evidence revisions at ``as_of``."""
    if params["name"] != CALC_NAME or params["version"] != CALC_VERSION:
        raise ValueError(
            f"unsupported calculation {params['name']} v{params['version']}"
        )
    recs = list(records)
    hl = float(params["halflife_days"])
    support = sum(
        _effective(e, hl, as_of) for e in recs if e.polarity == Polarity.SUPPORTS
    )
    attack = sum(
        _effective(e, hl, as_of) for e in recs if e.polarity == Polarity.ATTACKS
    )
    has_s = support >= params["support_threshold"]
    has_a = attack >= params["attack_threshold"]
    if has_s and has_a:
        value = TruthState.BOTH
    elif has_s:
        value = TruthState.TRUE
    elif has_a:
        value = TruthState.FALSE
    else:
        value = TruthState.NEITHER

    active = [e for e in recs if not e.withdrawn]
    if not active:
        return value, 0.5
    log_odds = 0.0
    for e in active:
        delta = (_effective(e, hl, as_of) - 0.5) * 2
        log_odds += -delta if e.polarity == Polarity.ATTACKS else delta
    return value, round(1.0 / (1.0 + math.exp(-log_odds)), 9)

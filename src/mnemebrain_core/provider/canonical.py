"""Canonical JSON (RFC 8785, JCS) and typed SHA-256 digests.

Python and TypeScript consumers must compute identical digests, so numbers
are serialized with the ECMAScript Number-to-String rules and object keys are
sorted by UTF-16 code units.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any


def _number(x: float) -> str:
    if not math.isfinite(x):
        raise ValueError("canonical JSON cannot represent NaN or Infinity")
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    text = repr(abs(x))
    if "e" in text:
        mantissa, exp_text = text.split("e")
        exp = int(exp_text)
    else:
        mantissa, exp = text, 0
    int_part = mantissa.split(".")[0]
    digits = mantissa.replace(".", "")
    n = len(int_part) + exp  # value = 0.<digits> * 10**n
    stripped = digits.lstrip("0")
    n -= len(digits) - len(stripped)
    digits = stripped.rstrip("0") or "0"
    k = len(digits)
    if k <= n <= 21:
        out = digits + "0" * (n - k)
    elif 0 < n <= 21:
        out = f"{digits[:n]}.{digits[n:]}"
    elif -6 < n <= 0:
        out = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        frac = f".{digits[1:]}" if k > 1 else ""
        out = f"{digits[0]}{frac}e{'+' if e > 0 else '-'}{abs(e)}"
    return sign + out


def canonical_json(value: Any) -> str:
    """Serialize ``value`` as RFC 8785 canonical JSON."""
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonical_json(v) for v in value) + "]"
    if isinstance(value, dict):
        keys = sorted(value, key=lambda k: str(k).encode("utf-16-be"))
        return (
            "{"
            + ",".join(
                f"{json.dumps(str(k), ensure_ascii=False)}:{canonical_json(value[k])}"
                for k in keys
            )
            + "}"
        )
    raise TypeError(f"cannot canonicalize {type(value).__name__}")


def digest(kind: str, value: Any) -> str:
    """Typed digest: ``<kind>:sha256:<hex>`` over the canonical JSON of ``value``."""
    h = hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
    return f"{kind}:sha256:{h}"

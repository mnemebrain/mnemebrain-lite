"""Canonical JSON (RFC 8785) and typed digests."""

from __future__ import annotations

import pytest

from mnemebrain_core.provider.canonical import canonical_json, digest


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.0, "1"),
        (0.1, "0.1"),
        (-0.0, "0"),
        (1e21, "1e+21"),
        (1e20, "100000000000000000000"),
        (1e-7, "1e-7"),
        (0.000001, "0.000001"),
        (123456789.125, "123456789.125"),
        (5e-324, "5e-324"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
        (12, "12"),
        (True, "true"),
        (None, "null"),
    ],
)
def test_numbers_and_literals_follow_ecmascript(value, expected) -> None:
    assert canonical_json(value) == expected


def test_object_keys_sorted_by_utf16_and_no_whitespace() -> None:
    assert canonical_json({"b": 1, "a": [1, "é"], "€": 0, "\U0001f600": 1}) == (
        '{"a":[1,"é"],"b":1,"€":0,"\U0001f600":1}'  # U+20AC sorts before UTF-16 D83D
    )


def test_strings_escape_only_what_json_requires() -> None:
    assert canonical_json('a"\\\n\u0001') == '"a\\"\\\\\\n\\u0001"'


def test_non_finite_numbers_are_rejected() -> None:
    with pytest.raises(ValueError):
        canonical_json(float("nan"))


def test_digest_is_typed_and_stable() -> None:
    d = digest("belief-version", {"b": 1, "a": 2})
    assert d.startswith("belief-version:sha256:")
    assert d == digest("belief-version", {"a": 2, "b": 1})
    assert d != digest("payload", {"a": 2, "b": 1})

"""Hallucination check: does every number in an answer come from the data?

The explainer is told to use only the values it was given. This module checks that it did, with
no model call: each number in the answer must appear in the query result, in the question or in
the retrieved document sections, allowing for rounding, percentages and "1.2 million".

What it catches: invented or mistyped figures, and totals the model computed in its head. What it
does not catch: a right number with a wrong meaning, or a wrong name. It is one signal, cheap
enough to run on every answer and strict enough to gate CI on.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# A number with optional thousands separators and decimals. Spaces only count as separators in
# groups of three ("1 234,50"), so "in 2023 500 orders" stays two numbers.
_NUMBER_RE = re.compile(
    r"(?<![\w.,])\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?(?!\d)"
    r"|(?<![\w.,])\d+(?:[.,]\d+)*"
)
_SCALES = {
    "k": 1e3, "thousand": 1e3, "mille": 1e3,
    "m": 1e6, "million": 1e6, "millions": 1e6,
    "bn": 1e9, "billion": 1e9, "billions": 1e9, "milliard": 1e9, "milliards": 1e9,
}
_SUFFIX_RE = re.compile(r"[ \u00a0\u202f]?(%|percent\b|pour cent\b|[a-z]+)", re.IGNORECASE)


def parse_number(text: str) -> list[tuple[float, int]]:
    """Every reasonable reading of a written number, as (value, decimals).

    "1,234" can be 1234 (English) or 1.234 (French), so both are returned.
    """
    text = re.sub(r"[ \u00a0\u202f]", "", text)
    marks = [c for c in text if c in ".,"]
    if not marks:
        return [(float(text), 0)]
    last = max(text.rfind("."), text.rfind(","))
    whole, decimals = re.sub(r"[.,]", "", text[:last]), text[last + 1:]
    as_decimal = (float(f"{whole}.{decimals}"), len(decimals))
    as_integer = (float(re.sub(r"[.,]", "", text)), 0)
    if len(set(marks)) == 2:  # 1,234.50 or 1.234,50: the last mark is the decimal one
        return [as_decimal]
    if len(marks) > 1:  # 1,234,567
        return [as_integer]
    return [as_decimal, as_integer] if len(decimals) == 3 else [as_decimal]


def numbers_in(text: str) -> list[float]:
    """Every number written in a text, in all its readings."""
    return [value for m in _NUMBER_RE.finditer(text) for value, _ in parse_number(m.group())]


def known_numbers(rows: Iterable[Iterable], texts: Iterable[str] = ()) -> set[float]:
    """The numbers an answer may use: cells, numbers inside text cells, and `texts`."""
    known: set[float] = set()
    for row in rows:
        for cell in row:
            if isinstance(cell, bool) or cell is None:
                continue
            if isinstance(cell, int | float):
                known.add(abs(float(cell)))
            else:
                known.update(numbers_in(str(cell)))
    for text in texts:
        known.update(numbers_in(text))
    return known


def _supported(value: float, decimals: int, scale: float, percent: bool, known: set[float]) -> bool:
    tolerance = 0.5 * 10**-decimals * scale + 1e-6
    target = value * scale
    if any(abs(k - target) <= tolerance for k in known):
        return True
    # a share of 0.1391 may be written 13.91%
    return percent and any(abs(k * 100 - target) <= tolerance for k in known if k <= 1)


def unsupported_numbers(
    answer: str, rows: Iterable[Iterable] = (), texts: Iterable[str] = ()
) -> list[str]:
    """The numbers of `answer` found neither in the rows nor in the texts, as written.

    The number of rows also counts as known ("there are 3 such products").
    """
    rows = [list(r) for r in rows]
    known = known_numbers(rows, texts) | {float(len(rows))}
    missing = []
    for match in _NUMBER_RE.finditer(answer):
        suffix = _SUFFIX_RE.match(answer, match.end())
        word = suffix.group(1).lower() if suffix else ""
        scale = _SCALES.get(word, 1.0)
        percent = word in ("%", "percent", "pour cent")
        readings = parse_number(match.group())
        if not any(_supported(v, d, scale, percent, known) for v, d in readings):
            missing.append(match.group())
    return missing

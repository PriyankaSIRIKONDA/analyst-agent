"""The number-grounding check: what counts as supported by the data."""

import pytest

from analyst_agent.grounding import numbers_in, unsupported_numbers


@pytest.mark.parametrize(
    ("answer", "rows"),
    [
        ("Revenue was 454,421.70 euros.", [[454421.7]]),
        ("Le chiffre d'affaires est de 454 421,70 €.", [[454421.7]]),
        ("Le chiffre d'affaires est de 454\u202f421,7 €.", [[454421.7]]),
        ("Revenue was about 454,422 euros.", [[454421.7]]),
        ("Revenue was 0.45 million euros.", [[454421.7]]),
        ("Revenue was €454k.", [[454421.7]]),
        ("The rate was 13.91%.", [[13.910574875798439]]),
        ("The rate was 13.9 percent.", [[0.13910574875798439]]),
        ("Revenue fell by 1,200.", [[-1200]]),
        ("The best month was November 2023 with 51,000.5.", [["2023-11", 51000.5]]),
        ("The Laptop 14 inch sells best.", [["Laptop 14 inch"]]),
        ("There are 3 such products.", [["a"], ["b"], ["c"]]),
        ("No matching data was found.", []),
    ],
)
def test_supported_answers(answer, rows):
    assert unsupported_numbers(answer, rows) == []


@pytest.mark.parametrize(
    ("answer", "rows", "missing"),
    [
        ("Revenue was 455,421.70 euros.", [[454421.7]], ["455,421.70"]),
        ("Germany has 70 customers, up 12% on last year.", [["Germany", 70]], ["12"]),
        ("In total, 131 customers.", [["Italy", 61], ["Germany", 70]], ["131"]),
        ("Revenue was 0.6 million euros.", [[454421.7]], ["0.6"]),
        ("The rate was 45%.", [[45_000.0]], ["45"]),
    ],
)
def test_invented_numbers_are_reported(answer, rows, missing):
    assert unsupported_numbers(answer, rows) == missing


def test_question_and_documents_count_as_sources():
    answer = "VIP customers spent at least 5000 euros; there were 8 in 2024."
    texts = ["How many VIPs in 2024?", "lifetime revenue is at least 5000 euros"]
    assert unsupported_numbers(answer, [[8]], texts) == []
    assert unsupported_numbers(answer, [[8]]) == ["5000", "2024"]


def test_numbers_glued_to_words_are_not_numbers():
    assert numbers_in("order d14 and Q3") == []
    assert numbers_in("in 2023 500 orders") == [2023.0, 500.0]

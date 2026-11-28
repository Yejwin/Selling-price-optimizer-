"""Tests for the official fee-page parser (rule-text grammar, including typos seen on the page)."""
import pytest

from src import fee_page_parser as fp


@pytest.mark.parametrize("line, expected", [
    ("0.00% for item price <= 1,000", (0.0, None, 1000.0)),
    ("8.50% for item price > 1,000", (8.5, 1000.0, None)),
    ("5.00% for item price > 1,000 and <= 50,000", (5.0, 1000.0, 50000.0)),
    ("5.00%", (5.0, None, None)),
    # typos present on the real page:
    ("0 .00% for item price <= 1,000", (0.0, None, 1000.0)),
    ("7.50% for item price > 1,000and <= 5,000", (7.5, 1000.0, 5000.0)),
    ("13.50 % for item price > 20,000", (13.5, 20000.0, None)),
    ("9.00% for item price >19,000 and <=49000", (9.0, 19000.0, 49000.0)),
    ("00.00%for item price > 500 and <= 1,000", (0.0, 500.0, 1000.0)),
])
def test_parse_rule_line(line, expected):
    assert fp.parse_rule_line(line) == expected


def test_lines_to_bands_builds_contiguous_bands():
    bands = fp.lines_to_bands([
        "0.00% for item price <= 300",
        "5.00% for item price > 300 and <= 1,000",
        "17.00% for item price > 1,000",
    ])
    assert bands == [{"up_to": 300.0, "pct": 0.0}, {"up_to": 1000.0, "pct": 5.0}, {"up_to": None, "pct": 17.0}]


def test_lines_to_bands_rejects_gaps():
    with pytest.raises(ValueError):
        fp.lines_to_bands(["0.00% for item price <= 300", "5.00% for item price > 500"])


def test_split_dated_versions_keeps_both():
    v = fp.split_dated_versions([
        "0.00% for item price <= 1,000", "3.00% for item price > 1,000", "(Until June 9,2026)",
        "0.00% for item price <= 1,000", "7.00% for item price > 1,000", "(From June 10,2026)",
    ])
    assert set(v) == {"until June 9,2026", "from June 10,2026"}
    assert v["from June 10,2026"][1].startswith("7.00%")


def test_norm_name_ignores_accents_case_punctuation():
    assert fp.norm_name("Baby and Kids-Furniture and Home Décor") == fp.norm_name("baby & kids furniture and home decor")

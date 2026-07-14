from __future__ import annotations

from types import SimpleNamespace

from scripts.audit_m1933_semantic_budget_frontier import (
    parse_budget_ratios,
    ratio_key,
    target_postings,
)


def test_parse_budget_ratios_requires_m1931_baseline() -> None:
    assert parse_budget_ratios('1,1.25,full') == (1.0, 1.25, None)


def test_ratio_key_distinguishes_full_support() -> None:
    assert ratio_key(1.25) == 'b1.25'
    assert ratio_key(None) == 'full'


def test_target_postings_caps_at_full_semantic_support() -> None:
    surface = SimpleNamespace(
        lexical_documents=SimpleNamespace(nnz=100),
        semantic_documents=SimpleNamespace(nnz=130),
    )
    assert target_postings(surface, 1.0) == 100
    assert target_postings(surface, 1.5) == 130
    assert target_postings(surface, None) == 130

from __future__ import annotations

import numpy as np

import scripts.audit_m1945_all_source_selector_canary as audit


def test_ranked_dimensions_is_score_first_and_id_stable() -> None:
    dimensions = np.asarray([7, 3, 9, 1], dtype=np.int64)
    scores = np.asarray([0.5, 0.5, np.nan, 0.9])
    ranked = audit.ranked_dimensions(dimensions, scores)
    assert ranked.tolist() == [1, 3, 7, 9]


def test_budget_counts_measure_target_and_harm() -> None:
    counts = audit.empty_budget_counts()
    audit.update_budget_counts(
        counts,
        np.asarray([2, 3, 4, 5]),
        budget=3,
        targets={2, 8},
        harms={4, 9},
    )
    result = audit.summarize_budget(
        counts,
        residual_queries=1,
        target_assignments=2,
        harm_assignments=2,
    )
    assert result['target_recall'] == 0.5
    assert result['harm_recall'] == 0.5
    assert result['any_target_query_rate'] == 1.0
    assert result['any_harm_query_rate'] == 1.0


def make_row(
    *,
    target8: int,
    harm8: int,
    target64: int,
    harm64: int,
) -> dict[str, object]:
    residual = 20
    target_assignments = 160
    harm_assignments = 160
    budgets = {}
    for budget, target_hits, harm_hits in (
        (8, target8, harm8),
        (64, target64, harm64),
    ):
        selector = audit.summarize_budget(
            {
                'any_harm_queries': int(harm_hits > 0),
                'any_target_queries': 20,
                'harm_hits': harm_hits,
                'selected': budget * residual,
                'target_hits': target_hits,
            },
            residual_queries=residual,
            target_assignments=target_assignments,
            harm_assignments=harm_assignments,
        )
        proposal = audit.summarize_budget(
            {
                'any_harm_queries': 1,
                'any_target_queries': 5,
                'harm_hits': 1,
                'selected': budget * residual,
                'target_hits': max(1, target_hits // 4),
            },
            residual_queries=residual,
            target_assignments=target_assignments,
            harm_assignments=harm_assignments,
        )
        budgets[str(budget)] = {
            'proposal': proposal,
            'selector': selector,
        }
    return {
        'budgets': budgets,
        'counters': {'residual_queries': residual},
        'finite_scores': True,
        'harm_assignments': harm_assignments,
        'target_assignments': target_assignments,
    }


def test_build_gates_authorizes_strong_all_source_ranking() -> None:
    rows = {
        name: make_row(
            target8=32,
            harm8=1,
            target64=100,
            harm64=8,
        )
        for name in ('a', 'b', 'c', 'd')
    }
    gates = audit.build_gates(
        rows,
        minimum_datasets=4,
        minimum_residual_queries_per_dataset=8,
    )
    assert gates['authorize_native_replay'] is True


def test_build_gates_rejects_row_harm() -> None:
    rows = {
        name: make_row(
            target8=32,
            harm8=1,
            target64=100,
            harm64=8,
        )
        for name in ('a', 'b', 'c', 'd')
    }
    rows['d'] = make_row(
        target8=32,
        harm8=12,
        target64=100,
        harm64=40,
    )
    gates = audit.build_gates(
        rows,
        minimum_datasets=4,
        minimum_residual_queries_per_dataset=8,
    )
    assert gates['authorize_native_replay'] is False
    assert gates['checks']['top8_harm_recall_per_dataset'] is False

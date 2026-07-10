from __future__ import annotations

import sys
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from prepare_m1518_splare_df_flops_data import (  # noqa: E402
    collect_records,
    normalize_row,
)


def source_row(query: str) -> dict:
    return {
        'query': query,
        'pos': [f'{query} positive'],
        'pos_scores': [10.0],
        'neg': [f'{query} negative {index}' for index in range(10)],
        'neg_scores': [float(index) for index in range(10)],
    }


def test_normalize_row_is_deterministic_and_aligned() -> None:
    row = source_row('query one')
    first = normalize_row(row, n_negs=4, seed=1518)
    second = normalize_row(row, n_negs=4, seed=1518)

    assert first == second
    assert first is not None
    assert len(first['negs']) == 4
    for negative, score in zip(
        first['negs'],
        first['neg_scores'],
        strict=True,
    ):
        assert negative.endswith(str(int(score)))


def test_collect_records_deduplicates_queries() -> None:
    rows = [source_row('a'), source_row('a'), source_row('b')]
    records, scanned = collect_records(
        rows,
        required=2,
        n_negs=2,
        seed=1518,
    )

    assert scanned == 3
    assert [row['query'] for row in records] == ['a', 'b']


def test_normalize_row_rejects_incomplete_teacher_data() -> None:
    row = source_row('query')
    row['neg_scores'] = [1.0]

    assert normalize_row(row, n_negs=2, seed=1518) is None

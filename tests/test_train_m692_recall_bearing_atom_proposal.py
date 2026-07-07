from argparse import Namespace

from scripts.train_m692_recall_bearing_atom_proposal import is_recall_bearing
from scripts.train_m692_recall_bearing_atom_proposal import limit_oracle_rows
from scripts.train_m692_recall_bearing_atom_proposal import rewrite_oracle_rows_for_target
from scripts.train_m692_recall_bearing_atom_proposal import target_density_stats


def oracle_row(
    *,
    accepted: bool,
    dataset: str = 'nfcorpus',
    query_id: str = 'q1',
    recall: float = 0.2,
    top95: float = 1.0,
) -> dict:
    return {
        'baseline': {
            'metrics': {
                'candidate_upper_bound': 0.5,
                'map_at_100': 0.1,
                'mrr_at_20': 0.1,
                'ndcg_at_10': 0.1,
                'recall_at_100': 0.1,
            },
        },
        'dataset': dataset,
        'query_id': query_id,
        'rank_safe_oracle': {
            'accepted': accepted,
            'metrics': {
                'candidate_upper_bound': 0.5,
                'map_at_100': 0.1,
                'mrr_at_20': 0.1,
                'ndcg_at_10': 0.1,
                'recall_at_100': recall,
            },
            'top95_overlap': top95,
            'variant': 'append8_s0.03_shared1.15',
        },
    }


def args() -> Namespace:
    return Namespace(
        holdout_bucket=0,
        metric_tolerance=1.0e-12,
        split_buckets=5,
        top95_floor=0.997,
    )


def test_is_recall_bearing_requires_acceptance_recall_and_top95() -> None:
    assert is_recall_bearing(
        oracle_row(accepted=True, recall=0.2, top95=1.0),
        tolerance=1.0e-12,
        top95_floor=0.997,
    )
    assert not is_recall_bearing(
        oracle_row(accepted=True, recall=0.1, top95=1.0),
        tolerance=1.0e-12,
        top95_floor=0.997,
    )
    assert not is_recall_bearing(
        oracle_row(accepted=False, recall=0.2, top95=1.0),
        tolerance=1.0e-12,
        top95_floor=0.997,
    )
    assert not is_recall_bearing(
        oracle_row(accepted=True, recall=0.2, top95=0.9),
        tolerance=1.0e-12,
        top95_floor=0.997,
    )


def test_rewrite_oracle_rows_for_recall_mode_masks_non_recall_rows() -> None:
    rows = [
        oracle_row(accepted=True, query_id='q1', recall=0.2),
        oracle_row(accepted=True, query_id='q2', recall=0.1),
        oracle_row(accepted=False, query_id='q3', recall=0.2),
    ]

    rewritten = rewrite_oracle_rows_for_target(
        rows,
        mode='rank_safe_recall',
        tolerance=1.0e-12,
        top95_floor=0.997,
    )

    assert rewritten[0]['rank_safe_oracle']['accepted']
    assert not rewritten[1]['rank_safe_oracle']['accepted']
    assert not rewritten[2]['rank_safe_oracle']['accepted']


def test_target_density_stats_counts_mode_targets() -> None:
    rows = [
        oracle_row(accepted=True, query_id='q1', recall=0.2),
        oracle_row(accepted=True, query_id='q2', recall=0.1),
        oracle_row(accepted=False, query_id='q3', recall=0.2),
    ]

    stats = target_density_stats(args(), rows, mode='rank_safe_recall')

    assert stats['counts']['rows'] == 3
    assert stats['counts']['rank_safe_accepted_rows'] == 2
    assert stats['counts']['rank_safe_recall_rows'] == 1
    assert stats['counts']['target_rows'] == 1


def test_limit_oracle_rows_prefers_positive_rows() -> None:
    rows = [
        oracle_row(accepted=False, query_id='n1'),
        oracle_row(accepted=True, query_id='p1'),
        oracle_row(accepted=False, query_id='n2'),
        oracle_row(accepted=True, query_id='p2'),
    ]

    limited = limit_oracle_rows(rows, limit=2)

    assert [row['query_id'] for row in limited] == ['p1', 'p2']

from argparse import Namespace

from scripts.train_m687_metric_aware_atom_gate import label_stats
from scripts.train_m687_metric_aware_atom_gate import metric_safe_label


def args() -> Namespace:
    return Namespace(
        metric_tolerance=1.0e-9,
        mrr_floor=-5.0e-5,
        ndcg_floor=-5.0e-5,
        top95_floor=0.997,
    )


def row(
    *,
    cub: float = 1.0,
    map100: float = 1.0,
    mrr20: float = 1.0,
    ndcg10: float = 1.0,
    recall100: float = 1.0,
    top95: float = 1.0,
) -> dict:
    return {
        'metrics': {
            'candidate_upper_bound': cub,
            'map_at_100': map100,
            'mrr_at_20': mrr20,
            'ndcg_at_10': ndcg10,
            'recall_at_100': recall100,
        },
        'top95_overlap': top95,
    }


def test_metric_safe_label_accepts_non_regression() -> None:
    label, reasons = metric_safe_label(
        args=args(),
        baseline_row=row(),
        candidate_row=row(cub=1.01, map100=1.001, recall100=1.002),
    )

    assert label == 1
    assert reasons == []


def test_metric_safe_label_rejects_cub_and_rank_drop() -> None:
    label, reasons = metric_safe_label(
        args=args(),
        baseline_row=row(),
        candidate_row=row(cub=0.99, ndcg10=0.99, top95=0.9),
    )

    assert label == 0
    assert 'cub_drop' in reasons
    assert 'ndcg_drop' in reasons
    assert 'top95_drop' in reasons


def test_label_stats_counts_reasons() -> None:
    stats = label_stats([
        {'label': 1, 'label_reasons': []},
        {'label': 0, 'label_reasons': ['cub_drop', 'map_drop']},
        {'label': 0, 'label_reasons': ['cub_drop']},
    ])

    assert stats['positive_rows'] == 1
    assert stats['negative_rows'] == 2
    assert stats['reason_counts']['cub_drop'] == 2

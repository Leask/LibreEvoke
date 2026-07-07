from argparse import Namespace

import pytest

from scripts.evaluate_p1_native_atoms_pg import QueryAtoms
from scripts.train_m682_balanced_generated_posting_compiler import AtomCompiler
from scripts.train_m682_balanced_generated_posting_compiler import aggregate_dataset_rows
from scripts.train_m682_balanced_generated_posting_compiler import apply_model
from scripts.train_m682_balanced_generated_posting_compiler import balanced_train_events
from scripts.train_m682_balanced_generated_posting_compiler import best_result
from scripts.train_m682_balanced_generated_posting_compiler import interpretation


def metric_summary(
    *,
    count: int,
    recall: float,
    top95: float = 1.0,
    cub: float = 1.0,
) -> dict[str, float]:
    return {
        'candidate_upper_bound': cub,
        'map_at_100': recall / 2.0,
        'mean_top95_overlap': top95,
        'mrr_at_20': recall / 4.0,
        'ndcg_at_10': recall / 3.0,
        'query_count': count,
        'recall_at_100': recall,
    }


def dataset_surface(
    *,
    baseline: dict[str, float],
    model: dict[str, float],
) -> dict[str, object]:
    m674 = metric_summary(
        count=int(baseline['query_count']),
        recall=float(baseline['recall_at_100']),
    )
    return {
        'baseline': baseline,
        'm674': {
            'delta_vs_baseline': {
                key: 0.0 for key in (
                    'candidate_upper_bound',
                    'map_at_100',
                    'mrr_at_20',
                    'ndcg_at_10',
                    'recall_at_100',
                )
            },
            'summary': m674,
        },
        'variants': [{
            'delta_vs_baseline': {
                'candidate_upper_bound': (
                    model['candidate_upper_bound']
                    - baseline['candidate_upper_bound']
                ),
                'map_at_100': model['map_at_100'] - baseline['map_at_100'],
                'mrr_at_20': model['mrr_at_20'] - baseline['mrr_at_20'],
                'ndcg_at_10': model['ndcg_at_10'] - baseline['ndcg_at_10'],
                'recall_at_100': (
                    model['recall_at_100'] - baseline['recall_at_100']
                ),
            },
            'delta_vs_m674': {},
            'summary': model,
            'variant': 'm682_model',
        }],
    }


def test_balanced_train_events_uses_train_split_and_caps() -> None:
    grouped = {
        'nfcorpus': {
            'q1': [
                {
                    'positive_doc_features': {'bm25_rank': 3, 'fused_rank': 5},
                    'positive_doc_id': 'd1',
                    'query_id': 'q1',
                    'split': 'train',
                },
                {
                    'positive_doc_features': {'bm25_rank': 1, 'fused_rank': 2},
                    'positive_doc_id': 'd2',
                    'query_id': 'q1',
                    'split': 'holdout',
                },
                {
                    'positive_doc_features': {'bm25_rank': 2, 'fused_rank': 4},
                    'positive_doc_id': 'd3',
                    'query_id': 'q1',
                    'split': 'train',
                },
            ],
            'q2': [
                {
                    'positive_doc_features': {'bm25_rank': 1, 'fused_rank': 1},
                    'positive_doc_id': 'd4',
                    'query_id': 'q2',
                    'split': 'train',
                },
            ],
        },
    }

    selected = balanced_train_events(
        grouped,
        max_per_dataset=2,
        max_per_query=1,
    )

    assert set(selected['nfcorpus']) == {'q1', 'q2'}
    assert selected['nfcorpus']['q1'][0]['positive_doc_id'] == 'd3'
    assert selected['nfcorpus']['q2'][0]['positive_doc_id'] == 'd4'


def test_apply_model_preserves_original_atoms_before_expansions() -> None:
    args = Namespace(
        append_count=2,
        expansion_scale=0.1,
        max_query_atoms=4,
        source_query_head=2,
    )
    query = QueryAtoms(
        atom_ids=[10, 20],
        atom_impacts=[1.0, -2.0],
        query_id='q1',
        text='demo',
    )
    model = AtomCompiler(
        boosts={10: 1.5},
        expansion_rules={
            10: [(30, 2.0), (20, 100.0)],
            20: [(40, -3.0)],
        },
        strength=0.01,
    )

    result = apply_model(args=args, model=model, query=query)

    assert result.atom_ids == [20, 10, 40, 30]
    assert result.atom_impacts == [-2.0, 1.5, -0.6000000000000001, 0.2]


def test_aggregate_dataset_rows_weights_by_query_count() -> None:
    rows = [
        {
            'full': dataset_surface(
                baseline=metric_summary(count=1, recall=0.2),
                model=metric_summary(count=1, recall=0.4, top95=0.8),
            ),
        },
        {
            'full': dataset_surface(
                baseline=metric_summary(count=3, recall=0.6),
                model=metric_summary(count=3, recall=0.8, top95=1.0),
            ),
        },
    ]

    surface = aggregate_dataset_rows(rows, surface_name='full')

    assert surface['baseline']['query_count'] == 4
    assert surface['baseline']['recall_at_100'] == pytest.approx(0.5)
    assert surface['variants'][0]['summary']['recall_at_100'] == pytest.approx(0.7)
    assert surface['variants'][0]['summary']['mean_top95_overlap'] == pytest.approx(
        0.95,
    )


def test_best_result_prefers_holdout_recall_then_full_recall() -> None:
    def result(strength: float, holdout_delta: float, full_delta: float) -> dict:
        full_baseline = metric_summary(count=1, recall=0.5)
        holdout_baseline = metric_summary(count=1, recall=0.5)
        full_model = metric_summary(count=1, recall=0.5 + full_delta)
        holdout_model = metric_summary(count=1, recall=0.5 + holdout_delta)
        return {
            'strength': strength,
            'surfaces': {
                'full': dataset_surface(
                    baseline=full_baseline,
                    model=full_model,
                ),
                'holdout': dataset_surface(
                    baseline=holdout_baseline,
                    model=holdout_model,
                ),
            },
        }

    best = best_result([
        result(0.01, holdout_delta=0.01, full_delta=0.03),
        result(0.02, holdout_delta=0.02, full_delta=0.01),
    ])

    assert best is not None
    assert best['strength'] == 0.02


def test_interpretation_rejects_candidate_upper_bound_drop() -> None:
    baseline = metric_summary(count=2, recall=0.5, cub=0.8)
    model = metric_summary(count=2, recall=0.6, cub=0.7)
    payload = {
        'best_result': {
            'strength': 0.01,
            'surfaces': {
                'full': dataset_surface(baseline=baseline, model=model),
                'holdout': dataset_surface(
                    baseline=baseline,
                    model=metric_summary(count=2, recall=0.6, cub=0.8),
                ),
            },
        },
        'results': [],
    }

    assert 'candidate upper bound drops' in interpretation(payload)

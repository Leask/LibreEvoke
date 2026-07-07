from argparse import Namespace

from scripts.evaluate_p1_native_atoms_pg import QueryAtoms
from scripts.train_m684_query_local_safe_selector import aggregate_dataset_rows
from scripts.train_m684_query_local_safe_selector import fused_score_at
from scripts.train_m684_query_local_safe_selector import gate_eval_stats
from scripts.train_m684_query_local_safe_selector import oracle_label
from scripts.train_m684_query_local_safe_selector import query_atom_features
from scripts.train_m684_query_local_safe_selector import split_for_query
from scripts.train_m684_query_local_safe_selector import summarize_source_rows
from scripts.train_m684_query_local_safe_selector import train_gate


def metric_row(recall: float, *, applied: bool = False) -> dict:
    return {
        'gate_applied': applied,
        'gate_score': 0.7 if applied else 0.2,
        'metrics': {
            'candidate_upper_bound': recall + 0.1,
            'map_at_100': recall / 2.0,
            'mrr_at_20': recall / 4.0,
            'ndcg_at_10': recall / 3.0,
            'recall_at_100': recall,
        },
        'query_id': 'q',
        'top95_overlap': 0.98,
    }


def test_query_atom_features_reports_signed_shape() -> None:
    query = QueryAtoms(
        atom_ids=[1, 2, 3],
        atom_impacts=[1.0, -2.0, 3.0],
        query_id='q1',
        text='demo',
    )

    features = query_atom_features(query)

    assert features['atom_abs_max'] == 3.0
    assert features['atom_abs_mean'] == 2.0
    assert features['query_negative_share'] == 1 / 3
    assert features['query_positive_share'] == 2 / 3


def test_fused_score_at_uses_rank_then_position_fallback() -> None:
    rows = [
        {'fused_rank': 2, 'score': 20.0},
        {'fused_rank': 1, 'score': 10.0},
    ]

    assert fused_score_at(rows, 1) == 10.0
    assert fused_score_at(rows, 3) == 0.0


def test_oracle_label_uses_rank_safe_acceptance() -> None:
    assert oracle_label({'rank_safe_oracle': {'accepted': True}}) == 1
    assert oracle_label({'rank_safe_oracle': {'accepted': False}}) == 0


def test_split_for_query_is_stable() -> None:
    args = Namespace(split_buckets=5, holdout_bucket=0)

    left = split_for_query(args, dataset='nfcorpus', query_id='q1')
    right = split_for_query(args, dataset='nfcorpus', query_id='q1')

    assert left == right
    assert left in {'train', 'holdout'}


def test_train_gate_and_eval_stats_separate_simple_rows() -> None:
    rows = []
    names = (
        'atom_abs_max',
        'atom_abs_mean',
        'atom_abs_sum_log',
        'atom_count_log',
        'bm25_pool_score_log_max',
        'bm25_pool_score_log_mean',
        'fused_gap_95_101',
        'fused_gap_100_101',
        'fused_score_100',
        'fused_score_101',
        'pool_size_log',
        'query_negative_share',
        'query_positive_share',
        'selector_margin_1_2',
        'selector_score_max',
        'selector_score_mean',
        'top_candidate_shared_atoms',
        'top_source_count',
    )
    for label in (0, 1, 0, 1):
        rows.append({
            'features': {
                name: float(label) if name == 'selector_score_max' else 0.0
                for name in names
            },
            'label': label,
        })

    model, stats = train_gate(rows, threshold=0.5, threshold_mode='fixed')
    eval_stats = gate_eval_stats(model, rows)

    assert stats['positive_rows'] == 2
    assert eval_stats['auc'] == 1.0
    assert eval_stats['recall'] == 1.0


def test_aggregate_dataset_rows_weights_sources() -> None:
    first = {
        'full': summarize_source_rows({
            'baseline': [metric_row(0.2)],
            'selector_expansion_gate': [metric_row(0.4, applied=True)],
        }),
    }
    second = {
        'full': summarize_source_rows({
            'baseline': [metric_row(0.6), metric_row(0.8)],
            'selector_expansion_gate': [
                metric_row(0.7, applied=False),
                metric_row(0.9, applied=True),
            ],
        }),
    }

    surface = aggregate_dataset_rows([first, second], surface_name='full')

    assert surface['baseline']['query_count'] == 3
    assert round(surface['baseline']['recall_at_100'], 6) == 0.533333
    gated = surface['sources']['selector_expansion_gate']['summary']
    assert round(gated['recall_at_100'], 6) == 0.666667
    assert round(gated['gate_apply_rate'], 6) == 0.666667

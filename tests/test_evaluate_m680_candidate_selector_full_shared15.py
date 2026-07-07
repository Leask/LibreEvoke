from scripts.evaluate_m680_candidate_selector_full_shared15 import interpretation
from scripts.evaluate_m680_candidate_selector_full_shared15 import query_ids_for_dataset
from scripts.evaluate_m680_candidate_selector_full_shared15 import query_rows_summary
from scripts.evaluate_p1_native_atoms_pg import QueryAtoms


def test_query_ids_for_dataset_uses_qrels_and_query_intersection() -> None:
    qrels = {
        'q2': {'d1': 1.0},
        'q1': {'d2': 1.0},
        'missing': {'d3': 1.0},
    }
    queries = {
        'q1': QueryAtoms(atom_ids=[], atom_impacts=[], query_id='q1', text='a'),
        'q2': QueryAtoms(atom_ids=[], atom_impacts=[], query_id='q2', text='b'),
    }

    assert query_ids_for_dataset(
        limit_queries=0,
        qrels=qrels,
        queries=queries,
    ) == ['q1', 'q2']
    assert query_ids_for_dataset(
        limit_queries=1,
        qrels=qrels,
        queries=queries,
    ) == ['q1']


def test_query_rows_summary_aggregates_native_metrics() -> None:
    rows = [
        {
            'metrics': {
                'candidate_upper_bound': 1.0,
                'map_at_100': 0.2,
                'mrr_at_20': 0.3,
                'ndcg_at_10': 0.4,
                'recall_at_100': 0.5,
            },
            'top95_overlap': 1.0,
        },
        {
            'metrics': {
                'candidate_upper_bound': 0.5,
                'map_at_100': 0.4,
                'mrr_at_20': 0.5,
                'ndcg_at_10': 0.6,
                'recall_at_100': 0.7,
            },
            'top95_overlap': 0.8,
        },
    ]

    summary = query_rows_summary(rows)

    assert summary['query_count'] == 2
    assert summary['recall_at_100'] == 0.6
    assert summary['map_at_100'] == 0.30000000000000004
    assert summary['mean_top95_overlap'] == 0.9
    assert summary['target_hit_at_100'] == 0.0


def test_interpretation_rejects_selector_below_reference() -> None:
    payload = {
        'surface': {
            'variants': [
                {
                    'delta_vs_baseline': {
                        'map_at_100': 0.02,
                        'recall_at_100': 0.02,
                    },
                    'summary': {
                        'mean_top95_overlap': 0.99,
                    },
                    'variant': 'm678_bm25_reference',
                },
                {
                    'delta_vs_baseline': {
                        'map_at_100': 0.01,
                        'recall_at_100': 0.03,
                    },
                    'summary': {
                        'mean_top95_overlap': 0.99,
                    },
                    'variant': 'm679_selector',
                },
            ],
        },
    }

    assert 'Do not promote' in interpretation(payload)

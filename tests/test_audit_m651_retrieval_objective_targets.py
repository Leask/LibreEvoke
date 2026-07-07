import argparse
import json

from scripts.audit_m651_retrieval_objective_targets import analyze


def write_json(path, payload):
    path.write_text(json.dumps(payload), encoding='utf-8')


def test_analyze_combines_first_and_second_stage_signals(tmp_path) -> None:
    m640 = {
        'trace': [
            {
                'epoch': 1,
                'gate': {
                    'all_gate': {
                        'deltas': {
                            'dense_overlap_at_100': 0.0,
                            'map_at_100': 0.0,
                            'mrr_at_20': 0.0,
                            'ndcg_at_10': 0.0,
                            'recall_at_100': 0.0,
                        },
                    },
                    'boundary_gate': {
                        'deltas': {
                            'dense_overlap_at_100': 0.0,
                            'map_at_100': 0.0,
                            'mrr_at_20': 0.0,
                            'ndcg_at_10': 0.0,
                            'recall_at_100': 0.0,
                        },
                    },
                    'status': 'smoke_gate_failed',
                },
                'global_step': 10,
            },
            {
                'epoch': 2,
                'gate': {
                    'all_gate': {
                        'deltas': {
                            'dense_overlap_at_100': 0.001,
                            'map_at_100': 0.002,
                            'mrr_at_20': 0.0,
                            'ndcg_at_10': 0.003,
                            'recall_at_100': 0.004,
                        },
                    },
                    'boundary_gate': {
                        'deltas': {
                            'dense_overlap_at_100': 0.0,
                            'map_at_100': -0.001,
                            'mrr_at_20': 0.0,
                            'ndcg_at_10': -0.002,
                            'recall_at_100': 0.01,
                        },
                    },
                    'status': 'smoke_gate_failed',
                },
                'global_step': 20,
            },
        ],
    }
    m646 = {
        'best_result': {
            'candidate': {
                'promotion_counts': {
                    'top100_positive_displaced': 1,
                    'under_ranked_positive_promoted': 3,
                },
            },
            'dataset_recall_deltas': {
                'fiqa': 0.05,
                'nfcorpus': 0.01,
            },
            'deltas': {
                'map_at_100': 0.001,
                'mrr_at_20': 0.0,
                'ndcg_at_10': 0.0,
                'recall_at_100': 0.004,
            },
        },
    }
    m650 = {
        'best_result': {
            'candidate': {
                'promotion_counts': {
                    'top100_positive_displaced': 2,
                    'under_ranked_positive_promoted': 5,
                },
            },
            'dataset_recall_deltas': {
                'scidocs': 0.02,
                'nfcorpus': 0.01,
            },
            'dataset_recall_deltas_vs_m646': {
                'fiqa': -0.05,
                'scidocs': 0.02,
            },
            'deltas': {
                'map_at_100': 0.002,
                'mrr_at_20': 0.0,
                'ndcg_at_10': 0.0,
                'recall_at_100': 0.002,
            },
            'deltas_vs_m646': {
                'map_at_100': 0.001,
                'mrr_at_20': 0.0,
                'ndcg_at_10': 0.0,
                'recall_at_100': -0.002,
            },
        },
    }
    m640_path = tmp_path / 'm640.json'
    m646_path = tmp_path / 'm646.json'
    m650_path = tmp_path / 'm650.json'
    write_json(m640_path, m640)
    write_json(m646_path, m646)
    write_json(m650_path, m650)

    payload = analyze(argparse.Namespace(
        m640_json=m640_path,
        m646_json=m646_path,
        m650_json=m650_path,
    ))

    assert payload['m640_best_epoch']['epoch'] == 2
    assert payload['signal_overlap']['shared_positive_datasets'] == ['nfcorpus']
    assert payload['signal_overlap']['m646_only_positive_datasets'] == ['fiqa']
    assert payload['signal_overlap']['m650_only_positive_datasets'] == ['scidocs']
    assert payload['signal_overlap']['m650_negative_vs_m646_datasets'] == ['fiqa']
    assert 'M652' in payload['next_step']

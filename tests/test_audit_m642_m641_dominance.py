import argparse
import json

from scripts.audit_m642_m641_dominance import analyze_run
from scripts.audit_m642_m641_dominance import positive_share
from scripts.audit_m642_m641_dominance import run


def replay_payload(
    *,
    recall_delta: float,
    map_delta: float,
    dataset_deltas: dict[str, float],
) -> dict:
    return {
        'best_result': {
            'candidate': {
                'promotion_counts': {
                    'baseline_positive_top100': 10,
                    'candidate_positive_top100': 14,
                    'top100_positive_displaced': 2,
                    'under_ranked_positive_promoted': 6,
                    'under_ranked_positive_total': 20,
                },
            },
            'dataset_recall_deltas': dataset_deltas,
            'deltas': {
                'map_at_100': map_delta,
                'mrr_at_20': 0.0,
                'ndcg_at_10': 0.0,
                'recall_at_100': recall_delta,
            },
            'gate_status': 'offline_gate_passed',
            'model_blend_alpha': 0.1,
            'preserve_top_k': 95,
            'rerank_max_rank': 300,
        },
    }


def base_args(tmp_path):
    return argparse.Namespace(
        dataset_regression_threshold=0.001,
        m629_reference_map_delta=0.000078,
        m629_reference_recall_delta=0.001923,
        max_positive_dataset_share=0.75,
        output_json=None,
        output_md=None,
        output_root=tmp_path,
        promotion_recall_threshold=0.005,
        run=None,
    )


def test_positive_share_reports_concentration() -> None:
    payload = positive_share({
        'a': 0.03,
        'b': 0.01,
        'c': -0.01,
        'd': 0.0,
    })

    assert payload['max_positive_dataset'] == 'a'
    assert payload['positive_dataset_count'] == 2
    assert payload['max_positive_share'] == 0.75


def test_analyze_run_rejects_dominance_limited_breakthrough(tmp_path) -> None:
    args = base_args(tmp_path)
    replay = replay_payload(
        recall_delta=0.0045,
        map_delta=0.00013,
        dataset_deltas={
            'fiqa': 0.052,
            'nfcorpus': 0.005,
            'msmarco': -0.002,
        },
    )

    audit = analyze_run('validation', tmp_path / 'x.json', replay, args)

    assert audit['beats_m629_reference'] is True
    assert audit['promotion_ready'] is False
    assert audit['status'] == 'capacity_breakthrough_not_promotion_ready'
    assert audit['major_regressions'] == {'msmarco': -0.002}


def test_analyze_run_accepts_promotion_ready_shape(tmp_path) -> None:
    args = base_args(tmp_path)
    replay = replay_payload(
        recall_delta=0.006,
        map_delta=0.0002,
        dataset_deltas={
            'a': 0.003,
            'b': 0.002,
            'c': 0.001,
        },
    )

    audit = analyze_run('ready', tmp_path / 'x.json', replay, args)

    assert audit['dominance_passed'] is True
    assert audit['promotion_ready'] is True
    assert audit['status'] == 'promotion_ready'


def test_run_writes_m642_audit_outputs(tmp_path) -> None:
    first = tmp_path / 'first.json'
    second = tmp_path / 'second.json'
    first.write_text(json.dumps(replay_payload(
        recall_delta=0.004,
        map_delta=0.0001,
        dataset_deltas={'fiqa': 0.05, 'msmarco': -0.002},
    )), encoding='utf-8')
    second.write_text(json.dumps(replay_payload(
        recall_delta=0.006,
        map_delta=0.0002,
        dataset_deltas={'a': 0.003, 'b': 0.002, 'c': 0.001},
    )), encoding='utf-8')

    payload = run(argparse.Namespace(
        dataset_regression_threshold=0.001,
        m629_reference_map_delta=0.000078,
        m629_reference_recall_delta=0.001923,
        max_positive_dataset_share=0.75,
        output_json=None,
        output_md=None,
        output_root=tmp_path / 'out',
        promotion_recall_threshold=0.005,
        run=[('first', first), ('second', second)],
    ))

    assert payload['status'] == 'promotion_ready'
    assert payload['best_audit']['label'] == 'second'
    assert (tmp_path / 'out' / 'm642_m641_dominance_audit.json').exists()
    assert (tmp_path / 'out' / 'm642_m641_dominance_audit.md').exists()

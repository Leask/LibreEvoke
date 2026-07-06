import argparse
import json

from scripts.probe_m619_windowed_admission import AdmissionConfig
from scripts.probe_m619_windowed_admission import admitted_ranked
from scripts.probe_m619_windowed_admission import run
from scripts.train_m617_recovery_ranker import FEATURES


class ScoreByP1:
    def decision_function(self, matrix):
        return matrix[:, FEATURES.index('p1_score')]


def test_admitted_ranked_preserves_head_and_admits_from_window() -> None:
    rows = [
        {'doc_id': 'd1', 'fused_rank': 1, 'p1_score': 0.0},
        {'doc_id': 'd2', 'fused_rank': 2, 'p1_score': 0.0},
        {'doc_id': 'd3', 'fused_rank': 101, 'p1_score': 10.0},
        {'doc_id': 'd4', 'fused_rank': 500, 'p1_score': 99.0},
    ]

    ranked = admitted_ranked(
        rows,
        config=AdmissionConfig(
            preserve_top_k=2,
            max_rank=200,
            model_blend_alpha=1.0,
        ),
        model=ScoreByP1(),
    )

    assert [row['doc_id'] for row in ranked] == ['d1', 'd2', 'd3', 'd4']


def test_run_finds_accepted_config(tmp_path) -> None:
    rows_path = tmp_path / 'rows.jsonl'
    rows = []
    for rank in range(1, 101):
        rows.append({
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': f'head-{rank}',
            'fused_rank': rank,
            'label': 0,
            'p1_score': 0.0,
            'query_id': 'q1',
            'rel_score': 0.0,
        })
    rows.append(
        {
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'tail_positive',
            'fused_rank': 101,
            'label': 1,
            'p1_score': 5.0,
            'query_id': 'q1',
            'rel_score': 1.0,
        },
    )
    rows_path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )
    coef = [0.0 for _feature in FEATURES]
    coef[FEATURES.index('p1_score')] = 1.0
    model_path = tmp_path / 'model.json'
    model_path.write_text(
        json.dumps({
            'coef': [coef],
            'features': list(FEATURES),
            'intercept': [0.0],
            'model_type': 'm617_pairwise_recovery_linear',
            'scaler_mean': [0.0 for _feature in FEATURES],
            'scaler_scale': [1.0 for _feature in FEATURES],
        }),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        input_jsonl=[rows_path],
        max_mrr_regression=0.0,
        max_ndcg_regression=0.0,
        max_rank='200',
        min_map_gain=1.0e-12,
        min_recall_gain=1.0e-12,
        model_blend_alpha='1.0',
        model_json=model_path,
        output_json=tmp_path / 'out.json',
        output_md=tmp_path / 'out.md',
        preserve_top_k='0',
    ))

    assert payload['best'] is not None
    assert payload['accepted_configs']
    assert (tmp_path / 'out.md').exists()

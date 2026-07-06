import argparse
import json

from scripts.apply_m617_recovery_ranker import run
from scripts.train_m617_recovery_ranker import FEATURES


def test_apply_m617_saved_model_reorders_rows(tmp_path) -> None:
    rows_path = tmp_path / 'rows.jsonl'
    rows = [
        {
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'positive',
            'label': 1,
            'rel_score': 1.0,
            'candidate_present': True,
            'fused_rank': 2,
            'p1_score': 4.0,
        },
        {
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'negative',
            'label': 0,
            'rel_score': 0.0,
            'candidate_present': True,
            'fused_rank': 1,
            'p1_score': 0.0,
        },
    ]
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
        model_blend_alpha=1.0,
        model_json=model_path,
        output_json=tmp_path / 'out.json',
        output_md=tmp_path / 'out.md',
        preserve_top_k=0,
        rerank_max_rank=0,
    ))

    assert payload['baseline']['macro']['mrr_at_20'] == 0.5
    assert payload['m617_ranker']['macro']['mrr_at_20'] == 1.0
    assert (
        payload['baseline']['macro']['candidate_upper_bound']
        == payload['m617_ranker']['macro']['candidate_upper_bound']
    )
    assert (tmp_path / 'out.md').exists()

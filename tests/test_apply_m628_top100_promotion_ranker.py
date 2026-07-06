import argparse
import json

from scripts.apply_m628_top100_promotion_ranker import run
from scripts.train_m628_top100_promotion_ranker import FEATURES


def test_saved_m628_ranker_reorders_native_candidate_rows(tmp_path) -> None:
    rows_path = tmp_path / 'rows.jsonl'
    rows = [
        {
            'atom_signed_dot': 4.0,
            'candidate_present': True,
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'positive',
            'label': 1,
            'rel_score': 1.0,
            'fused_rank': 2,
            'p1_score': 4.0,
            'split': 'eval',
        },
        {
            'atom_signed_dot': 0.0,
            'candidate_present': True,
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'blocker',
            'label': 0,
            'rel_score': 0.0,
            'fused_rank': 1,
            'p1_score': 0.0,
            'split': 'eval',
        },
        {
            'candidate_present': False,
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'missing_positive',
            'label': 1,
            'rel_score': 1.0,
            'fused_rank': None,
            'split': 'eval',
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
            'model_blend_alpha': 1.0,
            'model_type': 'm628_pairwise_top100_promotion_linear',
            'preserve_top_k': 0,
            'rerank_max_rank': 0,
            'scaler_mean': [0.0 for _feature in FEATURES],
            'scaler_scale': [1.0 for _feature in FEATURES],
        }),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        atom_root=tmp_path / 'unused',
        baseline_source_label='P1.3-a010',
        eval_root=tmp_path / 'evals',
        input_jsonl=[rows_path],
        model_blend_alpha=-1.0,
        model_json=model_path,
        output_json=tmp_path / 'out.json',
        output_md=tmp_path / 'out.md',
        preserve_top_k=-1,
        rerank_max_rank=-1,
        skip_enrich=True,
        source_label='P1.3-a010+M628',
        split_filter='all',
        split_salt='m628-p1p3-v1',
        surface='smoke',
        train_fraction=0.8,
    ))

    assert payload['baseline']['macro']['mrr_at_20'] == 0.5
    assert payload['m628_ranker']['macro']['mrr_at_20'] == 1.0
    assert payload['baseline']['macro']['candidate_upper_bound'] == 0.5
    assert payload['m628_ranker']['macro']['candidate_upper_bound'] == 0.5

    eval_path = (
        tmp_path
        / 'evals'
        / 'smoke'
        / 'toy'
        / 'P1.3-a010+M628'
        / 'eval.json'
    )
    eval_payload = json.loads(eval_path.read_text(encoding='utf-8'))

    assert eval_payload['summary']['mrr_at_20'] == 1.0
    assert eval_payload['source'] == 'P1.3-a010+M628'

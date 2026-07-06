import argparse
import json

from scripts.apply_m605_global_reranker import run
from scripts.train_m605_global_reranker import FEATURES


def test_saved_reranker_reorders_native_candidate_rows(tmp_path) -> None:
    rows_path = tmp_path / 'rows.jsonl'
    rows = [
        {
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'd1',
            'candidate_present': True,
            'label': 1,
            'rel_score': 1.0,
            'fused_rank': 2,
            'fused_score': 0.1,
            'fused_zscore': 0.0,
            'p1_rank': 1,
            'p1_score': 2.0,
            'p1_zscore': 0.0,
            'p1_rr': 1.0,
            'bm25_rank': None,
            'bm25_score': None,
            'bm25_zscore': None,
            'bm25_rr': 0.0,
            'source_count': 1,
        },
        {
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'd2',
            'candidate_present': True,
            'label': 0,
            'rel_score': 0.0,
            'fused_rank': 1,
            'fused_score': 0.2,
            'fused_zscore': 0.0,
            'p1_rank': 2,
            'p1_score': 0.0,
            'p1_zscore': 0.0,
            'p1_rr': 0.5,
            'bm25_rank': None,
            'bm25_score': None,
            'bm25_zscore': None,
            'bm25_rr': 0.0,
            'source_count': 1,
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
            'model_type': 'logistic_regression_balanced',
            'scaler_mean': [0.0 for _feature in FEATURES],
            'scaler_scale': [1.0 for _feature in FEATURES],
        }),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        baseline_source_label='P1-a0125-fixed-union',
        eval_root=tmp_path / 'evals',
        input_jsonl=[rows_path],
        model_json=model_path,
        model_blend_alpha=1.0,
        output_json=tmp_path / 'out.json',
        output_md=tmp_path / 'out.md',
        preserve_top_k=0,
        source_label='P1-a0125+M605',
        surface='smoke',
    ))

    assert payload['baseline']['macro']['mrr_at_20'] == 0.5
    assert payload['m605_reranker']['macro']['mrr_at_20'] == 1.0
    assert (
        payload['baseline']['macro']['candidate_upper_bound']
        == payload['m605_reranker']['macro']['candidate_upper_bound']
    )
    eval_path = (
        tmp_path
        / 'evals'
        / 'smoke'
        / 'toy'
        / 'P1-a0125+M605'
        / 'eval.json'
    )
    eval_payload = json.loads(eval_path.read_text(encoding='utf-8'))
    baseline_path = (
        tmp_path
        / 'evals'
        / 'smoke'
        / 'toy'
        / 'P1-a0125-fixed-union'
        / 'eval.json'
    )
    baseline_payload = json.loads(baseline_path.read_text(encoding='utf-8'))

    assert eval_payload['summary']['mrr_at_20'] == 1.0
    assert eval_payload['summary']['query_count'] == 1
    assert eval_payload['source'] == 'P1-a0125+M605'
    assert baseline_payload['summary']['mrr_at_20'] == 0.5
    assert (
        baseline_payload['summary']['candidate_upper_bound']
        == eval_payload['summary']['candidate_upper_bound']
    )


def test_saved_reranker_alpha_zero_keeps_baseline_order(tmp_path) -> None:
    rows_path = tmp_path / 'rows.jsonl'
    rows = [
        {
            'bm25_rank': None,
            'bm25_rr': 0.0,
            'bm25_score': None,
            'bm25_zscore': None,
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'd1',
            'fused_rank': 2,
            'fused_score': 0.1,
            'fused_zscore': 0.0,
            'label': 1,
            'p1_rank': 1,
            'p1_rr': 1.0,
            'p1_score': 2.0,
            'p1_zscore': 0.0,
            'query_id': 'q1',
            'rel_score': 1.0,
            'source_count': 1,
        },
        {
            'bm25_rank': None,
            'bm25_rr': 0.0,
            'bm25_score': None,
            'bm25_zscore': None,
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'd2',
            'fused_rank': 1,
            'fused_score': 0.2,
            'fused_zscore': 0.0,
            'label': 0,
            'p1_rank': 2,
            'p1_rr': 0.5,
            'p1_score': 0.0,
            'p1_zscore': 0.0,
            'query_id': 'q1',
            'rel_score': 0.0,
            'source_count': 1,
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
            'model_type': 'logistic_regression_balanced',
            'scaler_mean': [0.0 for _feature in FEATURES],
            'scaler_scale': [1.0 for _feature in FEATURES],
        }),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        baseline_source_label='P1-a0125-fixed-union',
        eval_root=None,
        input_jsonl=[rows_path],
        model_blend_alpha=0.0,
        model_json=model_path,
        output_json=tmp_path / 'out.json',
        output_md=tmp_path / 'out.md',
        preserve_top_k=0,
        source_label='P1-a0125+M605-a0',
        surface='smoke',
    ))

    assert payload['model_blend_alpha'] == 0.0
    assert (
        payload['m605_reranker']['macro']['mrr_at_20']
        == payload['baseline']['macro']['mrr_at_20']
    )


def test_exported_gbdt_json_reorders_native_candidate_rows(tmp_path) -> None:
    rows_path = tmp_path / 'rows.jsonl'
    rows = [
        {
            'bm25_rank': None,
            'bm25_rr': 0.0,
            'bm25_score': None,
            'bm25_zscore': None,
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'd1',
            'fused_rank': 2,
            'fused_score': 0.1,
            'fused_zscore': 0.0,
            'label': 1,
            'p1_rank': 1,
            'p1_rr': 1.0,
            'p1_score': 2.0,
            'p1_zscore': 0.0,
            'query_id': 'q1',
            'rel_score': 1.0,
            'source_count': 1,
        },
        {
            'bm25_rank': None,
            'bm25_rr': 0.0,
            'bm25_score': None,
            'bm25_zscore': None,
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'd2',
            'fused_rank': 1,
            'fused_score': 0.2,
            'fused_zscore': 0.0,
            'label': 0,
            'p1_rank': 2,
            'p1_rr': 0.5,
            'p1_score': 0.0,
            'p1_zscore': 0.0,
            'query_id': 'q1',
            'rel_score': 0.0,
            'source_count': 1,
        },
    ]
    rows_path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )

    model_path = tmp_path / 'gbdt.json'
    p1_score_idx = FEATURES.index('p1_score')
    model_path.write_text(
        json.dumps({
            'features': list(FEATURES),
            'gbdt_learning_rate': 1.0,
            'init_raw_prediction': 0.0,
            'model_type': 'gradient_boosting_classifier',
            'trees': [
                {
                    'children_left': [1, -1, -1],
                    'children_right': [2, -1, -1],
                    'feature': [p1_score_idx, -2, -2],
                    'threshold': [1.0, -2.0, -2.0],
                    'value': [0.0, -1.0, 1.0],
                },
            ],
        }),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        baseline_source_label='',
        eval_root=None,
        input_jsonl=[rows_path],
        model_blend_alpha=1.0,
        model_json=model_path,
        output_json=tmp_path / 'out.json',
        output_md=tmp_path / 'out.md',
        source_label='P1-a0125+M605-gbdt',
        surface='smoke',
    ))

    assert payload['baseline']['macro']['mrr_at_20'] == 0.5
    assert payload['m605_reranker']['macro']['mrr_at_20'] == 1.0
    assert (
        payload['baseline']['macro']['candidate_upper_bound']
        == payload['m605_reranker']['macro']['candidate_upper_bound']
    )

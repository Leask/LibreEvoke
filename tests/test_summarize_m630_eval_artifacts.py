import json

from scripts.summarize_m630_eval_artifacts import context_from_m629
from scripts.summarize_m630_eval_artifacts import write_eval_style_outputs


def test_write_eval_style_outputs_creates_m603_like_rows(tmp_path) -> None:
    payload = {
        'candidate': {
            'dataset_macro': {
                'toy': {
                    'candidate_upper_bound': 1.0,
                    'dense_overlap_at_100': 0.9,
                    'map_at_100': 0.5,
                    'mrr_at_20': 1.0,
                    'ndcg_at_10': 0.7,
                    'recall_at_100': 0.8,
                },
            },
        },
        'input_jsonl': 'input.jsonl',
        'model_json': 'model.json',
    }

    written = write_eval_style_outputs(
        eval_root=tmp_path,
        payload=payload,
        source_key='candidate',
        source_label='P1.4-M630B',
        surface='surface',
    )

    assert len(written) == 1
    row = json.loads((tmp_path / 'surface/toy/P1.4-M630B/eval.json').read_text(
        encoding='utf-8',
    ))
    assert row['schema'] == 'm630_eval_style_summary_v1'
    assert row['source'] == 'P1.4-M630B'
    assert row['summary']['recall_at_100'] == 0.8


def test_context_from_m629_keeps_selected_models(tmp_path) -> None:
    path = tmp_path / 'delta.json'
    path.write_text(json.dumps({
        'decision': {'status': 'guarded_not_promoted'},
        'models': {
            'M628 same split': {
                'baseline_macro': {'recall_at_100': 0.8},
                'candidate_macro': {'recall_at_100': 0.7},
                'macro_delta': {'recall_at_100': -0.1},
                'net_top100_positive': -1,
                'promotion_counts': {},
            },
            'M629-B pairwise cross': {
                'baseline_macro': {'recall_at_100': 0.8},
                'candidate_macro': {'recall_at_100': 0.802},
                'macro_delta': {'recall_at_100': 0.002},
                'net_top100_positive': 7,
                'promotion_counts': {},
            },
        },
    }), encoding='utf-8')

    context = context_from_m629(path)

    assert context['decision']['status'] == 'guarded_not_promoted'
    assert set(context['selected_models']) == {
        'M628 same split',
        'M629-B pairwise cross',
    }

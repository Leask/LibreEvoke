import argparse
import json

from scripts.probe_m631_dense_tail_feature_channels import audit_rows
from scripts.probe_m631_dense_tail_feature_channels import enrich_rows
from scripts.probe_m631_dense_tail_feature_channels import run


def test_audit_rows_selects_dense_tail_and_displaced_head() -> None:
    rows = enrich_rows([
        {
            'dataset': 'toy',
            'dense_rank': 5,
            'doc_id': 'tail',
            'p1_rank': 150,
            'query_id': 'q1',
            'split': 'train',
        },
        {
            'dataset': 'toy',
            'dense_rank': None,
            'doc_id': 'head',
            'p1_rank': 10,
            'query_id': 'q1',
            'split': 'train',
        },
        {
            'dataset': 'toy',
            'dense_rank': 1,
            'doc_id': 'dense-head',
            'p1_rank': 1,
            'query_id': 'q1',
            'split': 'train',
        },
    ])

    contrast = audit_rows(rows, max_tail_rank=1000)

    assert [row['category'] for row in contrast] == [
        'dense_tail_positive',
        'displaced_head_negative',
    ]
    assert contrast[0]['label'] == 1
    assert contrast[1]['label'] == 0


def test_run_writes_m631_probe_outputs(tmp_path) -> None:
    input_path = tmp_path / 'm630.jsonl'
    rows = []
    for split, query_ids in (('train', ('q1', 'q2')), ('eval', ('q3',))):
        for query_id in query_ids:
            rows.extend([
                {
                    'atom_positive_mass': 10.0,
                    'atom_negative_mass': 0.0,
                    'atom_signed_dot': 10.0,
                    'candidate_present': True,
                    'dataset': 'toy',
                    'dense_rank': 1,
                    'dense_target_raw': 1.0,
                    'doc_id': f'{query_id}_tail',
                    'label': 1,
                    'p1_rank': 150,
                    'qrel_count_total': 1.0,
                    'qrel_ideal_dcg_10': 1.0,
                    'query_id': query_id,
                    'rel_score': 1.0,
                    'split': split,
                },
                {
                    'atom_positive_mass': 0.0,
                    'atom_negative_mass': 10.0,
                    'atom_signed_dot': -10.0,
                    'candidate_present': True,
                    'dataset': 'toy',
                    'dense_rank': None,
                    'dense_target_raw': 0.0,
                    'doc_id': f'{query_id}_head',
                    'label': 0,
                    'p1_rank': 50,
                    'qrel_count_total': 1.0,
                    'qrel_ideal_dcg_10': 1.0,
                    'query_id': query_id,
                    'rel_score': 0.0,
                    'split': split,
                },
            ])
            for index in range(1, 50):
                rows.append({
                    'atom_positive_mass': 0.0,
                    'atom_negative_mass': 1.0,
                    'atom_signed_dot': -1.0,
                    'candidate_present': True,
                    'dataset': 'toy',
                    'dense_rank': None,
                    'dense_target_raw': 0.0,
                    'doc_id': f'{query_id}_n{index}',
                    'label': 0,
                    'p1_rank': index,
                    'qrel_count_total': 1.0,
                    'qrel_ideal_dcg_10': 1.0,
                    'query_id': query_id,
                    'rel_score': 0.0,
                    'split': split,
                })
    input_path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        audit_json=None,
        audit_jsonl=None,
        audit_md=None,
        eval_root=None,
        input_jsonl=input_path,
        max_iter=100,
        max_tail_rank=1000,
        native_md=None,
        output_root=tmp_path / 'out',
        preserve_top_k=20,
        probe_json=None,
        probe_md=None,
        surface='toy_surface',
        swap_budget=10,
    ))

    assert payload['decision']['status'] in {
        'feature_channel_probe_passed',
        'stop_no_recall_bearing_feature_channel',
    }
    assert (tmp_path / 'out/m631_dense_tail_audit.json').exists()
    assert (tmp_path / 'out/m631_feature_probe.json').exists()
    assert payload['eval_style_count'] == 2

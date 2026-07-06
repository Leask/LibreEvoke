import argparse
import json

from scripts.probe_m633_representation_compiler import contrast_rows
from scripts.probe_m633_representation_compiler import ranked_rows
from scripts.probe_m633_representation_compiler import run
from scripts.train_m632_support_aware_output_head import load_rows


def test_contrast_rows_selects_dense_tail_and_false_head(tmp_path) -> None:
    path = tmp_path / 'rows.jsonl'
    rows = [
        {
            'dataset': 'toy',
            'dense_rank': 1,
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
            'dense_rank': 2,
            'doc_id': 'kept',
            'p1_rank': 2,
            'query_id': 'q1',
            'split': 'train',
        },
    ]
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )

    contrast = contrast_rows(load_rows(path))

    assert [row['label'] for row in contrast] == [1, 0]


def test_ranked_rows_preserves_top_k() -> None:
    rows = [
        {'doc_id': f'd{index}', 'p1_rank': index}
        for index in range(1, 26)
    ]
    scores = [0.0 for _row in rows]
    scores[-1] = 99.0

    ranked = ranked_rows(rows, scores, preserve_top_k=20)

    assert [row['doc_id'] for row in ranked[:20]] == [
        f'd{index}' for index in range(1, 21)
    ]
    assert ranked[20]['doc_id'] == 'd25'


def test_run_writes_m633_outputs(tmp_path) -> None:
    input_path = tmp_path / 'm630.jsonl'
    rows = []
    for split, query_ids in (('train', ('q1', 'q2')), ('eval', ('q3',))):
        for query_id in query_ids:
            rows.append({
                'atom_conflict_rate': 0.0,
                'atom_negative_mass': 0.0,
                'atom_positive_mass': 10.0,
                'atom_signed_dot': 10.0,
                'atom_weighted_overlap': 10.0,
                'candidate_present': True,
                'dataset': 'toy',
                'dense_rank': 1,
                'dense_target_raw': 1.0,
                'doc_id': f'{query_id}_tail',
                'label': 1,
                'p1_rank': 120,
                'p1_score': 0.1,
                'p1_zscore': 0.1,
                'qrel_count_total': 1.0,
                'qrel_ideal_dcg_10': 1.0,
                'query_id': query_id,
                'rel_score': 1.0,
                'split': split,
            })
            for index in range(1, 120):
                rows.append({
                    'atom_conflict_rate': 1.0,
                    'atom_negative_mass': 10.0,
                    'atom_positive_mass': 0.0,
                    'atom_signed_dot': -10.0,
                    'atom_weighted_overlap': -10.0,
                    'candidate_present': True,
                    'dataset': 'toy',
                    'dense_rank': None,
                    'dense_target_raw': 0.0,
                    'doc_id': f'{query_id}_head_{index}',
                    'label': 0,
                    'p1_rank': index,
                    'p1_score': 2.0,
                    'p1_zscore': 2.0,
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
        input_jsonl=input_path,
        mrr_regression_tolerance=1.0,
        ndcg_regression_tolerance=1.0,
        output_root=tmp_path / 'out',
        preserve_top_k=20,
        strength_grid='5.0',
        surface='toy_surface',
    ))

    assert payload['decision']['status'] == 'smoke_gate_passed'
    assert (tmp_path / 'out/m633_representation_gap_audit.json').exists()
    assert (tmp_path / 'out/m633_deterministic_correction_config.json').exists()

import argparse
import json

from scripts.build_m628_top100_promotion_dataset import atom_features
from scripts.build_m628_top100_promotion_dataset import query_local_features
from scripts.build_m628_top100_promotion_dataset import run


def test_query_local_features_include_score_percentiles() -> None:
    rows = [
        {
            'doc_id': 'd1',
            'bm25_rank': 2,
            'bm25_score': 1.0,
            'fused_rank': 2,
            'fused_score': 1.0,
            'p1_rank': 2,
            'p1_score': 1.0,
        },
        {
            'doc_id': 'd2',
            'bm25_rank': 1,
            'bm25_score': 3.0,
            'fused_rank': 1,
            'fused_score': 3.0,
            'p1_rank': 1,
            'p1_score': 3.0,
        },
    ]

    features = query_local_features(rows)

    assert features['d2']['p1_score_pct'] == 1.0
    assert features['d2']['p1_rank_pct'] == 1.0
    assert features['d1']['p1_rank_pct'] == 0.0


def test_atom_features_measure_negative_query_mass() -> None:
    features = atom_features(
        doc_row={
            'atom_ids': [1, 2],
            'atom_weights': [2.0, 3.0],
        },
        query_row={
            'atom_ids': [1, 2],
            'atom_weights': [4.0, -5.0],
        },
    )

    assert features['atom_shared_count'] == 2.0
    assert features['atom_positive_mass'] == 8.0
    assert features['atom_negative_mass'] == 15.0
    assert features['atom_conflict_rate'] == 15.0 / 23.0
    assert features['atom_signed_dot'] == -7.0


def test_run_writes_m628_dataset_with_extended_features(tmp_path) -> None:
    gap_root = tmp_path / 'gap'
    dense_root = tmp_path / 'dense'
    atom_root = tmp_path / 'atoms'
    output_root = tmp_path / 'out'
    dataset = 'toy'
    gap_root.mkdir()
    (dense_root / dataset).mkdir(parents=True)
    (atom_root / dataset).mkdir(parents=True)

    rows = [
        {
            'bm25_rank': 1,
            'bm25_score': 10.0,
            'bm25_zscore': 2.0,
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'blocker',
            'fused_rank': 1,
            'fused_score': 5.0,
            'fused_zscore': 2.5,
            'label': 0,
            'p1_rank': 2,
            'p1_score': 0.1,
            'p1_zscore': 0.5,
            'query_id': 'q1',
            'rel_score': 0.0,
            'source_count': 2,
        },
        {
            'bm25_rank': 101,
            'bm25_score': 1.0,
            'bm25_zscore': -1.0,
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'positive',
            'fused_rank': 101,
            'fused_score': 1.0,
            'fused_zscore': -0.5,
            'label': 1,
            'p1_rank': 1,
            'p1_score': 2.0,
            'p1_zscore': 3.0,
            'query_id': 'q1',
            'rel_score': 1.0,
            'source_count': 2,
        },
        {
            'bm25_rank': 150,
            'bm25_score': 0.5,
            'bm25_zscore': -2.0,
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'tail',
            'fused_rank': 111,
            'fused_score': 0.5,
            'fused_zscore': -1.0,
            'label': 0,
            'p1_rank': 150,
            'p1_score': 0.0,
            'p1_zscore': -1.0,
            'query_id': 'q1',
            'rel_score': 0.0,
            'source_count': 1,
        },
    ]
    (gap_root / f'{dataset}_m604_p1_scorer_gap.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )
    (dense_root / dataset / 'dense_rankings.jsonl').write_text(
        json.dumps({'doc_ids': ['dense-only'], 'query_id': 'q1'}) + '\n',
        encoding='utf-8',
    )
    (atom_root / dataset / 'queries.p1_atoms.jsonl').write_text(
        json.dumps({
            'atom_ids': [1, 2],
            'atom_weights': [1.0, -1.0],
            'id': 'q1',
            'text': 'rare positive query',
        }) + '\n',
        encoding='utf-8',
    )
    doc_rows = [
        {
            'atom_ids': [1],
            'atom_weights': [2.0],
            'id': 'blocker',
            'text': 'ordinary blocker',
        },
        {
            'atom_ids': [1, 2],
            'atom_weights': [2.0, 3.0],
            'id': 'positive',
            'text': 'rare positive term match',
        },
        {
            'atom_ids': [2],
            'atom_weights': [1.0],
            'id': 'tail',
            'text': 'ordinary tail',
        },
    ]
    (atom_root / dataset / 'documents.p1_atoms.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in doc_rows),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        atom_root=atom_root,
        datasets='toy',
        dense_root=dense_root,
        gap_root=gap_root,
        max_tail_negatives_per_query=2,
        output_json=None,
        output_jsonl=None,
        output_md=None,
        output_root=output_root,
        split_salt='salt',
        tail_negative_stride=10,
        top_k=100,
        train_fraction=0.8,
    ))

    output_jsonl = output_root / 'm628_p1p3_top100_promotion_dataset.jsonl'
    out_rows = [
        json.loads(line)
        for line in output_jsonl.read_text(encoding='utf-8').splitlines()
    ]
    by_doc = {row['doc_id']: row for row in out_rows}

    assert payload['macro']['rows_selected'] == 3
    assert by_doc['positive']['dense_miss_recovery_target'] is True
    assert 'dataset' in by_doc['positive']
    assert 'dense_rank' in by_doc['positive']
    assert by_doc['positive']['lexical_coverage'] > 0.0
    assert by_doc['positive']['atom_shared_count'] == 2.0
    assert by_doc['positive']['p1_score_qz'] > by_doc['blocker']['p1_score_qz']
    assert by_doc['tail']['category'] == 'tail_negative_dense_miss'
    assert (
        output_root / 'm628_p1p3_top100_promotion_dataset_summary.md'
    ).exists()

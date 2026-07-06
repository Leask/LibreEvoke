import argparse
import json

from scripts.build_m629_native_boundary_dataset import boundary_features
from scripts.build_m629_native_boundary_dataset import row_category
from scripts.build_m629_native_boundary_dataset import run


def test_boundary_features_mark_top100_and_boundary_windows() -> None:
    features = boundary_features({
        'bm25_rank': 80,
        'fused_rank': 151,
        'p1_rank': 120,
    })

    assert features['boundary_distance_to_100'] == 51.0
    assert features['boundary_distance_abs_100'] == 51.0
    assert features['is_top100'] == 0.0
    assert features['is_boundary_151_200'] == 1.0
    assert features['p1_minus_bm25_rank'] == 40.0
    assert features['bm25_minus_p1_rank'] == -40.0


def test_row_category_keeps_all_required_native_boundary_rows() -> None:
    args = argparse.Namespace(
        boundary_max_rank=300,
        max_tail_negatives_per_query=4,
        tail_max_rank=1000,
        tail_negative_stride=5,
        top_k=100,
    )

    assert row_category(
        {'candidate_present': False, 'fused_rank': None, 'label': 1},
        args=args,
        tail_count=0,
    ) == ('candidate_miss_positive', False)
    assert row_category(
        {'candidate_present': True, 'fused_rank': 900, 'label': 1},
        args=args,
        tail_count=0,
    ) == ('candidate_present_positive', True)
    assert row_category(
        {'candidate_present': True, 'fused_rank': 88, 'label': 0},
        args=args,
        tail_count=0,
    ) == ('top100_negative', True)
    assert row_category(
        {'candidate_present': True, 'fused_rank': 250, 'label': 0},
        args=args,
        tail_count=0,
    ) == ('boundary_101_300_negative', True)
    assert row_category(
        {'candidate_present': True, 'fused_rank': 305, 'label': 0},
        args=args,
        tail_count=0,
    ) == ('tail_301_1000_negative_sampled', True)
    assert row_category(
        {'candidate_present': True, 'fused_rank': 306, 'label': 0},
        args=args,
        tail_count=0,
    ) == ('tail_301_1000_negative_unsampled', False)


def test_run_writes_m629_native_boundary_dataset(tmp_path) -> None:
    gap_root = tmp_path / 'gap'
    atom_root = tmp_path / 'atoms'
    output_root = tmp_path / 'out'
    dataset = 'toy'
    gap_root.mkdir()
    (atom_root / dataset).mkdir(parents=True)

    rows = [
        {
            'bm25_rank': None,
            'bm25_score': None,
            'bm25_zscore': None,
            'candidate_present': False,
            'dataset': dataset,
            'doc_id': 'miss-positive',
            'fused_rank': None,
            'fused_score': None,
            'fused_zscore': None,
            'label': 1,
            'p1_rank': None,
            'p1_score': None,
            'p1_zscore': None,
            'query_id': 'q1',
            'rel_score': 1.0,
            'source_count': 0,
        },
        {
            'bm25_rank': 1,
            'bm25_score': 10.0,
            'bm25_zscore': 2.0,
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'top-blocker',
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
            'bm25_rank': 250,
            'bm25_score': 1.0,
            'bm25_zscore': -1.0,
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'present-positive',
            'fused_rank': 250,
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
            'doc_id': 'boundary-negative',
            'fused_rank': 150,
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
        {
            'bm25_rank': 305,
            'bm25_score': 0.4,
            'bm25_zscore': -2.5,
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'tail-sampled',
            'fused_rank': 305,
            'fused_score': 0.4,
            'fused_zscore': -1.5,
            'label': 0,
            'p1_rank': 305,
            'p1_score': -0.1,
            'p1_zscore': -1.1,
            'query_id': 'q1',
            'rel_score': 0.0,
            'source_count': 1,
        },
        {
            'bm25_rank': 306,
            'bm25_score': 0.3,
            'bm25_zscore': -2.6,
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'tail-unsampled',
            'fused_rank': 306,
            'fused_score': 0.3,
            'fused_zscore': -1.6,
            'label': 0,
            'p1_rank': 306,
            'p1_score': -0.2,
            'p1_zscore': -1.2,
            'query_id': 'q1',
            'rel_score': 0.0,
            'source_count': 1,
        },
    ]
    (gap_root / f'{dataset}_m604_p1_scorer_gap.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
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
            'id': 'top-blocker',
            'text': 'ordinary blocker',
        },
        {
            'atom_ids': [1, 2],
            'atom_weights': [2.0, 3.0],
            'id': 'present-positive',
            'text': 'rare positive term match',
        },
        {
            'atom_ids': [2],
            'atom_weights': [1.0],
            'id': 'boundary-negative',
            'text': 'ordinary boundary',
        },
        {
            'atom_ids': [2],
            'atom_weights': [1.0],
            'id': 'tail-sampled',
            'text': 'ordinary tail',
        },
    ]
    (atom_root / dataset / 'documents.p1_atoms.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in doc_rows),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        atom_root=atom_root,
        boundary_max_rank=300,
        datasets='toy',
        gap_root=gap_root,
        max_tail_negatives_per_query=4,
        output_json=None,
        output_jsonl=None,
        output_md=None,
        output_root=output_root,
        split_salt='salt',
        tail_max_rank=1000,
        tail_negative_stride=5,
        top_k=100,
        train_fraction=0.8,
    ))

    output_jsonl = output_root / 'm629_p1p3_native_boundary_dataset.jsonl'
    out_rows = [
        json.loads(line)
        for line in output_jsonl.read_text(encoding='utf-8').splitlines()
    ]
    by_doc = {row['doc_id']: row for row in out_rows}

    assert payload['macro']['rows_selected'] == 4
    assert payload['macro']['candidate_miss_positive'] == 1
    assert payload['macro']['candidate_present_positive'] == 1
    assert payload['macro']['boundary_101_300_negative'] == 1
    assert payload['macro']['tail_301_1000_negative_sampled'] == 1
    assert 'miss-positive' not in by_doc
    assert by_doc['top-blocker']['boundary_category'] == 'top100_negative'
    assert by_doc['present-positive'][
        'boundary_category'
    ] == 'candidate_present_positive'
    assert by_doc['boundary-negative'][
        'boundary_category'
    ] == 'boundary_101_300_negative'
    assert by_doc['tail-sampled'][
        'boundary_category'
    ] == 'tail_301_1000_negative_sampled'
    assert by_doc['boundary-negative']['is_boundary_101_150'] == 1.0
    assert by_doc['tail-sampled']['is_rank_301_1000'] == 1.0
    assert by_doc['present-positive']['term_coverage'] > 0.0
    assert by_doc['present-positive']['atom_shared_count'] == 2.0
    assert (
        output_root / 'm629_p1p3_native_boundary_dataset_summary.md'
    ).exists()

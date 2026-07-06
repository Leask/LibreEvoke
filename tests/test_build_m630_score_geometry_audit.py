import argparse
import json

from scripts.build_m630_score_geometry_audit import query_audit
from scripts.build_m630_score_geometry_audit import run


def test_query_audit_measures_dense_p1_geometry() -> None:
    rows = [
        {'doc_id': 'd1', 'p1_rank': 1, 'p1_zscore': 3.0},
        {'doc_id': 'd2', 'p1_rank': 50, 'p1_zscore': 1.0},
        {'doc_id': 'd3', 'p1_rank': 150, 'p1_zscore': 0.0},
    ]

    audit = query_audit(
        candidate_rows=rows,
        dataset='toy',
        dense_docs=['d1', 'd3', 'missing'],
        dense_temperature=10.0,
        dense_top_k=3,
        query_id='q1',
    )

    assert audit['dense_top100_in_p1_candidate'] == 2
    assert audit['dense_top100_missing_p1_candidate'] == 1
    assert audit['dense_top100_in_p1_top100'] == 1
    assert audit['p1_softmax_dense_kl'] is not None
    assert audit['dense_target_missing_mass_share'] > 0.0


def test_run_writes_m630_audit_dataset_without_bm25_features(tmp_path) -> None:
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
            'bm25_score': 99.0,
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'dense-top',
            'fused_rank': 1,
            'label': 1,
            'p1_rank': 1,
            'p1_score': 5.0,
            'p1_zscore': 2.0,
            'query_id': 'q1',
            'rel_score': 1.0,
        },
        {
            'bm25_rank': 2,
            'bm25_score': 50.0,
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'p1-only',
            'fused_rank': 2,
            'label': 0,
            'p1_rank': 2,
            'p1_score': 1.0,
            'p1_zscore': 0.0,
            'query_id': 'q1',
            'rel_score': 0.0,
        },
        {
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'bm25-only',
            'label': 0,
            'p1_rank': None,
            'query_id': 'q1',
            'rel_score': 0.0,
        },
        {
            'candidate_present': False,
            'dataset': dataset,
            'doc_id': 'missed-positive',
            'label': 1,
            'p1_rank': None,
            'query_id': 'q1',
            'rel_score': 2.0,
        },
    ]
    (gap_root / f'{dataset}_m604_p1_scorer_gap.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )
    (dense_root / dataset / 'dense_rankings.jsonl').write_text(
        json.dumps({
            'doc_ids': ['dense-top', 'missing-dense'],
            'query_id': 'q1',
        }) + '\n',
        encoding='utf-8',
    )
    (atom_root / dataset / 'queries.p1_atoms.jsonl').write_text(
        json.dumps({
            'atom_ids': [1],
            'atom_weights': [1.0],
            'id': 'q1',
            'text': 'rare query',
        }) + '\n',
        encoding='utf-8',
    )
    (atom_root / dataset / 'documents.p1_atoms.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in [
            {
                'atom_ids': [1],
                'atom_weights': [2.0],
                'id': 'dense-top',
                'text': 'rare query match',
            },
            {
                'atom_ids': [2],
                'atom_weights': [1.0],
                'id': 'p1-only',
                'text': 'other doc',
            },
        ]),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        atom_root=atom_root,
        candidate_k=1000,
        datasets='toy',
        dense_root=dense_root,
        dense_temperature=10.0,
        dense_top_k=2,
        gap_root=gap_root,
        output_json=None,
        output_jsonl=None,
        output_md=None,
        output_query_jsonl=None,
        output_root=output_root,
        split_salt='salt',
        train_fraction=0.8,
    ))

    output_jsonl = output_root / 'm630_p1p4_score_geometry_dataset.jsonl'
    out_rows = [
        json.loads(line)
        for line in output_jsonl.read_text(encoding='utf-8').splitlines()
    ]
    by_doc = {row['doc_id']: row for row in out_rows}

    assert payload['row_count'] == 2
    assert 'bm25-only' not in by_doc
    assert by_doc['dense-top']['dense_rank'] == 1
    assert by_doc['dense-top']['dense_target_raw'] == 1.0
    assert by_doc['dense-top']['qrel_count_total'] == 2.0
    assert by_doc['dense-top']['qrel_ideal_dcg_10'] > 0.0
    assert 'bm25_score' not in by_doc['dense-top']
    assert by_doc['dense-top']['atom_shared_count'] == 1.0
    assert by_doc['dense-top']['term_coverage'] > 0.0
    assert (
        output_root / 'm630_p1p4_score_geometry_audit.md'
    ).exists()

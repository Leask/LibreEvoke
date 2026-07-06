import argparse
import json

from scripts.audit_m620_atom_interaction_separability import auc_from_values
from scripts.audit_m620_atom_interaction_separability import interaction_features
from scripts.audit_m620_atom_interaction_separability import limited_query_examples
from scripts.audit_m620_atom_interaction_separability import run


def test_interaction_features_separates_signed_overlap() -> None:
    features = interaction_features(
        doc_atoms={1: 2.0, 2: -3.0, 4: 7.0},
        doc_l1=12.0,
        query_atoms={1: 0.5, 2: 2.0, 3: 5.0},
        query_l1=7.5,
    )

    assert features['atom_overlap_count'] == 2.0
    assert features['atom_dot'] == -5.0
    assert features['atom_positive_dot'] == 1.0
    assert features['atom_negative_dot'] == -6.0
    assert features['atom_abs_dot'] == 7.0
    assert features['atom_top8_abs_dot'] == 7.0
    assert features['atom_max_abs_product'] == 6.0
    assert features['atom_query_l1_coverage'] == 2.5 / 7.5
    assert features['atom_doc_l1_coverage'] == 5.0 / 12.0
    assert features['atom_sign_conflict_rate'] == 0.5


def test_auc_from_values_counts_ties() -> None:
    assert auc_from_values([3.0, 1.0], [2.0, 1.0]) == 0.625
    assert auc_from_values([], [1.0]) is None


def test_limited_query_examples_selects_under_ranked_and_blockers() -> None:
    args = argparse.Namespace(
        blocker_rank_min=1,
        max_examples_per_class_per_query=1,
        top_k=100,
    )
    rows = [
        {
            'candidate_present': True,
            'doc_id': 'positive-near',
            'fused_rank': 120,
            'label': 1,
            'query_id': 'q1',
        },
        {
            'candidate_present': True,
            'doc_id': 'positive-far',
            'fused_rank': 300,
            'label': 1,
            'query_id': 'q1',
        },
        {
            'doc_id': 'blocker-low',
            'fused_rank': 99,
            'label': 0,
            'query_id': 'q1',
        },
        {
            'doc_id': 'blocker-high',
            'fused_rank': 1,
            'label': 0,
            'query_id': 'q1',
        },
    ]

    selected = limited_query_examples(rows, args=args)

    assert [row['doc_id'] for row in selected] == [
        'positive-near',
        'blocker-low',
    ]


def test_run_writes_toy_audit(tmp_path) -> None:
    gap_root = tmp_path / 'gap'
    atom_root = tmp_path / 'atoms'
    output_root = tmp_path / 'out'
    dataset_root = atom_root / 'toy'
    gap_root.mkdir()
    dataset_root.mkdir(parents=True)

    gap_rows = [
        {
            'candidate_present': True,
            'doc_id': 'positive',
            'fused_rank': 101,
            'label': 1,
            'p1_score': 10.0,
            'p1_zscore': 2.0,
            'bm25_zscore': 0.0,
            'fused_zscore': 1.0,
            'query_id': 'q1',
        },
        {
            'candidate_present': True,
            'doc_id': 'blocker',
            'fused_rank': 100,
            'label': 0,
            'p1_score': 1.0,
            'p1_zscore': 0.0,
            'bm25_zscore': 1.0,
            'fused_zscore': 0.5,
            'query_id': 'q1',
        },
    ]
    (gap_root / 'toy_m604_p1_scorer_gap.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in gap_rows),
        encoding='utf-8',
    )
    (dataset_root / 'queries.p1_atoms.jsonl').write_text(
        json.dumps({
            'atom_ids': [1, 2],
            'atom_impacts': [1.0, 1.0],
            'id': 'q1',
        }) + '\n',
        encoding='utf-8',
    )
    (dataset_root / 'documents.p1_atoms.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in [
            {
                'atom_ids': [1, 2],
                'atom_impacts': [1.0, 1.0],
                'id': 'positive',
            },
            {
                'atom_ids': [1, 2],
                'atom_impacts': [-1.0, 1.0],
                'id': 'blocker',
            },
        ]),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        atom_root=atom_root,
        blocker_rank_min=1,
        gap_root=gap_root,
        max_examples_per_class_per_query=8,
        output_json=None,
        output_md=None,
        output_root=output_root,
        top_k=100,
    ))

    assert payload['datasets']['toy']['positive_count'] == 1
    assert payload['datasets']['toy']['negative_count'] == 1
    assert (
        payload['macro_feature_summary']['atom_dot']['query_pair_auc']
        == 1.0
    )
    assert (output_root / 'm620_atom_interaction_separability.json').exists()
    assert (output_root / 'm620_atom_interaction_separability.md').exists()

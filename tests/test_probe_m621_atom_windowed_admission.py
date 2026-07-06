import argparse
import json

from scripts.probe_m621_atom_windowed_admission import AtomAdmissionConfig
from scripts.probe_m621_atom_windowed_admission import admitted_ranked
from scripts.probe_m621_atom_windowed_admission import run


def test_admitted_ranked_uses_atom_feature_for_bottom_slot() -> None:
    rows = [
        {'doc_id': f'head-{rank}', 'fused_rank': rank}
        for rank in range(1, 100)
    ]
    rows.extend([
        {
            '_m621_atom_features': {'atom_sign_conflict_rate': 0.1},
            'doc_id': 'blocker',
            'fused_rank': 100,
        },
        {
            '_m621_atom_features': {'atom_sign_conflict_rate': 0.9},
            'doc_id': 'positive',
            'fused_rank': 101,
        },
    ])

    ranked = admitted_ranked(
        rows,
        config=AtomAdmissionConfig(
            feature='atom_sign_conflict_rate',
            feature_blend_alpha=1.0,
            max_rank=200,
            preserve_top_k=99,
        ),
    )

    assert [row['doc_id'] for row in ranked[:101]][99] == 'positive'


def test_run_finds_accepted_atom_admission_config(tmp_path) -> None:
    gap_root = tmp_path / 'gap'
    atom_root = tmp_path / 'atoms'
    output_root = tmp_path / 'out'
    dataset_root = atom_root / 'toy'
    gap_root.mkdir()
    dataset_root.mkdir(parents=True)

    rows = []
    for rank in range(1, 100):
        rows.append({
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': f'head-{rank}',
            'fused_rank': rank,
            'label': 0,
            'query_id': 'q1',
            'rel_score': 0.0,
        })
    rows.extend([
        {
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'blocker',
            'fused_rank': 100,
            'label': 0,
            'query_id': 'q1',
            'rel_score': 0.0,
        },
        {
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'positive',
            'fused_rank': 101,
            'label': 1,
            'query_id': 'q1',
            'rel_score': 1.0,
        },
    ])
    (gap_root / 'toy_m604_p1_scorer_gap.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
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
    doc_rows = []
    for rank in range(1, 100):
        doc_rows.append({
            'atom_ids': [1],
            'atom_impacts': [1.0],
            'id': f'head-{rank}',
        })
    doc_rows.extend([
        {
            'atom_ids': [1, 2],
            'atom_impacts': [1.0, 1.0],
            'id': 'blocker',
        },
        {
            'atom_ids': [1, 2],
            'atom_impacts': [-1.0, -1.0],
            'id': 'positive',
        },
    ])
    (dataset_root / 'documents.p1_atoms.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in doc_rows),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        atom_root=atom_root,
        feature='atom_sign_conflict_rate',
        feature_blend_alpha='1.0',
        gap_root=gap_root,
        max_map_gain=0.0,
        max_mrr_regression=0.0,
        max_ndcg_regression=0.0,
        max_rank='200',
        min_map_gain=1.0e-12,
        min_recall_gain=1.0e-12,
        output_json=None,
        output_md=None,
        output_root=output_root,
        preserve_top_k='99',
    ))

    assert payload['best'] is not None
    assert payload['best']['metrics']['macro']['recall_at_100'] == 1.0
    assert (output_root / 'm621_atom_windowed_admission.json').exists()
    assert (output_root / 'm621_atom_windowed_admission.md').exists()

import argparse
import json

from scripts.probe_m624_consensus_teacher_admission import (
    TeacherAdmissionConfig,
)
from scripts.probe_m624_consensus_teacher_admission import admitted_ranked
from scripts.probe_m624_consensus_teacher_admission import run


def test_admitted_ranked_uses_teacher_set_for_bottom_slot() -> None:
    rows = [
        {'doc_id': f'head-{rank}', 'fused_rank': rank}
        for rank in range(1, 100)
    ]
    rows.extend([
        {
            '_m624_lexical_coverage': 0.1,
            'doc_id': 'blocker',
            'fused_rank': 100,
        },
        {
            '_m624_lexical_coverage': 0.9,
            'doc_id': 'positive',
            'fused_rank': 101,
        },
    ])

    ranked = admitted_ranked(
        rows,
        config=TeacherAdmissionConfig(
            max_rank=200,
            preserve_top_k=99,
            teacher='p1_x_lexcov',
            teacher_k=200,
        ),
        teacher_set={'positive'},
    )

    assert [row['doc_id'] for row in ranked[:100]][99] == 'positive'


def test_run_finds_accepted_consensus_teacher_config(tmp_path) -> None:
    gap_root = tmp_path / 'gap'
    atom_root = tmp_path / 'atoms'
    output_root = tmp_path / 'out'
    dataset = 'toy'
    gap_root.mkdir()
    (atom_root / dataset).mkdir(parents=True)

    rows = []
    for rank in range(1, 100):
        rows.append({
            'bm25_rank': rank,
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': f'head-{rank}',
            'fused_rank': rank,
            'label': 0,
            'p1_rank': rank,
            'query_id': 'q1',
            'rel_score': 0.0,
        })
    rows.extend([
        {
            'bm25_rank': 100,
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'blocker',
            'fused_rank': 100,
            'label': 0,
            'p1_rank': 100,
            'query_id': 'q1',
            'rel_score': 0.0,
        },
        {
            'bm25_rank': 101,
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'positive',
            'fused_rank': 101,
            'label': 1,
            'p1_rank': 101,
            'query_id': 'q1',
            'rel_score': 1.0,
        },
    ])
    (gap_root / f'{dataset}_m604_p1_scorer_gap.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )
    (atom_root / dataset / 'queries.p1_atoms.jsonl').write_text(
        json.dumps({'id': 'q1', 'text': 'rare positive term'}) + '\n',
        encoding='utf-8',
    )
    doc_rows = [
        {'id': f'head-{rank}', 'text': 'ordinary head'}
        for rank in range(1, 100)
    ]
    doc_rows.extend([
        {'id': 'blocker', 'text': 'ordinary blocker'},
        {'id': 'positive', 'text': 'rare positive term match'},
    ])
    (atom_root / dataset / 'documents.p1_atoms.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in doc_rows),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        atom_root=atom_root,
        gap_root=gap_root,
        lexical_max_rank=200,
        max_mrr_regression=0.0,
        max_ndcg_regression=0.0,
        max_rank='200',
        min_map_gain=1.0e-12,
        min_recall_gain=1.0e-12,
        output_json=None,
        output_md=None,
        output_root=output_root,
        preserve_top_k='99',
        teacher='p1_x_lexcov',
        teacher_k='200',
    ))

    assert payload['best'] is not None
    assert payload['best']['metrics']['macro']['recall_at_100'] == 1.0
    assert (output_root / 'm624_consensus_teacher_admission.json').exists()
    assert (output_root / 'm624_consensus_teacher_admission.md').exists()

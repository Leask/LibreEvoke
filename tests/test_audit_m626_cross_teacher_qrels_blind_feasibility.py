import argparse
import json

from scripts.audit_m626_cross_teacher_qrels_blind_feasibility import run_with_scorer
from scripts.audit_m626_cross_teacher_qrels_blind_feasibility import selected_query_ids


class KeywordScorer:
    def predict(self, pairs, *, batch_size):
        del batch_size
        return [
            10.0 if 'rare positive term' in doc_text else 0.0
            for _query_text, doc_text in pairs
        ]


def test_selected_query_ids_stride_is_qrels_blind_and_balanced() -> None:
    grouped = {f'q{index}': [] for index in range(10)}

    assert selected_query_ids(grouped, limit=4, mode='stride') == [
        'q0',
        'q3',
        'q6',
        'q9',
    ]


def test_run_with_scorer_writes_qrels_blind_teacher_audit(tmp_path) -> None:
    gap_root = tmp_path / 'gap'
    dense_root = tmp_path / 'dense'
    atom_root = tmp_path / 'atoms'
    output_root = tmp_path / 'out'
    dataset = 'toy'
    gap_root.mkdir()
    (dense_root / dataset).mkdir(parents=True)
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
    (dense_root / dataset / 'dense_rankings.jsonl').write_text(
        json.dumps({'doc_ids': ['dense-only'], 'query_id': 'q1'}) + '\n',
        encoding='utf-8',
    )
    (atom_root / dataset / 'queries.p1_atoms.jsonl').write_text(
        json.dumps({'id': 'q1', 'text': 'rare positive query'}) + '\n',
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

    payload = run_with_scorer(
        argparse.Namespace(
            atom_root=atom_root,
            batch_size=4,
            dense_root=dense_root,
            device='cpu',
            gap_root=gap_root,
            max_pairs=1000,
            max_queries_per_dataset=1,
            max_rank=200,
            model_name='fake',
            output_json=None,
            output_md=None,
            output_root=output_root,
            query_selection='stride',
            support_k='200',
            teacher_k='1',
            top_k=100,
        ),
        KeywordScorer(),
    )

    summary = payload['macro_teacher_summary']
    assert summary['cross_top1']['selected_outside_topk_precision'] == 1.0
    assert summary['cross_top1']['under_ranked_dense_miss_coverage'] == 1.0
    assert payload['recommendation'] == (
        'reject_cross_teacher_for_stage1_training'
    )
    assert (
        output_root / 'm626_cross_teacher_qrels_blind_feasibility.json'
    ).exists()
    assert (
        output_root / 'm626_cross_teacher_qrels_blind_feasibility.md'
    ).exists()

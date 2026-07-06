import argparse
import json

from scripts.probe_m625_cross_encoder_teacher_admission import (
    CrossAdmissionConfig,
)
from scripts.probe_m625_cross_encoder_teacher_admission import admitted_ranked
from scripts.probe_m625_cross_encoder_teacher_admission import run_with_scorer


class KeywordScorer:
    def predict(self, pairs, *, batch_size):
        del batch_size
        return [
            10.0 if 'rare positive term' in doc_text else 0.0
            for _query_text, doc_text in pairs
        ]


def test_admitted_ranked_uses_cross_score_for_bottom_slot() -> None:
    rows = [
        {'doc_id': f'head-{rank}', 'fused_rank': rank}
        for rank in range(1, 100)
    ]
    rows.extend([
        {
            '_m625_cross_score': 0.1,
            'doc_id': 'blocker',
            'fused_rank': 100,
        },
        {
            '_m625_cross_score': 5.0,
            'doc_id': 'positive',
            'fused_rank': 101,
        },
    ])

    ranked = admitted_ranked(
        rows,
        config=CrossAdmissionConfig(max_rank=200, preserve_top_k=99),
    )

    assert [row['doc_id'] for row in ranked[:100]][99] == 'positive'


def test_run_with_scorer_finds_accepted_cross_teacher_config(tmp_path) -> None:
    gap_root = tmp_path / 'gap'
    atom_root = tmp_path / 'atoms'
    output_root = tmp_path / 'out'
    dataset = 'toy'
    gap_root.mkdir()
    (atom_root / dataset).mkdir(parents=True)

    rows = []
    for rank in range(1, 100):
        rows.append({
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': f'head-{rank}',
            'fused_rank': rank,
            'label': 0,
            'query_id': 'q1',
            'rel_score': 0.0,
        })
    rows.extend([
        {
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'blocker',
            'fused_rank': 100,
            'label': 0,
            'query_id': 'q1',
            'rel_score': 0.0,
        },
        {
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'positive',
            'fused_rank': 101,
            'label': 1,
            'query_id': 'q1',
            'rel_score': 1.0,
        },
    ])
    (gap_root / f'{dataset}_m604_p1_scorer_gap.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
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
            device='cpu',
            gap_root=gap_root,
            max_map_gain=0.0,
            max_mrr_regression=0.0,
            max_ndcg_regression=0.0,
            max_pairs=1000,
            max_queries_per_dataset=1,
            max_rank='200',
            min_map_gain=1.0e-12,
            min_recall_gain=1.0e-12,
            model_name='fake',
            output_json=None,
            output_md=None,
            output_root=output_root,
            preserve_top_k='99',
            query_selection='informative',
        ),
        KeywordScorer(),
    )

    assert payload['best'] is not None
    assert payload['best']['metrics']['macro']['recall_at_100'] == 1.0
    assert payload['scored_pairs'] == 101
    assert (output_root / 'm625_cross_encoder_teacher_admission.json').exists()
    assert (output_root / 'm625_cross_encoder_teacher_admission.md').exists()

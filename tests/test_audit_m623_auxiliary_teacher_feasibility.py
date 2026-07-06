import argparse
import json

from scripts.audit_m623_auxiliary_teacher_feasibility import evaluate_teacher
from scripts.audit_m623_auxiliary_teacher_feasibility import lexical_score
from scripts.audit_m623_auxiliary_teacher_feasibility import run
from scripts.audit_m623_auxiliary_teacher_feasibility import tokenize


def test_tokenize_drops_stopwords_and_short_tokens() -> None:
    assert tokenize('What is AI in 2026? Retrieval-based AI!') == {
        '2026',
        'ai',
        'based',
        'retrieval',
    }


def test_lexical_score_reports_query_coverage_and_jaccard() -> None:
    coverage, jaccard = lexical_score(
        doc_tokens={'retrieval', 'dense', 'posting'},
        idf={'retrieval': 2.0, 'dense': 3.0, 'posting': 5.0},
        query_tokens={'retrieval', 'dense'},
    )

    assert coverage == 1.0
    assert jaccard == 0.5


def test_evaluate_teacher_counts_under_ranked_dense_miss_coverage() -> None:
    grouped = {
        'q1': [
            {
                'candidate_present': True,
                'doc_id': 'positive',
                'fused_rank': 150,
                'label': 1,
            },
            {
                'candidate_present': True,
                'doc_id': 'negative',
                'fused_rank': 20,
                'label': 0,
            },
        ],
    }

    result = evaluate_teacher(
        dense_by_query={'q1': {'dense-only'}},
        grouped=grouped,
        selected_by_query={'q1': {'positive'}},
        top_k=100,
    )

    assert result['under_ranked_dense_miss_positive'] == 1.0
    assert result['selected_under_ranked_dense_miss_positive'] == 1.0
    assert result['under_ranked_dense_miss_coverage'] == 1.0
    assert result['selected_outside_topk_precision'] == 1.0


def test_run_writes_auxiliary_teacher_audit(tmp_path) -> None:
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
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'positive',
            'fused_rank': 150,
            'label': 1,
            'p1_rank': 150,
            'query_id': 'q1',
            'rel_score': 1.0,
        },
        {
            'bm25_rank': 2,
            'candidate_present': True,
            'dataset': dataset,
            'doc_id': 'negative',
            'fused_rank': 10,
            'label': 0,
            'p1_rank': 10,
            'query_id': 'q1',
            'rel_score': 0.0,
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
        json.dumps({'id': 'q1', 'text': 'rare positive term'}) + '\n',
        encoding='utf-8',
    )
    (atom_root / dataset / 'documents.p1_atoms.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in [
            {'id': 'positive', 'text': 'rare positive term match'},
            {'id': 'negative', 'text': 'unrelated blocker'},
        ]),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        atom_root=atom_root,
        dense_root=dense_root,
        gap_root=gap_root,
        lexical_max_rank=200,
        output_json=None,
        output_md=None,
        output_root=output_root,
        teacher_k='1',
        top_k=100,
    ))

    summary = payload['macro_teacher_summary']
    assert summary['lexical_coverage_top1'][
        'under_ranked_dense_miss_coverage'
    ] == 1.0
    assert summary['bm25_top1']['under_ranked_dense_miss_coverage'] == 1.0
    assert (output_root / 'm623_auxiliary_teacher_feasibility.json').exists()
    assert (output_root / 'm623_auxiliary_teacher_feasibility.md').exists()

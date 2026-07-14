from __future__ import annotations

import torch

import scripts.audit_m1939_bm25_residual_observability as m1939
import scripts.train_m1940_clear_residual_canary as train


def candidate(
    key: str,
    label: str,
    text: str,
    parent: float,
    pplx: float,
) -> dict[str, object]:
    return {
        'key': key,
        'label': label,
        'title': '',
        'text': text,
        'scores': {'m1914': parent, 'opensearch': parent, 'pplx': pplx},
    }


def teacher_row(subset: str = 'nq') -> dict[str, object]:
    return {
        'query_id': 'q1',
        'query_hash': 'h1',
        'query': 'semantic retrieval',
        'subset': subset,
        'candidates': [
            candidate('p', 'positive', 'unrelated', 1.0, 3.0),
            candidate('n1', 'negative', 'semantic retrieval', 2.0, 1.0),
            candidate('n2', 'negative', 'semantic ranking', 1.5, 2.0),
            candidate('n3', 'negative', 'other', 0.5, 0.5),
            candidate('u1', 'unjudged', 'one', 0.4, 0.4),
            candidate('u2', 'unjudged', 'two', 0.3, 0.3),
            candidate('u3', 'unjudged', 'three', 0.2, 0.2),
            candidate('u4', 'unjudged', 'four', 0.1, 0.1),
        ],
    }


def test_select_candidates_marks_joint_residual() -> None:
    row = teacher_row()
    documents = m1939.collect_documents([row])
    bm25 = m1939.BM25(documents, k1=1.5, b=0.75)
    selected = train.select_candidates(row, bm25=bm25, candidate_count=8)
    assert selected['stratum'] == 'residual'
    assert selected['selective_pplx'] is True
    assert selected['labels'].count(1) == 1


def test_select_candidates_reserves_negative_slots() -> None:
    row = teacher_row()
    row['candidates'] = [
        candidate(f'p{index}', 'positive', 'unrelated', 1.0, 3.0)
        for index in range(8)
    ] + [
        candidate('n1', 'negative', 'semantic retrieval', 2.0, 1.0),
        candidate('n2', 'negative', 'semantic ranking', 1.5, 2.0),
        candidate('n3', 'negative', 'other', 0.5, 0.5),
    ]
    documents = m1939.collect_documents([row])
    bm25 = m1939.BM25(documents, k1=1.5, b=0.75)
    selected = train.select_candidates(row, bm25=bm25, candidate_count=8)
    assert selected['labels'].count(0) == 3
    assert selected['labels'].count(1) == 5


def test_stratified_order_covers_every_source_and_stratum() -> None:
    rows = [
        {'subset': subset, 'stratum': stratum}
        for subset in ('fever', 'hotpotqa', 'nq')
        for stratum in ('protection', 'residual')
    ]
    schedule = train.stratified_training_order(
        rows,
        steps=6,
        batch_size=1,
        seed=1,
    )
    observed = {
        (rows[indices[0]]['subset'], rows[indices[0]]['stratum'])
        for indices in schedule
    }
    assert len(observed) == 6


def test_residual_loss_ignores_lexical_correct_rows() -> None:
    scores = torch.tensor([[2.0, 1.0], [1.0, 2.0]], requires_grad=True)
    labels = torch.tensor([[1, 0], [1, 0]])
    lexical = torch.tensor([1.0, -1.0])
    loss = train.residual_pairwise_loss(
        scores,
        labels,
        lexical,
        bm25_scale=1.0,
        base_margin=0.2,
        strength=0.5,
        maximum_extra_margin=2.0,
    )
    loss.backward()
    assert loss.item() > 0.0
    assert torch.all(scores.grad[0] == 0.0)
    assert torch.any(scores.grad[1] != 0.0)


def test_checkpoint_gate_requires_rescue_without_harm() -> None:
    residual = {
        'rescue_rate_given_bm25_error': 0.50,
        'harm_rate_given_bm25_correct': 0.05,
    }
    baseline = {
        'residual': residual,
        'subset_residual': {
            subset: residual.copy() for subset in ('fever', 'hotpotqa', 'nq')
        },
        'label': {
            'pairwise_accuracy': 0.80,
            'positive_top1': 0.70,
            'positive_mrr': 0.75,
        },
        'parent_positive_top1_retention': 1.0,
        'support_cosine': 1.0,
        'cost': {'documents': {'mean_nonzero': 100.0, 'max_df_ratio': 0.30}},
        'finite': True,
    }
    improved = {
        **baseline,
        'residual': {
            'rescue_rate_given_bm25_error': 0.52,
            'harm_rate_given_bm25_correct': 0.05,
        },
        'subset_residual': {
            subset: {
                'rescue_rate_given_bm25_error': 0.51,
                'harm_rate_given_bm25_correct': 0.05,
            }
            for subset in ('fever', 'hotpotqa', 'nq')
        },
    }
    gate = train.checkpoint_gate(improved, baseline, step=32)
    assert gate['pass'] is True
    harmed = {**improved, 'residual': {**improved['residual'], 'harm_rate_given_bm25_correct': 0.10}}
    gate = train.checkpoint_gate(harmed, baseline, step=32)
    assert gate['pass'] is False

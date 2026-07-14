from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import scripts.audit_m1939_bm25_residual_observability as audit


def candidate(
    key: str,
    label: str,
    text: str,
    m1914: float,
    opensearch: float,
    pplx: float,
) -> dict[str, object]:
    return {
        'key': key,
        'label': label,
        'title': '',
        'text': text,
        'scores': {
            'm1914': m1914,
            'opensearch': opensearch,
            'pplx': pplx,
        },
    }


def test_bm25_prefers_matching_document() -> None:
    documents = {
        'p': Counter(audit.tokenize('semantic residual retrieval')),
        'n': Counter(audit.tokenize('unrelated cooking recipe')),
    }
    scorer = audit.BM25(documents, k1=1.5, b=0.75)
    assert scorer.score('semantic retrieval', 'p') > scorer.score(
        'semantic retrieval',
        'n',
    )


def test_score_row_exposes_clear_residual_hinge() -> None:
    row = {
        'split': 'heldout',
        'subset': 'nq',
        'query_id': 'q1',
        'query': 'semantic retrieval',
        'candidates': [
            candidate('p', 'positive', 'unrelated terms', -1.0, -1.0, 2.0),
            candidate('n', 'negative', 'semantic retrieval', 1.0, 1.0, 1.0),
        ],
    }
    documents = audit.collect_documents([row])
    scored = audit.score_row(row, audit.BM25(documents, k1=1.5, b=0.75), 0.2)
    assert scored['bm25_error'] is True
    assert scored['route_margins']['m1914'] < 0.0
    assert scored['route_margins']['pplx'] > 0.0
    assert scored['m1914_clear_hinge'] > 0.2


def test_summary_counts_rescue_and_harm() -> None:
    rows = [
        {
            'bm25_error': True,
            'bm25_margin': -1.0,
            'route_margins': {
                'm1914': 1.0,
                'opensearch': -1.0,
                'pplx': 2.0,
            },
            'm1914_clear_hinge': 0.0,
        },
        {
            'bm25_error': False,
            'bm25_margin': 1.0,
            'route_margins': {
                'm1914': -1.0,
                'opensearch': 1.0,
                'pplx': 1.0,
            },
            'm1914_clear_hinge': 0.5,
        },
    ]
    summary = audit.summarize(rows)
    assert summary['bm25_error_rate'] == 0.5
    assert summary['routes']['m1914']['rescue_rate_given_bm25_error'] == 1.0
    assert summary['routes']['m1914']['harm_rate_given_bm25_correct'] == 1.0


def test_build_gates_requires_every_predeclared_condition() -> None:
    route = {'rescue_rate_given_bm25_error': 0.5}
    summary = {
        'bm25_error_rows': 100,
        'bm25_error_rate': 0.4,
        'bm25_m1914_joint_error_rows': 30,
        'pplx_rescue_rate_given_joint_error': 0.2,
        'routes': {'m1914': route, 'pplx': route},
    }
    subsets = {
        name: {
            **summary,
            'bm25_error_rows': 20,
            'bm25_m1914_joint_error_rows': 5,
        }
        for name in ('nq', 'hotpotqa', 'fever')
    }
    args = SimpleNamespace(
        minimum_heldout_error_rows=64,
        minimum_subset_error_rows=8,
        minimum_heldout_joint_errors=16,
        minimum_subset_joint_errors=1,
        minimum_semantic_rescue_rate=0.25,
        minimum_pplx_joint_rescue_rate=0.10,
        maximum_error_rate_delta=0.10,
        maximum_rescue_rate_delta=0.15,
    )
    gates = audit.build_gates(summary, summary, subsets, args)
    assert gates['authorize_m1940_residual_canary'] is True
    subsets['fever']['bm25_error_rows'] = 0
    gates = audit.build_gates(summary, summary, subsets, args)
    assert gates['authorize_m1940_residual_canary'] is False

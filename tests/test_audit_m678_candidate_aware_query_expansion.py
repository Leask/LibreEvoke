import argparse

from scripts.audit_m678_candidate_aware_query_expansion import build_variants
from scripts.audit_m678_candidate_aware_query_expansion import expanded_query
from scripts.audit_m678_candidate_aware_query_expansion import select_bm25_tail_candidates
from scripts.evaluate_p1_native_atoms_pg import QueryAtoms


def test_build_variants_expands_grid() -> None:
    args = argparse.Namespace(
        candidate_counts='1,3',
        doc_atom_heads='4',
        expansion_scales='0.05',
        shared_boosts='1.0,1.15',
    )

    variants = build_variants(args)

    assert [variant.name for variant in variants] == [
        'cand1_head4_s0.05_shared1',
        'cand1_head4_s0.05_shared1.15',
        'cand3_head4_s0.05_shared1',
        'cand3_head4_s0.05_shared1.15',
    ]


def test_select_bm25_tail_candidates_ignores_preserved_head() -> None:
    rows = [
        {'bm25_score': 100.0, 'doc_id': 'head', 'fused_rank': 1},
        {'bm25_score': 2.0, 'doc_id': 'tail_low', 'fused_rank': 3},
        {'bm25_score': 4.0, 'doc_id': 'tail_high', 'fused_rank': 4},
        {'bm25_score': None, 'doc_id': 'tail_missing', 'fused_rank': 5},
    ]

    selected = select_bm25_tail_candidates(
        rows,
        candidate_count=2,
        preserve_top_k=1,
    )

    assert selected == ['tail_high', 'tail_low']


def test_expanded_query_uses_candidate_doc_atoms_without_target_ids() -> None:
    query = QueryAtoms(
        atom_ids=[1, 2],
        atom_impacts=[1.0, -2.0],
        query_id='q1',
        text='demo',
    )
    variant = build_variants(argparse.Namespace(
        candidate_counts='1',
        doc_atom_heads='3',
        expansion_scales='0.1',
        shared_boosts='1.15',
    ))[0]

    expanded = expanded_query(
        doc_atoms=[{
            'atom_ids': [1, 3, 4],
            'atom_impacts': [2.0, -5.0, 4.0],
        }],
        max_query_atoms=10,
        query=query,
        variant=variant,
    )

    weights = dict(zip(
        expanded.atom_ids,
        expanded.atom_impacts,
        strict=False,
    ))
    assert weights[1] == 1.15
    assert weights[2] == -2.0
    assert weights[3] == -0.5
    assert weights[4] == 0.4

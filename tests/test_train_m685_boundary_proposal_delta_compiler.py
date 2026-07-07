from argparse import Namespace

from scripts.evaluate_p1_native_atoms_pg import QueryAtoms
from scripts.train_m685_boundary_proposal_delta_compiler import proposal_features
from scripts.train_m685_boundary_proposal_delta_compiler import proposal_pool
from scripts.train_m685_boundary_proposal_delta_compiler import proposal_score
from scripts.train_m685_boundary_proposal_delta_compiler import train_proposal_model
from scripts.train_m685_boundary_proposal_delta_compiler import weighted_generated_query


def args() -> Namespace:
    return Namespace(
        doc_atom_head=2,
        expansion_scale=0.1,
        max_query_atoms=8,
        preserve_top_k=95,
        shared_boost=2.0,
        support_head=4,
    )


def test_proposal_pool_combines_tails_without_protected_head() -> None:
    rows = [
        {
            'bm25_rank': i,
            'doc_id': f'd{i}',
            'fused_rank': i,
            'p1_rank': 200 - i,
        }
        for i in range(1, 130)
    ]

    pool = proposal_pool(
        rows,
        bm25_tail_size=5,
        native_tail_size=5,
        p1_tail_size=5,
        pool_size=20,
        preserve_top_k=95,
    )

    assert pool
    assert all(int(row['fused_rank']) > 95 for row in pool)
    assert len({row['doc_id'] for row in pool}) == len(pool)


def test_proposal_features_include_boundary_gaps() -> None:
    query = QueryAtoms(
        atom_ids=[1, 2, 3],
        atom_impacts=[1.0, 0.5, -0.25],
        query_id='q',
        text='demo',
    )
    row = {
        'bm25_rank': 10,
        'bm25_score': 3.0,
        'doc_id': 'd1',
        'fused_rank': 120,
        'p1_rank': 119,
        'p1_score': 0.5,
        'score': 0.4,
        'source_count': 2,
    }
    boundary = {
        'bm25_score': 1.0,
        'doc_id': 'b1',
        'fused_rank': 100,
        'p1_score': 0.2,
        'score': 0.8,
    }
    doc_atoms = {
        'atom_ids': [1, 4, 5],
        'atom_impacts': [0.9, 0.8, -0.7],
    }
    boundary_atoms = {
        'atom_ids': [2, 6],
        'atom_impacts': [0.4, 0.3],
    }

    features = proposal_features(
        args=args(),
        boundary=boundary,
        boundary_atoms=boundary_atoms,
        doc_atoms=doc_atoms,
        query=query,
        row=row,
    )

    assert features['fused_rank_gap_from_100'] == 20
    assert features['shared_atom_count'] == 1
    assert features['boundary_shared_atom_count'] == 1
    assert features['is_bm25_visible'] == 1.0
    assert features['is_p1_visible'] == 1.0


def test_weighted_generated_query_boosts_shared_and_appends_new_atoms() -> None:
    query = QueryAtoms(
        atom_ids=[1, 2],
        atom_impacts=[1.0, -0.5],
        query_id='q',
        text='demo',
    )
    doc_atoms = {
        'd1': {'atom_ids': [1, 3], 'atom_impacts': [0.4, 2.0]},
        'd2': {'atom_ids': [4, 2], 'atom_impacts': [1.0, -0.2]},
    }

    generated = weighted_generated_query(
        args=args(),
        doc_atoms=doc_atoms,
        query=query,
        selected=[('d1', 0.8), ('d2', 0.2)],
    )

    impacts = dict(zip(generated.atom_ids, generated.atom_impacts, strict=False))
    assert impacts[1] == 2.0
    assert 3 in impacts
    assert 4 in impacts


def test_train_proposal_model_handles_single_class() -> None:
    rows = []
    for index in range(3):
        rows.append({
            'features': {
                name: float(index)
                for name in (
                    'bm25_rank_recip',
                    'bm25_score_log',
                    'bm25_score_gap_to_boundary',
                    'boundary_shared_atom_count',
                    'fused_rank_gap_from_100',
                    'fused_rank_recip',
                    'fused_score_gap_to_boundary',
                    'is_bm25_visible',
                    'is_p1_visible',
                    'p1_rank_recip',
                    'p1_score_gap_to_boundary',
                    'p1_score_log',
                    'rank_after_head_log',
                    'shared_atom_count',
                    'shared_atom_gap_to_boundary',
                    'shared_doc_abs_impact',
                    'shared_query_abs_impact',
                    'source_count',
                    'top_head_missing',
                    'top_head_shared',
                )
            },
            'label': 0,
        })

    model, stats = train_proposal_model(rows)
    score = proposal_score(model, rows[0]['features'])

    assert stats['positive_rows'] == 0
    assert score == 0.0

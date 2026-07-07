from argparse import Namespace

import numpy as np

from scripts.evaluate_p1_native_atoms_pg import QueryAtoms
from scripts.train_m686_atom_delta_compiler import atom_candidate_rows
from scripts.train_m686_atom_delta_compiler import atom_score
from scripts.train_m686_atom_delta_compiler import generated_query_from_atoms
from scripts.train_m686_atom_delta_compiler import parse_variant_name
from scripts.train_m686_atom_delta_compiler import safe_binary_auc
from scripts.train_m686_atom_delta_compiler import target_delta_atoms
from scripts.train_m686_atom_delta_compiler import train_atom_model


def args() -> Namespace:
    return Namespace(
        doc_atom_head=3,
        expansion_scale=0.1,
        max_atom_candidates_per_query=16,
        max_query_atoms=8,
        selected_atom_count=2,
        shared_boost=2.0,
    )


def test_parse_variant_name_reads_m683_variant() -> None:
    variant = parse_variant_name('append8_s0.05_shared1.15')

    assert variant is not None
    assert variant.append_count == 8
    assert variant.delta_scale == 0.05
    assert variant.shared_boost == 1.15


def test_target_delta_atoms_reports_added_and_boosted_atoms() -> None:
    baseline = QueryAtoms(
        atom_ids=[1, 2],
        atom_impacts=[1.0, -0.5],
        query_id='q',
        text='demo',
    )
    generated = QueryAtoms(
        atom_ids=[1, 2, 3],
        atom_impacts=[1.2, -0.5, 0.3],
        query_id='q',
        text='demo',
    )

    assert target_delta_atoms(generated=generated, query=baseline) == {1, 3}


def test_atom_candidate_rows_aggregate_doc_votes() -> None:
    query = QueryAtoms(
        atom_ids=[1, 2],
        atom_impacts=[1.0, -0.5],
        query_id='q',
        text='demo',
    )
    pool = [
        {
            'bm25_rank': 10,
            'doc_id': 'd1',
            'fused_rank': 101,
            'p1_rank': 120,
            'source_count': 2,
        },
        {
            'bm25_rank': None,
            'doc_id': 'd2',
            'fused_rank': 130,
            'p1_rank': 125,
            'source_count': 1,
        },
    ]
    doc_atoms = {
        'd1': {'atom_ids': [1, 3], 'atom_impacts': [0.8, 0.7]},
        'd2': {'atom_ids': [3, 4], 'atom_impacts': [0.5, -0.4]},
    }

    rows = atom_candidate_rows(
        args=args(),
        boundary=None,
        doc_atoms=doc_atoms,
        pool=pool,
        query=query,
    )
    by_atom = {row['atom_id']: row for row in rows}

    assert by_atom[1]['features']['in_query'] == 1.0
    assert by_atom[3]['features']['vote_count_log'] > 0.0
    assert by_atom[3]['features']['abs_vote_sum'] > by_atom[4]['features']['abs_vote_sum']


def test_generated_query_from_atoms_boosts_and_appends() -> None:
    query = QueryAtoms(
        atom_ids=[1, 2],
        atom_impacts=[1.0, -0.5],
        query_id='q',
        text='demo',
    )

    generated = generated_query_from_atoms(
        args=args(),
        query=query,
        selected=[
            {'atom_id': 1, 'impact': 0.2, 'score': 0.8},
            {'atom_id': 3, 'impact': 0.6, 'score': 0.7},
        ],
    )
    impacts = dict(zip(generated.atom_ids, generated.atom_impacts, strict=False))

    assert impacts[1] == 2.0
    assert impacts[3] == 0.06


def test_train_atom_model_handles_single_class() -> None:
    names = (
        'abs_vote_mean',
        'abs_vote_sum',
        'bm25_visible_share',
        'boundary_abs_impact',
        'boundary_atom',
        'in_query',
        'max_abs_impact',
        'max_bm25_rank_recip',
        'max_fused_rank_recip',
        'max_p1_rank_recip',
        'max_source_count',
        'mean_abs_impact',
        'negative_vote_share',
        'opposite_sign_vote_sum',
        'p1_visible_share',
        'positive_vote_share',
        'query_abs_impact',
        'same_sign_vote_sum',
        'score_weight_sum',
        'signed_vote_mean',
        'signed_vote_sum',
        'vote_count_log',
    )
    rows = [
        {
            'features': {name: float(index) for name in names},
            'label': 0,
        }
        for index in range(3)
    ]

    model, stats = train_atom_model(rows)

    assert stats['positive_rows'] == 0
    assert atom_score(model, rows[0]['features']) == 0.0


def test_safe_binary_auc_handles_ties() -> None:
    labels = np.asarray([0, 1, 0, 1], dtype=np.int64)
    scores = np.asarray([0.1, 0.5, 0.5, 0.9], dtype=np.float64)

    assert safe_binary_auc(labels, scores) == 0.875

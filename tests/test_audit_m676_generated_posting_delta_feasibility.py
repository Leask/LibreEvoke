import argparse

from scripts.audit_m676_generated_posting_delta_feasibility import DeltaVariant
from scripts.audit_m676_generated_posting_delta_feasibility import build_variants
from scripts.audit_m676_generated_posting_delta_feasibility import generated_query
from scripts.audit_m676_generated_posting_delta_feasibility import target_hit_share
from scripts.audit_m676_generated_posting_delta_feasibility import top_overlap
from scripts.evaluate_p1_native_atoms_pg import QueryAtoms


def test_build_variants_expands_delta_grid() -> None:
    args = argparse.Namespace(
        append_counts='4,8',
        delta_scales='0.05',
        shared_boosts='1.0,1.25',
    )

    variants = build_variants(args)

    assert [variant.name for variant in variants] == [
        'append4_s0.05_shared1',
        'append4_s0.05_shared1.25',
        'append8_s0.05_shared1',
        'append8_s0.05_shared1.25',
    ]


def test_generated_query_boosts_safe_shared_and_appends_missing_atoms() -> None:
    query = QueryAtoms(
        atom_ids=[1, 2],
        atom_impacts=[1.0, -2.0],
        query_id='q1',
        text='demo query',
    )
    variant = DeltaVariant(
        append_count=3,
        delta_scale=0.1,
        name='demo',
        shared_boost=1.25,
    )

    generated = generated_query(
        max_query_atoms=10,
        positive_doc_atoms=[{
            'atom_ids': [1, 2, 3],
            'atom_impacts': [4.0, 3.0, -6.0],
        }],
        query=query,
        variant=variant,
    )

    weights = dict(zip(
        generated.atom_ids,
        generated.atom_impacts,
        strict=False,
    ))
    assert weights[1] == 1.25
    assert weights[2] == -2.0
    assert weights[3] == -0.6000000000000001


def test_target_hit_share_and_top_overlap() -> None:
    assert target_hit_share(['a', 'b', 'c'], {'b', 'x'}) == 0.5
    assert top_overlap(['a', 'b', 'c'], ['b', 'c', 'd'], 2) == 0.5

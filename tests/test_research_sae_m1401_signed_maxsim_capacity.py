import math

import torch

from scripts.research_sae_m1401_signed_maxsim_capacity import (
    align_pooled_root,
    candidate_local_cost,
    code_cost,
    exact_signed_maxsim_sparse_dot,
    magnitude_routed_signed_maxsim,
    positive_topk,
    signed_topk,
    standard_maxsim,
)


def test_signed_topk_retains_largest_magnitudes_and_signs() -> None:
    values = torch.tensor([0.2, -0.9, 0.5, -0.1])

    output = signed_topk(values, 2)

    assert torch.equal(output, torch.tensor([0.0, -0.9, 0.5, 0.0]))


def test_positive_topk_ignores_negative_values() -> None:
    values = torch.tensor([0.2, -0.9, 0.5, -0.1])

    output = positive_topk(values, 2)

    assert torch.equal(output, torch.tensor([0.2, 0.0, 0.5, 0.0]))


def test_exact_signed_maxsim_control_matches_sparse_dot() -> None:
    query = torch.tensor([0.5, -0.25, 0.0, 0.75])
    document = torch.tensor([-0.2, -0.4, 1.0, 0.3])

    expected = float(torch.dot(query, document))
    actual = exact_signed_maxsim_sparse_dot(query, document)

    assert math.isclose(actual, expected, rel_tol=0.0, abs_tol=1.0e-7)


def test_align_pooled_root_applies_mrl_prefix_and_normalizes() -> None:
    pooled = torch.tensor([3.0, 4.0, 12.0])

    output = align_pooled_root(pooled, 2)

    assert torch.allclose(output, torch.tensor([0.6, 0.8]))


def test_magnitude_routing_applies_sign_after_selection() -> None:
    query = torch.tensor([[1.0, -2.0]])
    documents = torch.tensor([
        [0.0, 1.5],
        [1.1, 0.0],
    ])

    standard = standard_maxsim(query, documents)
    signed = magnitude_routed_signed_maxsim(query, documents)

    assert math.isclose(standard, 1.1, rel_tol=0.0, abs_tol=1.0e-7)
    assert math.isclose(signed, -3.0, rel_tol=0.0, abs_tol=1.0e-7)


def test_code_cost_counts_dimensions_for_single_vectors() -> None:
    costs = code_cost(
        {'q': torch.tensor([1.0, 0.0, -2.0])},
        {'d': torch.tensor([0.0, 3.0, 0.0])},
    )

    assert costs['mean_query_atom_occurrences'] == 2.0
    assert costs['mean_query_unique_atoms'] == 2.0
    assert costs['mean_document_atom_occurrences'] == 1.0
    assert costs['mean_document_unique_atoms'] == 1.0


def test_candidate_local_cost_counts_grouped_posting_touches() -> None:
    costs = candidate_local_cost(
        torch.tensor([
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]),
        [
            torch.tensor([
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ]),
            torch.zeros((2, 4)),
        ],
    )

    assert costs['candidate_local_posting_touches'] == 3.0
    assert costs['candidate_local_touched_documents'] == 1.0
    assert costs['candidate_local_touched_doc_fraction'] == 0.5
    assert costs['candidate_local_mean_atom_df'] == 1.0

from __future__ import annotations

import numpy as np
from scipy import sparse

from scripts.audit_m1938_cokey_multichannel_postings import (
    MappingAudit,
    assess_dataset,
    safe_semantic_mapping,
    surface_cost,
)


class FakeTokenizer:
    vocab_size = 5
    all_special_ids = [0]

    tokens = ['<s>', 'Ġalpha', 'alpha', 'Ġbeta', 'piece']
    decoded = ['', 'alpha', 'alpha', 'beta', 'piece']

    def decode(self, values, **_kwargs):
        return self.decoded[values[0]]

    def convert_ids_to_tokens(self, token_id):
        return self.tokens[token_id]

    def encode(self, value, add_special_tokens=False):
        del add_special_tokens
        table = {
            ' alpha': [1],
            'alpha': [2],
            ' beta': [3],
            'piece': [4],
        }
        return table.get(value, [])


def test_safe_mapping_prefers_unique_word_boundary_dimension() -> None:
    mapping = safe_semantic_mapping(
        FakeTokenizer(),
        ['alpha', 'beta', 'other'],
    )
    assert mapping.semantic_to_lexical.tolist() == [-1, 0, -1, 1, -1]
    assert mapping.stats['mapped_semantic_dimensions'] == 2


def test_surface_cost_deduplicates_shared_document_keys_and_touches() -> None:
    lexical_documents = sparse.csr_matrix(
        np.asarray([[1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    )
    semantic_documents = sparse.csr_matrix(
        np.asarray([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32)
    )
    lexical_queries = sparse.csr_matrix(
        np.asarray([[1.0, 0.0]], dtype=np.float32)
    )
    semantic_queries = sparse.csr_matrix(
        np.asarray([[2.0, 0.0]], dtype=np.float32)
    )
    mapping = MappingAudit(
        semantic_to_lexical=np.asarray([0, 1], dtype=np.int32),
        stats={},
    )
    cost = surface_cost(
        lexical_documents=lexical_documents,
        lexical_queries=lexical_queries,
        semantic_documents=semantic_documents,
        semantic_queries=semantic_queries,
        mapping=mapping,
    )
    assert cost['channel_values'] == 5
    assert cost['document_overlap_entries'] == 2
    assert cost['co_key_physical_entries'] == 3
    assert cost['touches']['current_disjoint_mean'] == 3.0
    assert cost['touches']['channel_aware_mean'] == 2.0
    assert cost['touches']['naive_union_mean'] == 2.0


def test_assessment_requires_candidate_to_beat_disjoint_baseline_cost() -> None:
    routes = {
        'b1': {
            'channel_values': 100,
            'mapped_semantic_posting_fraction': 0.2,
            'touches': {'current_disjoint_mean': 100.0},
        },
        'nested_b1.125': {
            'co_key_physical_entries': 95,
            'mapped_semantic_posting_fraction': 0.2,
            'touches': {'channel_aware_mean': 98.0},
        },
    }
    assert assess_dataset(routes)['passed'] is True
    routes['nested_b1.125']['co_key_physical_entries'] = 101
    assert assess_dataset(routes)['passed'] is False

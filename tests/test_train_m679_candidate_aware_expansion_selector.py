from scripts.train_m679_candidate_aware_expansion_selector import FEATURE_NAMES
from scripts.train_m679_candidate_aware_expansion_selector import candidate_features
from scripts.train_m679_candidate_aware_expansion_selector import candidate_pool
from scripts.train_m679_candidate_aware_expansion_selector import selector_score
from scripts.train_m679_candidate_aware_expansion_selector import train_selector
from scripts.evaluate_p1_native_atoms_pg import QueryAtoms


def test_candidate_pool_uses_bm25_tail_after_preserved_head() -> None:
    rows = [
        {'bm25_score': 50.0, 'doc_id': 'head', 'fused_rank': 1},
        {'bm25_score': 2.0, 'doc_id': 'tail_low', 'fused_rank': 4},
        {'bm25_score': 5.0, 'doc_id': 'tail_high', 'fused_rank': 3},
    ]

    pool = candidate_pool(rows, pool_size=2, preserve_top_k=1)

    assert [row['doc_id'] for row in pool] == ['tail_high', 'tail_low']


def test_candidate_features_include_native_and_support_signals() -> None:
    query = QueryAtoms(
        atom_ids=[1, 2],
        atom_impacts=[1.0, -2.0],
        query_id='q1',
        text='demo',
    )
    features = candidate_features(
        doc_atoms={
            'atom_ids': [1, 3],
            'atom_impacts': [4.0, -5.0],
        },
        query=query,
        row={
            'bm25_rank': 2,
            'bm25_score': 10.0,
            'fused_rank': 5,
            'p1_rank': 7,
            'p1_score': -3.0,
            'source_count': 2,
        },
        support_head=2,
    )

    assert set(features) == set(FEATURE_NAMES)
    assert features['bm25_rank_recip'] == 0.5
    assert features['p1_score_log'] < 0.0
    assert features['shared_atom_count'] == 1.0
    assert features['top_head_missing'] == 1.0
    assert features['top_head_shared'] == 1.0


def test_train_selector_scores_positive_like_rows_higher() -> None:
    rows = [
        {
            'features': {name: 0.0 for name in FEATURE_NAMES},
            'label': 0,
        },
        {
            'features': {
                name: (1.0 if name == 'shared_atom_count' else 0.0)
                for name in FEATURE_NAMES
            },
            'label': 1,
        },
    ]

    model, stats = train_selector(rows)
    low = selector_score(model, rows[0]['features'])
    high = selector_score(model, rows[1]['features'])

    assert stats['positive_rows'] == 1
    assert high > low

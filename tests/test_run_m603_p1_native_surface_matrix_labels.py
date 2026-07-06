import sys
from pathlib import Path


sys.path.insert(0, str(Path('scripts').resolve()))

from scripts.run_m603_p1_native_surface_matrix import (
    recommendation,
    source_name,
)


def test_source_name_supports_p1p2_labels() -> None:
    assert source_name(
        0.0,
        source_prefix='P1.2',
        zero_source_name='P1.2',
    ) == 'P1.2'
    assert source_name(
        0.125,
        source_prefix='P1.2',
        zero_source_name='P1.2',
    ) == 'P1.2-a0125'


def test_recommendation_uses_source_prefix() -> None:
    macro = {
        'P1.2-a010': {
            'mrr_at_20': 0.8,
            'ndcg_at_10': 0.7,
            'recall_at_100': 0.8,
        },
        'P1.2-a0125': {
            'mrr_at_20': 0.81,
            'ndcg_at_10': 0.71,
            'recall_at_100': 0.8,
        },
    }

    assert recommendation(macro, source_prefix='P1.2') == (
        'promote P1.2-a0125 as fixed candidate on this surface.'
    )

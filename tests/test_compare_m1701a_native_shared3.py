from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'compare_m1701a_native_shared3.py'
)
SPEC = importlib.util.spec_from_file_location('m1701a_native_compare', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def dataset(name: str, *, gain: float = 0.0, cost_ratio: float = 1.0) -> dict:
    quality = {field: 1.0 + gain for field in MODULE.QUALITY_FIELDS}
    surface = {
        'mean_nonzero': cost_ratio,
        'p95_nonzero': cost_ratio,
        'max_df_ratio': cost_ratio,
    }
    cost = {
        'decoded_postings': cost_ratio,
        'bitset_word_ops': cost_ratio,
        'documents_finalized': cost_ratio,
        'full_postings': cost_ratio,
    }
    return {
        'dataset': name,
        'splade': {'quality': quality},
        'document_surface': surface,
        'query_surface': surface,
        'cost': cost,
        'metadata_bytes_estimate': cost_ratio,
        'parity_ratio': 1.0,
    }


def payload(*, gain: float = 0.0, cost_ratio: float = 1.0) -> dict:
    return {
        'datasets': [
            dataset(name, gain=gain, cost_ratio=cost_ratio)
            for name in ('nfcorpus', 'scifact', 'fiqa')
        ]
    }


def test_compare_passes_nonnegative_exact_cost_safe_candidate() -> None:
    result = MODULE.compare(payload(), payload(gain=0.01, cost_ratio=1.1))
    assert result['pass']
    assert result['maximum_cost_ratio'] == 1.1


def test_compare_rejects_macro_gain_with_a_harmful_row() -> None:
    root = payload()
    candidate = payload(gain=0.02)
    candidate['datasets'][0]['splade']['quality']['recall_at_100'] = 0.98
    assert not MODULE.compare(root, candidate)['pass']

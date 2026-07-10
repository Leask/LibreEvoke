from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import torch


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'research_sae_m1540_latent_terms_reproduction.py'
SPEC = importlib.util.spec_from_file_location('m1540_latent_terms', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_sae_uses_tied_initialization_and_exact_topk() -> None:
    torch.manual_seed(7)
    model = MODULE.LatentTermsSAE(4, 12, 3)
    assert torch.allclose(model.encoder.weight, model.decoder.weight.T)
    values, indices = model.encode_topk(torch.randn(5, 4))
    assert values.shape == (5, 3)
    assert indices.shape == (5, 3)
    assert torch.count_nonzero(model.sparse_code(torch.randn(5, 4)), dim=1).max() <= 3


def test_clip_values_keeps_full_or_top_weighted_support() -> None:
    values = {2: 1.0, 1: 4.0, 3: 2.0}
    assert MODULE.clip_values(values, 0) == values
    assert MODULE.clip_values(values, 2) == {1: 4.0, 3: 2.0}


def test_latent_bm25_prefers_matching_rare_feature() -> None:
    documents = [
        MODULE.LatentRow('common', {1: 2.0}),
        MODULE.LatentRow('rare', {1: 1.0, 2: 3.0}),
        MODULE.LatentRow('other', {1: 2.0}),
    ]
    index = MODULE.build_postings(documents, document_k=0)
    result = MODULE.rank_latent_bm25(
        index,
        MODULE.LatentRow('q', {2: 2.0}),
        query_k=0,
        candidate_k=3,
        k1=8.0,
        b=0.7,
    )
    assert result['ranking'] == ['rare']
    assert result['touched'] == {'rare'}


def test_zipf_slope_is_negative_for_decreasing_df() -> None:
    index = {
        'postings': {
            0: list(range(8)),
            1: list(range(4)),
            2: list(range(2)),
            3: [0],
        }
    }
    slope = MODULE.zipf_slope(index)
    assert math.isfinite(slope)
    assert slope < -1.0

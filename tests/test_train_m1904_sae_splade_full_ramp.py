from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'train_m1904_sae_splade_full_ramp.py'
SPEC = importlib.util.spec_from_file_location('m1904_full_ramp', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def metrics(
    *,
    pairwise: float,
    top1: float,
    flops: float,
    max_df: float,
    nnz: float = 100.0,
) -> dict[str, object]:
    cost = {'mean_nonzero': nnz, 'flops': flops, 'max_df': max_df}
    return {
        'kl': 1.0,
        'margin_mse': 2.0,
        'positive_top1': top1,
        'pairwise_agreement': pairwise,
        'query_cost': cost,
        'document_cost': cost,
        'finite': True,
    }


def test_selection_floor_requires_m1903_ranking_retention() -> None:
    reference = metrics(pairwise=0.82, top1=0.55, flops=30.0, max_df=1.0)
    passing = metrics(pairwise=0.81, top1=0.53, flops=10.0, max_df=0.8)
    failing = metrics(pairwise=0.80, top1=0.53, flops=5.0, max_df=0.5)
    assert MODULE.selection_floor(reference, passing)['pass'] is True
    assert MODULE.selection_floor(reference, failing)['pass'] is False


def test_frontier_key_prefers_maxdf_then_flops() -> None:
    low_df = metrics(pairwise=0.81, top1=0.53, flops=20.0, max_df=0.8)
    high_rank = metrics(pairwise=0.90, top1=0.70, flops=1.0, max_df=0.9)
    assert MODULE.frontier_key(low_df) > MODULE.frontier_key(high_rank)
    low_flops = metrics(pairwise=0.81, top1=0.53, flops=10.0, max_df=0.8)
    assert MODULE.frontier_key(low_flops) > MODULE.frontier_key(low_df)


def test_final_gate_requires_post_ramp_row_safe_cost() -> None:
    previous = metrics(pairwise=0.81, top1=0.48, flops=30.0, max_df=1.0)
    control = metrics(pairwise=0.82, top1=0.50, flops=8.0, max_df=0.5)
    candidate = metrics(pairwise=0.81, top1=0.47, flops=25.0, max_df=0.90)
    branch = {
        'selected_step': 8000,
        'confirmation': candidate,
        'confirmation_gate': {'pass': True},
    }
    result = MODULE.final_gate(
        branch,
        {'confirmation': previous, 'control': control},
        flops_ramp_steps=6000,
    )
    assert result['authorize_official_data_scale'] is True
    assert result['authorize_native_fiqa'] is False


def test_final_gate_rejects_pre_ramp_selection() -> None:
    previous = metrics(pairwise=0.81, top1=0.48, flops=30.0, max_df=1.0)
    candidate = metrics(pairwise=0.81, top1=0.48, flops=20.0, max_df=0.90)
    result = MODULE.final_gate(
        {
            'selected_step': 4000,
            'confirmation': candidate,
            'confirmation_gate': {'pass': True},
        },
        {'confirmation': previous, 'control': previous},
        flops_ramp_steps=6000,
    )
    assert result['authorize_official_data_scale'] is False
    assert result['checks']['selected_after_full_ramp'] is False

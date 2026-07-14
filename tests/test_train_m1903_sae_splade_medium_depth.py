from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'train_m1903_sae_splade_medium_depth.py'
SPEC = importlib.util.spec_from_file_location('m1903_medium', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def metrics(
    *,
    pairwise: float,
    top1: float,
    nnz: float,
    max_df: float,
) -> dict[str, object]:
    cost = {'mean_nonzero': nnz, 'flops': 10.0, 'max_df': max_df}
    return {
        'kl': 1.0,
        'margin_mse': 2.0,
        'positive_top1': top1,
        'pairwise_agreement': pairwise,
        'query_cost': cost,
        'document_cost': cost,
        'finite': True,
    }


def sae_stage(ratio: float) -> dict[str, object]:
    baseline = {'reconstruction_mse': 100.0}
    selected = {'reconstruction': {'reconstruction_mse': 100.0 * ratio}}
    return {
        'baseline_reconstruction': baseline,
        'selected': selected,
    }


def test_reconstruction_key_prefers_lower_mse() -> None:
    left = {
        'reconstruction': {'reconstruction_mse': 10.0},
        'raw_ir': {'document_cost': {'max_df': 0.9}},
    }
    right = {
        'reconstruction': {'reconstruction_mse': 9.0},
        'raw_ir': {'document_cost': {'max_df': 1.0}},
    }
    assert MODULE.reconstruction_key(right) > MODULE.reconstruction_key(left)


def test_progress_gate_requires_rank_and_maxdf_gain() -> None:
    previous = metrics(pairwise=0.70, top1=0.30, nnz=300.0, max_df=1.0)
    control = metrics(pairwise=0.75, top1=0.35, nnz=250.0, max_df=0.8)
    candidate = metrics(pairwise=0.73, top1=0.33, nnz=310.0, max_df=0.90)
    branch = {
        'confirmation': candidate,
        'confirmation_gate': {'pass': True},
    }
    result = MODULE.final_gate(
        sae_stage=sae_stage(0.85),
        ir_branch=branch,
        control=control,
        reference={'sae_confirmation': previous},
    )
    assert result['authorize_official_data_scale'] is True
    assert result['authorize_native_fiqa'] is False


def test_progress_gate_rejects_universal_latent() -> None:
    previous = metrics(pairwise=0.70, top1=0.30, nnz=300.0, max_df=1.0)
    candidate = metrics(pairwise=0.73, top1=0.33, nnz=310.0, max_df=0.99)
    result = MODULE.final_gate(
        sae_stage=sae_stage(0.85),
        ir_branch={
            'confirmation': candidate,
            'confirmation_gate': {'pass': True},
        },
        control=previous,
        reference={'sae_confirmation': previous},
    )
    assert result['authorize_official_data_scale'] is False
    assert result['checks']['document_maxdf_improves'] is False

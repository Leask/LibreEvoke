from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'audit_m1680_vocabulary_transfer',
    SCRIPTS / 'audit_m1680_vocabulary_transfer.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_sparsemax_projects_rows_to_simplex() -> None:
    values = torch.tensor([[1.0, 0.0, -1.0], [0.5, 0.5, 0.5]])
    actual = MODULE.sparsemax(values)
    assert torch.all(actual >= 0.0)
    assert torch.allclose(actual.sum(dim=1), torch.ones(2))
    assert actual[0].tolist() == [1.0, 0.0, 0.0]


def test_zscore_transfer_matches_source_moments() -> None:
    source = torch.tensor([-2.0, 0.0, 2.0, 4.0])
    target = torch.tensor([-10.0, -1.0, 3.0, 20.0])
    actual = MODULE.zscore_transfer(source, target)
    assert torch.allclose(actual.mean(), source.mean(), atol=1.0e-6)
    assert torch.allclose(
        actual.std(unbiased=False),
        source.std(unbiased=False),
        atol=1.0e-6,
    )
    assert torch.argsort(actual).tolist() == torch.argsort(target).tolist()


def passing_payload() -> dict[str, object]:
    profile = {
        'head_row_norm_mean': 2.553,
        'token_activation_rate': 0.40,
        'positive_logit_p99_p50': 3.0,
        'finite': True,
    }
    return {
        'config': {'rescale_factor': 8.0},
        'interface': {
            'overlap_copy_max_error': 0.0,
            'bias_mean_error': 0.0,
            'bias_std_error': 0.0,
            'weights_tied': True,
            'semantic_topology': {
                'pairwise_cosine_spearman': 0.20,
                'semantic_anchor_topk_overlap': 0.08,
                'mean_control_anchor_topk_overlap': 0.01,
            },
        },
        'activation_profiles': {
            'native': profile,
            'rescaled_k8': {
                **profile,
                'head_row_norm_mean': 2.553 / 8.0,
            },
            'vt_pre_apc': profile,
            'vt_apc_c5': profile,
        },
    }


def test_gate_requires_complete_interface_and_activation_shape() -> None:
    actual = MODULE.gate(passing_payload())
    assert actual['authorize_500_step_mlm'] is True
    payload = passing_payload()
    payload['activation_profiles']['vt_pre_apc'][  # type: ignore[index]
        'token_activation_rate'
    ] = 0.8
    assert MODULE.gate(payload)['authorize_500_step_mlm'] is False

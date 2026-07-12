from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'calibrate_m1680b_activation_potential',
    SCRIPTS / 'calibrate_m1680b_activation_potential.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_quantile_shift_targets_requested_activation() -> None:
    values = np.arange(10000, dtype=np.float64)
    shift = MODULE.quantile_shift(values, 0.40)
    assert abs(float((values > shift).mean()) - 0.40) < 0.001


def passing_payload() -> dict[str, object]:
    profile = {
        'token_activation_rate': 0.40,
        'positive_logit_p99_p50': 3.0,
        'finite': True,
    }
    return {
        'inherited_checks': {
            'overall_mlm_improves': True,
            'new_token_mlm_improves': True,
            'overlap_geometry_preserved': True,
            'new_geometry_preserved': True,
        },
        'fitted_shift': 1.0,
        'weights_tied': True,
        'profiles': {
            'calibration': profile,
            'wikitext_heldout': profile,
            'msmarco_unlabeled': profile,
        },
    }


def test_calibration_gate_requires_cross_corpus_plateau() -> None:
    assert MODULE.calibration_gate(passing_payload())[
        'authorize_retrieval_canary'
    ] is True
    payload = passing_payload()
    payload['profiles']['msmarco_unlabeled'][  # type: ignore[index]
        'token_activation_rate'
    ] = 0.60
    assert MODULE.calibration_gate(payload)[
        'authorize_retrieval_canary'
    ] is False

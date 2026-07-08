import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.audit_m731_oracle_delta_safe_subspace import (  # noqa: E402
    best_passed_source_across_splits,
    decide,
    ridge_predict,
    source_gate,
)


def _gate(status: str) -> dict[str, str]:
    return {'status': status}


def test_best_passed_source_requires_all_eval_splits() -> None:
    gates = {
        'dev': {
            'pca_oracle_r32': _gate('passed'),
            'pca_oracle_r64': _gate('passed'),
        },
        'test': {
            'pca_oracle_r32': _gate('failed'),
            'pca_oracle_r64': _gate('passed'),
        },
    }

    source = best_passed_source_across_splits(
        gates,
        'pca_oracle_',
        required_splits=('dev', 'test'),
    )

    assert source == 'pca_oracle_r64'


def test_decide_does_not_promote_heldout_only_pass() -> None:
    payload = {
        'gates_by_split': {
            'dev': {'pca_oracle_r64': _gate('passed')},
            'test': {'pca_oracle_r64': _gate('failed')},
            'heldout': {
                'pca_oracle_r64': _gate('passed'),
                'ridge_oracle': _gate('passed'),
            },
        },
    }

    decision = decide(payload)

    assert decision['status'] == 'weak_aggregate_safe_subspace_only'
    assert decision['passed_pca_source_all_eval_splits'] is None
    assert decision['passed_pca_source_heldout_macro'] == 'pca_oracle_r64'


def test_source_gate_rejects_overlap_loss() -> None:
    baseline = {
        'candidate_upper_bound': 0.9,
        'dense_overlap_at_100': 0.95,
        'dense_overlap_at_256': 0.96,
        'recall_at_100': 0.8,
    }
    candidate = dict(baseline)
    candidate['dense_overlap_at_100'] = 0.94

    gate = source_gate(baseline=baseline, candidate=candidate)

    assert gate['status'] == 'failed'
    assert gate['checks']['dense_overlap_100_safe'] is False


def test_ridge_predict_recovers_linear_mapping() -> None:
    x_train = np.asarray([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ], dtype=np.float32)
    y_train = np.asarray([
        [2.0],
        [3.0],
        [5.0],
    ], dtype=np.float32)
    x_eval = np.asarray([[2.0, 1.0]], dtype=np.float32)

    predicted = ridge_predict(x_train, y_train, x_eval, ridge=1.0e-6)

    np.testing.assert_allclose(predicted, np.asarray([[7.0]]), atol=1.0e-4)

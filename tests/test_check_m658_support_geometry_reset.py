import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.check_m658_support_geometry_reset import build_decision


def payload(*, best_epoch: int = 1, final_delta: dict[str, float] | None = None):
    initial = {
        'doc_active_recall': 0.99,
        'doc_support_cosine': 0.98,
        'doc_support_kl': 0.10,
        'query_active_recall': 0.99,
        'query_support_cosine': 0.98,
        'query_support_kl': 0.10,
        'score_pearson_m549': 0.99,
        'top100_overlap_dense': 0.99,
        'top100_overlap_m549': 0.99,
    }
    final = dict(initial)
    for key, value in (final_delta or {}).items():
        final[key] += value
    return {
        'initial_summary': initial,
        'summary': final,
        'training': {
            'best_epoch': best_epoch,
            'best_global_step': 10 if best_epoch > 0 else 0,
        },
    }


def test_m658_gate_accepts_trained_support_safe_kl_improvement() -> None:
    decision = build_decision(
        payload(final_delta={
            'doc_support_kl': -0.01,
            'query_support_kl': -0.01,
            'top100_overlap_m549': 0.001,
        }),
        allow_epoch0=False,
        floor_tolerance=1.0e-7,
        improvement_tolerance=1.0e-7,
    )

    assert decision['status'] == 'support_geometry_gate_passed'
    assert not decision['failed_checks']


def test_m658_gate_rejects_epoch0_fallback() -> None:
    decision = build_decision(
        payload(best_epoch=0, final_delta={'doc_support_kl': -0.01}),
        allow_epoch0=False,
        floor_tolerance=1.0e-7,
        improvement_tolerance=1.0e-7,
    )

    assert decision['status'] == 'support_geometry_epoch0_fallback'
    assert 'trained_checkpoint_selected' in decision['failed_checks']


def test_m658_gate_rejects_floor_regression() -> None:
    decision = build_decision(
        payload(final_delta={
            'doc_active_recall': -0.01,
            'doc_support_kl': -0.01,
        }),
        allow_epoch0=False,
        floor_tolerance=1.0e-7,
        improvement_tolerance=1.0e-7,
    )

    assert decision['status'] == 'support_geometry_floor_failed'
    assert 'floor_doc_active_recall' in decision['failed_checks']

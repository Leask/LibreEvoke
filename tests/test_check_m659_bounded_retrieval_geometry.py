import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.check_m659_bounded_retrieval_geometry import build_decision


def test_m659_geometry_gate_passes_equal_candidate() -> None:
    baseline = {
        'doc_active_recall': 0.99,
        'doc_support_cosine': 0.99,
        'query_active_recall': 0.99,
        'query_support_cosine': 0.99,
        'top100_overlap_dense': 0.99,
        'top100_overlap_m549': 0.99,
    }

    decision = build_decision(
        baseline=baseline,
        candidate=dict(baseline),
        tolerance=1.0e-6,
    )

    assert decision['status'] == 'geometry_floor_passed'
    assert not decision['failed_checks']


def test_m659_geometry_gate_rejects_support_floor_regression() -> None:
    baseline = {
        'doc_active_recall': 0.99,
        'doc_support_cosine': 0.99,
        'query_active_recall': 0.99,
        'query_support_cosine': 0.99,
        'top100_overlap_dense': 0.99,
        'top100_overlap_m549': 0.99,
    }
    candidate = dict(baseline)
    candidate['top100_overlap_dense'] = 0.98

    decision = build_decision(
        baseline=baseline,
        candidate=candidate,
        tolerance=1.0e-6,
    )

    assert decision['status'] == 'geometry_floor_failed'
    assert 'floor_top100_overlap_dense' in decision['failed_checks']

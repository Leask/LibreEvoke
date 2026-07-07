from scripts.analyze_m688_head_risk_admission_gate import derived_features
from scripts.analyze_m688_head_risk_admission_gate import surface_for


def row(
    *,
    label: int = 1,
    split: str = 'train',
    top95: float = 1.0,
    recall: float = 1.0,
) -> dict:
    metrics = {
        'candidate_upper_bound': 1.0,
        'map_at_100': recall,
        'mrr_at_20': recall,
        'ndcg_at_10': recall,
        'recall_at_100': recall,
    }
    baseline_metrics = {
        'candidate_upper_bound': 1.0,
        'map_at_100': 0.5,
        'mrr_at_20': 0.5,
        'ndcg_at_10': 0.5,
        'recall_at_100': 0.5,
    }
    return {
        'atom_delta_all': {
            'gate_applied': True,
            'gate_score': 1.0,
            'metrics': metrics,
            'query_id': 'q',
            'top95_overlap': top95,
        },
        'baseline': {
            'gate_applied': False,
            'gate_score': 0.0,
            'metrics': baseline_metrics,
            'query_id': 'q',
            'top95_overlap': 1.0,
        },
        'dataset': 'd',
        'features': {
            'atom_abs_max': 2.0,
            'atom_abs_mean': 1.0,
            'fused_gap_95_101': 0.25,
            'selector_score_max': 0.8,
            'selector_score_mean': 0.4,
        },
        'label': label,
        'm674': {
            'gate_applied': True,
            'gate_score': 1.0,
            'metrics': baseline_metrics,
            'query_id': 'q',
            'top95_overlap': 1.0,
        },
        'm687_gate_applied': True,
        'm687_gate_score': 0.75,
        'query_id': 'q',
        'split': split,
    }


def test_derived_features_expose_top95_risk() -> None:
    features = derived_features(row(top95=0.995))

    assert features['atom_top95_overlap'] == 0.995
    assert features['atom_top95_pass_997'] == 0.0
    assert features['m687_gate_score_x_top95'] == 0.75 * 0.995
    assert features['selector_confidence_gap'] == 0.4
    assert features['atom_abs_mean_to_max'] == 0.5


def test_surface_for_applies_predictions() -> None:
    rows = [
        row(label=1, recall=0.8),
        row(label=0, recall=0.2),
    ]
    surface = surface_for(
        rows,
        name='candidate',
        predictions=[True, False],
    )

    candidate = surface['sources']['candidate']
    assert candidate['summary']['gate_apply_rate'] == 0.5
    assert candidate['delta_vs_baseline']['recall_at_100'] > 0.0

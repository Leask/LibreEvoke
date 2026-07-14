from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'train_m1902_sae_splade_depth_confirmation.py'
SPEC = importlib.util.spec_from_file_location('m1902_depth', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def metric(
    pairwise: float,
    *,
    top1: float = 0.8,
    kl: float = 1.0,
    nnz: float = 100.0,
) -> dict[str, object]:
    cost = {'mean_nonzero': nnz, 'flops': 10.0, 'max_df': 0.5}
    return {
        'kl': kl,
        'margin_mse': 2.0,
        'positive_top1': top1,
        'teacher_top1_agreement': top1,
        'pairwise_agreement': pairwise,
        'query_cost': cost,
        'document_cost': cost,
        'finite': True,
    }


def test_selection_ignores_failed_and_prefers_pairwise() -> None:
    evaluations = [
        {'step': 20, 'metrics': metric(0.8), 'gate': {'pass': False}},
        {'step': 40, 'metrics': metric(0.81), 'gate': {'pass': True}},
        {'step': 60, 'metrics': metric(0.83, kl=1.2), 'gate': {'pass': True}},
    ]
    assert MODULE.select_evaluation(evaluations)['step'] == 60


def test_selection_uses_kl_after_ranking_ties() -> None:
    evaluations = [
        {'step': 20, 'metrics': metric(0.8, kl=0.9), 'gate': {'pass': True}},
        {'step': 40, 'metrics': metric(0.8, kl=1.0), 'gate': {'pass': True}},
    ]
    assert MODULE.select_evaluation(evaluations)['step'] == 20


def test_validation_split_is_disjoint() -> None:
    rows = [{'id': index} for index in range(10)]
    selection, confirmation = MODULE.split_validation(
        rows,
        selection_rows=3,
        confirmation_rows=5,
    )
    assert [row['id'] for row in selection] == [0, 1, 2]
    assert [row['id'] for row in confirmation] == [3, 4, 5, 6, 7]


def test_final_gate_rejects_mature_control_cost_overrun() -> None:
    branches = {
        'standard_splade': {
            'confirmation': metric(0.8),
            'confirmation_gate': {'pass': True},
        },
        'sae_splade': {
            'confirmation': metric(0.82, nnz=120.0),
            'confirmation_gate': {'pass': True},
        },
    }
    result = MODULE.final_gate(branches, metric(0.8, nnz=100.0))
    assert result['authorize_native_fiqa'] is False
    assert result['checks']['sae_document_cost_safe_vs_control'] is False

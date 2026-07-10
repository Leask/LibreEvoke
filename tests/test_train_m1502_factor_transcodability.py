from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch


SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m1502_factor_transcodability import balanced_factor_loss
from train_m1502_factor_transcodability import gate_for_seeds
from train_m1502_factor_transcodability import parse_key
from train_m1502_factor_transcodability import stratified_split
from train_m1502_factor_transcodability import support_metrics


def test_parse_key() -> None:
    assert parse_key('fiqa\t123') == ('fiqa', '123')


def test_stratified_split_is_disjoint_and_covers_all_rows() -> None:
    keys = [
        (dataset, f'id-{index}')
        for dataset in ('fiqa', 'scidocs')
        for index in range(10)
    ]
    split = stratified_split(keys, seed=7)
    values = [set(rows.tolist()) for rows in split.values()]
    assert not values[0] & values[1]
    assert not values[0] & values[2]
    assert not values[1] & values[2]
    assert set.union(*values) == set(range(len(keys)))
    assert all(len(rows) > 0 for rows in values)


def test_balanced_loss_penalizes_active_and_inactive_entries() -> None:
    target = torch.tensor([[1.0, 0.0]])
    perfect = balanced_factor_loss(target, target)
    active_error = balanced_factor_loss(torch.tensor([[0.0, 0.0]]), target)
    inactive_error = balanced_factor_loss(torch.tensor([[1.0, 1.0]]), target)
    assert float(perfect) == 0.0
    assert float(active_error) > 0.0
    assert float(inactive_error) > 0.0


def test_support_metrics_reports_exact_support() -> None:
    target = np.asarray([[1.0, 0.0, -2.0, 0.0]])
    actual = support_metrics(target, target, topk=2)
    assert actual['cosine'] == pytest.approx(1.0)
    assert actual['support_precision'] == 1.0
    assert actual['support_recall'] == 1.0


def seed_row(epoch: int, recovery: float, utility: float) -> dict[str, object]:
    return {
        'retrieval': {
            'predicted': {'utility_delta': utility},
            'recovery': recovery,
        },
        'training': {'best_epoch': epoch},
    }


def test_gate_requires_recovery_non_epoch0_and_positive_seeds() -> None:
    passing = [
        seed_row(3, 0.8, 0.1),
        seed_row(4, 0.7, 0.1),
        seed_row(5, 0.75, -0.1),
    ]
    gate = gate_for_seeds(passing)
    assert gate['passed']

    passing[0]['training']['best_epoch'] = 0
    gate = gate_for_seeds(passing)
    assert not gate['passed']

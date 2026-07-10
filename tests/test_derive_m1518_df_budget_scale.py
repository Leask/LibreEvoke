from __future__ import annotations

import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from derive_m1518_df_budget_scale import derive_budget_scale  # noqa: E402


def training_row(
    step: int,
    *,
    flops_d: float,
    active: bool,
) -> dict:
    return {
        'kind': 'training',
        'optimizer_step': step,
        'kl': 0.25,
        'flops_q': 400.0,
        'flops_d': flops_d,
        'df_weights_active': active,
    }


def test_derives_scale_from_first_causally_paired_active_batch() -> None:
    flops = {
        100: training_row(100, flops_d=600.0, active=False),
        101: training_row(101, flops_d=600.0, active=False),
    }
    df_flops = {
        100: training_row(100, flops_d=600.0, active=False),
        101: training_row(101, flops_d=200.0, active=True),
    }

    payload = derive_budget_scale(flops, df_flops)

    assert payload['optimizer_step'] == 101
    assert payload['df_loss_scale'] == pytest.approx(3.0)
    assert payload['uses_qrels'] is False


def test_rejects_nonpaired_first_active_batch() -> None:
    flops = {101: training_row(101, flops_d=600.0, active=False)}
    df_flops = {101: training_row(101, flops_d=200.0, active=True)}
    df_flops[101]['kl'] = 0.30

    with pytest.raises(RuntimeError, match='not causally paired'):
        derive_budget_scale(flops, df_flops)

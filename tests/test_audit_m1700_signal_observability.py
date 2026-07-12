from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1700_signal_observability.py'
)
SPEC = importlib.util.spec_from_file_location('m1700_signal', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_ranking_observations_tracks_rank_and_margin() -> None:
    scores = torch.tensor([[3.0, 2.0, 1.0], [4.0, 3.0, 2.0]])
    positives = torch.tensor([0, 1])
    observed = MODULE.ranking_observations(scores, positives)
    assert observed['rank'].tolist() == [1, 2]
    assert observed['margin'].tolist() == [1.0, -1.0]


def metric(top1: float, loss: float, pairwise: float = 1.0) -> dict:
    return {
        'positive_top1': top1,
        'infonce': loss,
        'pairwise_accuracy': pairwise,
    }


def test_signal_decision_prefers_large_pool_when_informative() -> None:
    gate = MODULE.signal_decision(
        metric(0.98, 0.02),
        metric(0.70, 0.50, 0.90),
    )
    assert gate['decision'] == 'authorize_s1_gradcache_mechanism_canary'


def test_signal_decision_uses_rlhn_when_broad_is_saturated() -> None:
    gate = MODULE.signal_decision(
        metric(1.0, 0.0001),
        metric(0.80, 0.20, 0.95),
    )
    assert gate['decision'] == 'authorize_s1_rlhn_mechanism_canary'


def test_signal_decision_stops_when_both_are_saturated() -> None:
    gate = MODULE.signal_decision(
        metric(1.0, 0.0001),
        metric(1.0, 0.0001, 1.0),
    )
    assert gate['decision'] == 'stop_m1700_before_training'

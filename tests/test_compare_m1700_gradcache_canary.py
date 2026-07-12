from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'compare_m1700_gradcache_canary.py'
)
SPEC = importlib.util.spec_from_file_location('m1700_compare', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def metrics(
    loss: tuple[float, float],
    top1: tuple[float, float],
    mrr: tuple[float, float],
    pairwise: tuple[float, float] = (1.0, 1.0),
) -> tuple[dict, dict]:
    names = {
        'infonce': loss,
        'positive_top1': top1,
        'positive_mrr': mrr,
        'pairwise_accuracy': pairwise,
    }
    root = {
        name: {
            'root': values[0],
            'candidate': values[1],
            'delta': values[1] - values[0],
        }
        for name, values in names.items()
    }
    return root, root


def test_decide_authorizes_short_broad_run() -> None:
    broad, hard = metrics(
        (1.0, 0.98),
        (0.9, 0.9),
        (0.95, 0.95),
        (0.9, 0.9),
    )
    gate = MODULE.decide(
        canary_pass=True,
        broad=broad,
        hard=hard,
    )
    assert gate['decision'] == 'authorize_s1_fixed_50_update_broad_run'


def test_decide_skips_broad_when_validation_does_not_improve() -> None:
    broad, hard = metrics(
        (1.0, 1.0),
        (0.9, 0.9),
        (0.95, 0.95),
        (0.9, 0.9),
    )
    gate = MODULE.decide(
        canary_pass=True,
        broad=broad,
        hard=hard,
    )
    assert gate['decision'] == (
        'skip_broad_and_authorize_rlhn_mechanism_canary'
    )

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'train_m1691_paper_schedule_sparse_kd.py'
)
SPEC = importlib.util.spec_from_file_location('m1691_train', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_absolute_linear_schedule_matches_author_clock() -> None:
    kwargs = {
        'base': 2.0e-5,
        'warmup_steps': 6000,
        'total_steps': 100000,
    }
    assert MODULE.linear_learning_rate(0, **kwargs) == 0.0
    assert MODULE.linear_learning_rate(6000, **kwargs) == 2.0e-5
    assert MODULE.linear_learning_rate(100000, **kwargs) == 0.0
    assert abs(
        MODULE.linear_learning_rate(2000, **kwargs) - 6.666666666666667e-6
    ) < 1.0e-15

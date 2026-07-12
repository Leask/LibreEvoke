from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'compare_m1691_paper_schedule_sparse_kd.py'
)
SPEC = importlib.util.spec_from_file_location('m1691_compare', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_load_summary_rejects_wrong_schema(tmp_path: Path) -> None:
    path = tmp_path / 'summary.json'
    path.write_text(
        json.dumps({'schema': 'wrong', 'branch': 'stored_cross_kd'}),
        encoding='utf-8',
    )
    with pytest.raises(ValueError, match='invalid M1691 branch schema'):
        MODULE.load_summary(path, 'stored_cross_kd')

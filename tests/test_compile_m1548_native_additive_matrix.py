from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'compile_m1548_native_additive_matrix.py'
SPEC = importlib.util.spec_from_file_location('m1548_compile', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def write_batch(path: Path, dataset: str) -> None:
    path.write_text(
        json.dumps(
            {
                'schema': 'm1548_native_additive_tail_v1',
                'datasets': [{'dataset': dataset, 'query_rows': []}],
            }
        ),
        encoding='utf-8',
    )


def test_load_datasets_strips_query_rows(tmp_path: Path) -> None:
    path = tmp_path / 'batch.json'
    write_batch(path, 'a')

    datasets = MODULE.load_datasets([path])

    assert datasets == [{'dataset': 'a'}]


def test_load_datasets_rejects_duplicates(tmp_path: Path) -> None:
    left = tmp_path / 'left.json'
    right = tmp_path / 'right.json'
    write_batch(left, 'a')
    write_batch(right, 'a')

    with pytest.raises(ValueError, match='duplicate'):
        MODULE.load_datasets([left, right])

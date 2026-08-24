from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'qualify_full_rebuild_rss.py'
SPEC = importlib.util.spec_from_file_location(
    'qualify_full_rebuild_rss',
    SCRIPT,
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_qualification_accepts_ready_valid_index() -> None:
    catalog = {'present': True, 'valid': True, 'ready': True}

    assert MODULE.qualification_errors(0, 'bench.index', catalog) == []


def test_qualification_rejects_missing_index() -> None:
    errors = MODULE.qualification_errors(
        0,
        'bench.index',
        {'present': False},
    )

    assert errors == ['qualified index is absent: bench.index']


def test_qualification_rejects_invalid_or_unready_index() -> None:
    errors = MODULE.qualification_errors(
        0,
        'bench.index',
        {'present': True, 'valid': False, 'ready': False},
    )

    assert errors == [
        'qualified index is not valid: bench.index',
        'qualified index is not ready: bench.index',
    ]


def test_qualification_preserves_psql_failure() -> None:
    errors = MODULE.qualification_errors(3, None, None)

    assert errors == ['psql exited with status 3']

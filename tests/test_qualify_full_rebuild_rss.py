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


def test_memory_qualification_accepts_bounded_rss_without_swap() -> None:
    observed, errors = MODULE.memory_qualification(
        {
            'ii42 build: heap scan': {
                'status_VmHWM_bytes': 512 * 1024 * 1024,
                'status_VmSwap_bytes': 0,
            },
            'ii42 build: segment publish': {
                'status_VmHWM_bytes': 768 * 1024 * 1024,
                'smaps_Swap_bytes': 0,
            },
        },
        1024 * 1024 * 1024,
        0,
    )

    assert observed == {
        'peak_rss_bytes': 768 * 1024 * 1024,
        'peak_swap_bytes': 0,
    }
    assert errors == []


def test_memory_qualification_rejects_rss_or_swap_over_limit() -> None:
    observed, errors = MODULE.memory_qualification(
        {
            'ii42 build: COW publish': {
                'status_VmHWM_bytes': 2 * 1024 * 1024 * 1024,
                'status_VmSwap_bytes': 4096,
            },
        },
        1024 * 1024 * 1024,
        0,
    )

    assert observed == {
        'peak_rss_bytes': 2 * 1024 * 1024 * 1024,
        'peak_swap_bytes': 4096,
    }
    assert errors == [
        'full rebuild peak RSS exceeds limit: '
        '2147483648 > 1073741824 bytes',
        'full rebuild peak swap exceeds limit: 4096 > 0 bytes',
    ]


def test_memory_qualification_rejects_missing_telemetry() -> None:
    observed, errors = MODULE.memory_qualification({}, 1024, 0)

    assert observed == {
        'peak_rss_bytes': None,
        'peak_swap_bytes': None,
    }
    assert errors == [
        'full rebuild RSS telemetry is missing',
        'full rebuild swap telemetry is missing',
    ]

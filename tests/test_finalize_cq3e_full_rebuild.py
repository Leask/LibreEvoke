from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'finalize_cq3e_full_rebuild.py'
)
SPEC = importlib.util.spec_from_file_location(
    'finalize_cq3e_full_rebuild',
    MODULE_PATH,
)
assert SPEC is not None
assert SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def bounded_build_report() -> dict[str, object]:
    return {
        'application_name': 'ii42_cq3e',
        'completed_unix': 200.0,
        'index': 'bench.candidate_idx',
        'status': 'completed',
        'psql_returncode': 0,
        'memory_limits': {
            'max_rss_bytes': 1_000,
            'max_swap_bytes': 0,
        },
        'phase_peaks': {
            'ii42 build: heap scan': {
                'status_VmHWM_bytes': 700,
                'status_VmSwap_bytes': 0,
            },
        },
        'memory_observed': {
            'peak_backend_rss_bytes': 700,
            'peak_backend_swap_bytes': 0,
            'peak_family_hwm_bytes': None,
            'peak_family_private_bytes': None,
            'peak_family_pss_bytes': None,
            'peak_family_swap_bytes': None,
            'peak_rss_bytes': 700,
            'peak_runtime_worker_hwm_bytes': None,
            'peak_swap_bytes': 0,
        },
        'qualification_errors': [],
        'binary': {
            'binding': {
                'qualified': True,
            },
        },
    }


def bounded_family_report() -> dict[str, object]:
    return {
        'application_name': 'ii42_cq3e',
        'completed_unix': 201.0,
        'status': 'completed',
        'qualified': True,
        'sample_count': 10,
        'memory_limits': {
            'max_rss_bytes': 1_000,
            'max_swap_bytes': 0,
        },
        'family_phase_peaks': {
            'ii42 build: heap scan': {
                'family_MaxProcessHwm_bytes': 900,
                'family_Private_bytes': 850,
                'family_Pss_bytes': 880,
                'family_Swap_bytes': 0,
                'runtime_worker_Hwm_bytes': 900,
            },
        },
        'memory_observed': {
            'peak_backend_rss_bytes': None,
            'peak_backend_swap_bytes': None,
            'peak_family_hwm_bytes': 900,
            'peak_family_private_bytes': 850,
            'peak_family_pss_bytes': 880,
            'peak_family_swap_bytes': 0,
            'peak_rss_bytes': 900,
            'peak_runtime_worker_hwm_bytes': 900,
            'peak_swap_bytes': 0,
        },
        'qualification_errors': [],
    }


def test_reports_accept_complete_bounded_evidence() -> None:
    assert MODULE.build_report_errors(bounded_build_report()) == []
    assert MODULE.family_report_errors(
        bounded_family_report(),
        'ii42_cq3e',
    ) == []
    assert MODULE.cross_report_errors(
        bounded_build_report(),
        bounded_family_report(),
        'bench.candidate_idx',
    ) == []


def test_build_report_fails_closed_without_completion_or_limits() -> None:
    report = bounded_build_report()
    report['status'] = 'running'
    del report['memory_limits']

    assert MODULE.build_report_errors(report) == [
        'full rebuild report has no complete memory limits',
        'full rebuild report is not completed',
    ]


def test_build_report_requires_loaded_binary_binding() -> None:
    report = bounded_build_report()
    del report['binary']

    assert MODULE.build_report_errors(report) == [
        'loaded extension binary binding is missing',
    ]


def test_family_report_recomputes_memory_and_identity() -> None:
    report = bounded_family_report()
    report['application_name'] = 'other'
    report['family_phase_peaks']['ii42 build: heap scan'][
        'runtime_worker_Hwm_bytes'
    ] = 1_100

    assert MODULE.family_report_errors(report, 'ii42_cq3e') == [
        'full rebuild peak RSS exceeds limit: 1100 > 1000 bytes',
        'process-family application identity differs',
        'process-family recorded memory summary is inconsistent',
    ]


def test_catalog_requires_present_valid_ready_nonempty_index() -> None:
    assert MODULE.catalog_errors('idx', {'present': False}) == [
        'index is absent: idx',
    ]
    assert MODULE.catalog_errors(
        'idx',
        {
            'present': True,
            'valid': False,
            'ready': False,
            'bytes': 0,
        },
    ) == [
        'index is not valid: idx',
        'index is not ready: idx',
        'index has no physical bytes: idx',
    ]


def test_cross_report_requires_identity_phase_and_completion_coverage() -> None:
    build = bounded_build_report()
    family = bounded_family_report()
    family['family_phase_peaks'] = {'postgres: loading tuples': {}}
    family['completed_unix'] = 199.0

    assert MODULE.cross_report_errors(
        build,
        family,
        'bench.other_idx',
    ) == [
        'full rebuild candidate index identity differs',
        'process-family observation ended before the rebuild',
        'process-family report does not cover every build phase',
    ]

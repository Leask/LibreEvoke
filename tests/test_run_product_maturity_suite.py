from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_product_maturity_suite


def test_failed_step_is_persisted_before_suite_stops(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = tmp_path / 'maturity.json'
    args = SimpleNamespace(
        pg_bin=tmp_path / 'pg-bin',
        package_root=tmp_path / 'package',
        output=output,
        lifecycle_docs=10,
        benchmark_docs=10,
        benchmark_repeats=1,
        benchmark_concurrency=1,
        model_path=None,
        skip_benchmark=True,
        include_restart_smoke=False,
        restart_wait_seconds=1.0,
    )
    monkeypatch.setattr(
        run_product_maturity_suite,
        'parse_args',
        lambda: args,
    )
    monkeypatch.setattr(
        run_product_maturity_suite,
        'run_step',
        lambda name, cmd: {
            'name': name,
            'command': [str(item) for item in cmd],
            'returncode': 7,
            'elapsed_ms': 1.0,
            'stdout_tail': '',
            'stderr_tail': 'expected failure',
        },
    )
    monkeypatch.setattr(
        run_product_maturity_suite,
        'inspect_package_binding',
        lambda package_root, pg_bin: {
            'passed': True,
            'fingerprint': 'stable-package',
        },
    )

    assert run_product_maturity_suite.main() == 1

    result = json.loads(output.read_text(encoding='utf-8'))
    assert result['passed'] is False
    assert result['failed_step'] == 'product convergence inventory'
    assert result['package_binding']['stable'] is True
    assert len(result['steps']) == 1
    assert result['steps'][0]['name'] == 'product convergence inventory'
    assert result['steps'][0]['returncode'] == 7
    assert result['steps'][0]['stderr_tail'] == 'expected failure'


def test_package_mismatch_stops_before_product_steps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = tmp_path / 'maturity.json'
    args = SimpleNamespace(
        pg_bin=tmp_path / 'pg-bin',
        package_root=tmp_path / 'package',
        output=output,
        lifecycle_docs=10,
        benchmark_docs=10,
        benchmark_repeats=1,
        benchmark_concurrency=1,
        model_path=None,
        skip_benchmark=True,
        include_restart_smoke=False,
        restart_wait_seconds=1.0,
    )
    monkeypatch.setattr(
        run_product_maturity_suite,
        'parse_args',
        lambda: args,
    )
    monkeypatch.setattr(
        run_product_maturity_suite,
        'inspect_package_binding',
        lambda package_root, pg_bin: {
            'passed': False,
            'errors': ['package binding mismatch: ii42.so'],
        },
    )
    called = False

    def unexpected_run(name: str, cmd: list[str | Path]) -> dict[str, object]:
        nonlocal called
        called = True
        raise AssertionError(f'unexpected step: {name}')

    monkeypatch.setattr(
        run_product_maturity_suite,
        'run_step',
        unexpected_run,
    )

    assert run_product_maturity_suite.main() == 1
    assert called is False
    result = json.loads(output.read_text(encoding='utf-8'))
    assert result['passed'] is False
    assert result['failed_step'] == 'staged package binding preflight'
    assert result['steps'] == []


def test_compare_package_artifact_detects_content_and_symlink_changes(
    tmp_path: Path,
) -> None:
    staged_file = tmp_path / 'stage-file'
    installed_file = tmp_path / 'installed-file'
    staged_file.write_bytes(b'same')
    installed_file.write_bytes(b'same')

    matching = run_product_maturity_suite.compare_package_artifact(
        staged_file,
        installed_file,
    )
    assert matching['matched'] is True

    installed_file.write_bytes(b'different')
    mismatch = run_product_maturity_suite.compare_package_artifact(
        staged_file,
        installed_file,
    )
    assert mismatch['matched'] is False

    staged_link = tmp_path / 'stage-link'
    installed_link = tmp_path / 'installed-link'
    staged_link.symlink_to('libonnxruntime.so.1')
    installed_link.symlink_to('libonnxruntime.so.1')
    assert run_product_maturity_suite.compare_package_artifact(
        staged_link,
        installed_link,
    )['matched'] is True

    installed_link.unlink()
    installed_link.symlink_to('libonnxruntime.so.2')
    assert run_product_maturity_suite.compare_package_artifact(
        staged_link,
        installed_link,
    )['matched'] is False


def test_extension_sql_artifacts_include_all_upgrade_paths(
    tmp_path: Path,
) -> None:
    install = tmp_path / 'ii42--0.2.0.sql'
    incoming = tmp_path / 'ii42--0.1.2--0.2.0.sql'
    outgoing = tmp_path / 'ii42--0.2.0--0.2.1.sql'
    unrelated = tmp_path / 'other--0.1.2--0.2.0.sql'
    for path in (install, incoming, outgoing, unrelated):
        path.touch()

    assert run_product_maturity_suite.extension_sql_artifacts(
        tmp_path,
        '0.2.0',
    ) == [install, incoming, outgoing]


def test_maturity_suite_includes_versioned_upgrade_smoke(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = tmp_path / 'maturity.json'
    args = SimpleNamespace(
        pg_bin=tmp_path / 'pg-bin',
        package_root=tmp_path / 'package',
        output=output,
        lifecycle_docs=10,
        benchmark_docs=10,
        benchmark_repeats=1,
        benchmark_concurrency=1,
        model_path=None,
        skip_benchmark=True,
        include_restart_smoke=False,
        restart_wait_seconds=1.0,
    )
    monkeypatch.setattr(
        run_product_maturity_suite,
        'parse_args',
        lambda: args,
    )
    monkeypatch.setattr(
        run_product_maturity_suite,
        'inspect_package_binding',
        lambda package_root, pg_bin: {
            'passed': True,
            'fingerprint': 'stable-package',
        },
    )
    commands: dict[str, list[str]] = {}

    def record_step(
        name: str,
        cmd: list[str | Path],
    ) -> dict[str, object]:
        commands[name] = [str(item) for item in cmd]
        return {
            'name': name,
            'command': commands[name],
            'returncode': 0,
            'elapsed_ms': 1.0,
            'stdout_tail': '',
            'stderr_tail': '',
        }

    monkeypatch.setattr(
        run_product_maturity_suite,
        'run_step',
        record_step,
    )

    assert run_product_maturity_suite.main() == 0
    name = 'isolated extension 0.1.2 to 0.2.0 upgrade smoke'
    assert commands[name][-3:] == [
        'scripts/test_extension_upgrade_temp_pg.py',
        '--pg-bin',
        str(args.pg_bin),
    ]

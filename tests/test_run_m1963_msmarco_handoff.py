from __future__ import annotations

import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'run_m1963_msmarco_handoff_spark.sh'


def run_handoff(tmp_path: Path, verifier_source: str) -> subprocess.CompletedProcess[str]:
    verifier = tmp_path / 'verify.py'
    verifier.write_text(verifier_source, encoding='utf-8')
    runner = tmp_path / 'runner.sh'
    runner.write_text(
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'test -f "${VERIFY_MARKER}"\n'
        'test "${DATASETS}" = msmarco\n'
        'printf "ran\\n" > "${RUNNER_MARKER}"\n',
        encoding='utf-8',
    )
    runner.chmod(0o755)
    meminfo = tmp_path / 'meminfo'
    meminfo.write_text(
        'MemTotal:       125829120 kB\n'
        'MemAvailable:   125829120 kB\n',
        encoding='utf-8',
    )

    environment = os.environ.copy()
    environment.update(
        {
            'M1960_ROOT': str(tmp_path / 'm1960'),
            'M1963_ROOT': str(tmp_path / 'm1963'),
            'MEMINFO_PATH': str(meminfo),
            'RUNNER': str(runner),
            'VERIFY_MARKER': str(tmp_path / 'verified'),
            'VERIFY_SCRIPT': str(verifier),
            'RUNNER_MARKER': str(tmp_path / 'ran'),
            'WAIT_PID': '999999',
        }
    )
    return subprocess.run(
        ['bash', str(SCRIPT)],
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )


def test_rejects_invalid_wait_pid() -> None:
    environment = os.environ.copy()
    environment['WAIT_PID'] = 'invalid'
    result = subprocess.run(
        ['bash', str(SCRIPT)],
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )

    assert result.returncode == 64
    assert 'WAIT_PID must be a positive process ID' in result.stderr


def test_verifies_surface_before_starting_runner(tmp_path: Path) -> None:
    result = run_handoff(
        tmp_path,
        'from pathlib import Path\n'
        'import os\n'
        'Path(os.environ["VERIFY_MARKER"]).write_text("ok")\n',
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'verified').read_text(encoding='utf-8') == 'ok'
    assert (tmp_path / 'ran').read_text(encoding='utf-8') == 'ran\n'


def test_verifier_failure_blocks_runner(tmp_path: Path) -> None:
    result = run_handoff(tmp_path, 'raise SystemExit(9)\n')

    assert result.returncode == 9
    assert not (tmp_path / 'ran').exists()


def test_low_available_memory_blocks_exact_bmp(tmp_path: Path) -> None:
    meminfo = tmp_path / 'low-meminfo'
    meminfo.write_text(
        'MemTotal:       125829120 kB\n'
        'MemAvailable:    67108864 kB\n',
        encoding='utf-8',
    )
    environment = os.environ.copy()
    environment.update(
        {
            'MEMINFO_PATH': str(meminfo),
            'MIN_MEM_AVAILABLE_GIB': '104',
            'M1960_ROOT': str(tmp_path / 'm1960'),
            'M1963_ROOT': str(tmp_path / 'm1963'),
            'RUNNER': str(tmp_path / 'runner.sh'),
            'VERIFY_SCRIPT': str(tmp_path / 'verify.py'),
            'WAIT_PID': '999999',
        }
    )
    (tmp_path / 'runner.sh').write_text('exit 99\n', encoding='utf-8')
    (tmp_path / 'verify.py').write_text('# fixture\n', encoding='utf-8')

    result = subprocess.run(
        ['bash', str(SCRIPT)],
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )

    assert result.returncode == 75
    assert 'requires 104 GiB available' in result.stderr

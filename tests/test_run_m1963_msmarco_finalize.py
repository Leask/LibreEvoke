from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'run_m1963_msmarco_finalize_local.sh'
CHECKPOINT_SHA256 = (
    '49dfd1e8de9cbbe270c1f98793157101f1892cf3dd32d10033ead66d47e2360b'
)


def write_executable(path: Path, source: str) -> None:
    path.write_text(source, encoding='utf-8')
    path.chmod(0o755)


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


def test_finalizes_only_after_verified_outputs(tmp_path: Path) -> None:
    calls = tmp_path / 'calls.log'
    local_m1963 = tmp_path / 'local-m1963'
    remote_summary = tmp_path / 'remote-summary.json'
    remote_summary.write_text(
        json.dumps(
            {
                'schema': 'm1963_m190_bmp_quality_v1',
                'dataset': 'msmarco',
                'checkpoint_sha256': CHECKPOINT_SHA256,
                'quality_surface': 'all_queries_official_bmp_top1000',
                'gate': {
                    'exactness_pass': True,
                    'sample_recall_retention_pass': True,
                },
            }
        ),
        encoding='utf-8',
    )

    ssh = tmp_path / 'ssh'
    write_executable(
        ssh,
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'printf "ssh %s\\n" "$*" >> "${CALLS}"\n'
        'exit 1\n',
    )
    rsync = tmp_path / 'rsync'
    write_executable(
        rsync,
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'printf "rsync\\n" >> "${CALLS}"\n'
        'cp "${REMOTE_SUMMARY_FIXTURE}" "${@: -1}"\n',
    )
    sync = tmp_path / 'sync.sh'
    write_executable(
        sync,
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'test "${DATASETS}" = msmarco\n'
        'printf "sync\\n" >> "${CALLS}"\n',
    )
    archive = tmp_path / 'archive.sh'
    write_executable(
        archive,
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'test "$1" = msmarco\n'
        'printf "archive\\n" >> "${CALLS}"\n',
    )
    summarizer = tmp_path / 'summarize.py'
    summarizer.write_text(
        'from pathlib import Path\n'
        'import os\n'
        'Path(os.environ["CALLS"]).open("a").write("summarize\\n")\n',
        encoding='utf-8',
    )

    environment = os.environ.copy()
    environment.update(
        {
            'ARCHIVE_SCRIPT': str(archive),
            'CALLS': str(calls),
            'LOCAL_M1960_ROOT': str(tmp_path / 'local-m1960'),
            'LOCAL_M1963_ROOT': str(local_m1963),
            'OUTPUT_REPORT': str(tmp_path / 'report.md'),
            'REMOTE_HOST': 'fake-host',
            'REMOTE_M1960_ROOT': '/remote/m1960',
            'REMOTE_M1963_ROOT': '/remote/m1963',
            'REMOTE_SUMMARY_FIXTURE': str(remote_summary),
            'REPO_ROOT': str(ROOT),
            'RSYNC_BIN': str(rsync),
            'SSH_BIN': str(ssh),
            'SUMMARIZER': str(summarizer),
            'SYNC_SCRIPT': str(sync),
            'WAIT_PID': '999999',
        }
    )
    result = subprocess.run(
        ['bash', str(SCRIPT)],
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert calls.read_text(encoding='utf-8').splitlines() == [
        'ssh -o BatchMode=yes -o ControlMaster=no '
        '-o ControlPath=none -o ServerAliveInterval=60 '
        '-o ServerAliveCountMax=5 -T fake-host kill -0 \'999999\'',
        'sync',
        'rsync',
        'archive',
        'summarize',
    ]

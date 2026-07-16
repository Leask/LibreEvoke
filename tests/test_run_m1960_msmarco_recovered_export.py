from __future__ import annotations

import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'run_m1960_msmarco_recovered_export_spark.sh'


def write_executable(path: Path, source: str) -> None:
    path.write_text(source, encoding='utf-8')
    path.chmod(0o755)


def test_verification_precedes_export_and_surface_gate(tmp_path: Path) -> None:
    run_root = tmp_path / 'run'
    recovered = run_root / 'recovered' / 'msmarco'
    source_scripts = run_root / 'source' / 'scripts'
    checkpoint = run_root / 'checkpoints' / 'model.pt'
    diffsae = tmp_path / 'diffsae' / 'src' / 'diffsae'
    for directory in (
        recovered,
        source_scripts,
        checkpoint.parent,
        diffsae,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    for name in (
        'documents.jsonl',
        'queries.jsonl',
        'quality_qrels.json',
        'official_prepare_summary.json',
    ):
        (recovered / name).write_text('fixture\n', encoding='utf-8')
    checkpoint.write_text('checkpoint\n', encoding='utf-8')
    verifier = source_scripts / 'historical.py'
    exporter = source_scripts / 'export.py'
    surface_verifier = source_scripts / 'surface.py'
    m110_eval = source_scripts / 'm110.py'
    sae_common = source_scripts / 'common.py'
    for path in (
        verifier,
        exporter,
        surface_verifier,
        m110_eval,
        sae_common,
    ):
        path.write_text('fixture\n', encoding='utf-8')

    calls = tmp_path / 'calls.log'
    python = tmp_path / 'python'
    write_executable(
        python,
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'printf "python %s\\n" "$1" >> "${CALLS}"\n',
    )
    docker = tmp_path / 'docker'
    write_executable(
        docker,
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'printf "docker %s\\n" "$*" >> "${CALLS}"\n',
    )
    environment = os.environ.copy()
    environment.update({
        'CALLS': str(calls),
        'CHECKPOINT': str(checkpoint),
        'DIFFSAE_ROOT': str(tmp_path / 'diffsae'),
        'DOCKER_BIN': str(docker),
        'EXPORT_SCRIPT': str(exporter),
        'M110_EVAL_SCRIPT': str(m110_eval),
        'PYTHON_BIN': str(python),
        'RECOVERED_ROOT': str(recovered),
        'RUN_ROOT': str(run_root),
        'SAE_COMMON_SCRIPT': str(sae_common),
        'SOURCE_ROOT': str(run_root / 'source'),
        'SURFACE_VERIFY_SCRIPT': str(surface_verifier),
        'VERIFY_SCRIPT': str(verifier),
    })
    result = subprocess.run(
        ['bash', str(SCRIPT)],
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    lines = calls.read_text(encoding='utf-8').splitlines()
    assert lines[0] == f'python {verifier}'
    assert lines[1].startswith('docker run --rm --gpus all')
    assert lines[2] == f'python {surface_verifier}'


def test_missing_recovered_file_stops_before_export(tmp_path: Path) -> None:
    environment = os.environ.copy()
    environment.update({
        'RECOVERED_ROOT': str(tmp_path / 'missing'),
        'RUN_ROOT': str(tmp_path / 'run'),
    })
    result = subprocess.run(
        ['bash', str(SCRIPT)],
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )

    assert result.returncode == 66
    assert 'missing recovered MSMARCO input' in result.stderr

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts' / 'run_m1911_selected_seed_bmp_spark.sh'


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding='utf-8')


def prepare_surface(tmp_path: Path, *, fiqa_seed: int = 1911) -> dict[str, str]:
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    flock = bin_dir / 'flock'
    flock.write_text('#!/usr/bin/env bash\nexit 0\n', encoding='utf-8')
    flock.chmod(0o755)
    checkpoint = tmp_path / 'training' / 'seed-1911.pt'
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b'checkpoint')
    training_summary = tmp_path / 'training' / 'summary.json'
    write_json(
        training_summary,
        {
            'schema': 'm1911_nomic_latent_terms_sae_v1',
            'selected_seed': 1911,
            'selected_checkpoint': str(checkpoint),
        },
    )
    fiqa_summary = tmp_path / 'fiqa-summary' / 'summary.json'
    write_json(
        fiqa_summary,
        {
            'schema': 'm1911_nomic_latent_terms_fiqa_summary_v1',
            'selected_seed': fiqa_seed,
        },
    )
    surface_root = tmp_path / 'surfaces'
    write_json(
        surface_root / 'seed-1911' / 'summary.json',
        {'config': {'checkpoint': str(checkpoint)}},
    )
    fake_runner = tmp_path / 'fake-bmp-runner.sh'
    fake_runner.write_text(
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'touch "${RUN_ROOT_MARKER}"\n'
        'mkdir -p "${RUN_DIR}/m1910-full-fiqa-b16-u32-v1"\n'
        'mkdir -p "${RUN_DIR}/m1910-prune1-fiqa-b16-u32-v1"\n'
        'printf "{}\\n" > '
        '"${RUN_DIR}/m1910-full-fiqa-b16-u32-v1/summary.json"\n'
        'printf "{}\\n" > '
        '"${RUN_DIR}/m1910-prune1-fiqa-b16-u32-v1/summary.json"\n',
        encoding='utf-8',
    )
    fake_runner.chmod(0o755)
    return {
        'M1900_BASE': str(tmp_path / 'm1900'),
        'M1910_BASE': str(tmp_path / 'm1910'),
        'RUN_ROOT': str(tmp_path / 'bmp-run'),
        'SOURCE_DIR': str(ROOT),
        'TRAINING_SUMMARY': str(training_summary),
        'FIQA_SUMMARY': str(fiqa_summary),
        'SURFACE_ROOT': str(surface_root),
        'RUNNER': str(fake_runner),
        'LOCK_DIR': str(tmp_path / 'locks'),
        'RUN_ROOT_MARKER': str(tmp_path / 'runner-called'),
        'PATH': f'{bin_dir}:{os.environ["PATH"]}',
    }


def run_wrapper(environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', str(RUNNER)],
        env={**os.environ, **environment},
        check=False,
        capture_output=True,
        text=True,
    )


def test_wrapper_delegates_preselected_seed(tmp_path: Path) -> None:
    environment = prepare_surface(tmp_path)

    result = run_wrapper(environment)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'runner-called').exists()
    assert (
        tmp_path
        / 'bmp-run'
        / 'runs'
        / 'm1910-full-fiqa-b16-u32-v1'
        / 'summary.json'
    ).exists()


def test_wrapper_rejects_retrieval_seed_change(tmp_path: Path) -> None:
    environment = prepare_surface(tmp_path, fiqa_seed=1912)

    result = run_wrapper(environment)

    assert result.returncode == 65
    assert 'selected seed changed after retrieval' in result.stderr
    assert not (tmp_path / 'runner-called').exists()

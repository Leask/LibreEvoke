#!/usr/bin/env python3

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from test_research_sae_block_max_sql_sidecar import make_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run a smoke test for the packed SAE micro-block reader.',
    )
    parser.add_argument('--keep-output', action='store_true')
    return parser.parse_args()


def compile_reader(*, repo_root: Path, output_path: Path) -> None:
    source = repo_root / 'tests' / 'research_sae_packed_microblock_reader.c'
    subprocess.run(
        [
            'cc',
            '-std=c11',
            '-O2',
            '-Wall',
            '-Wextra',
            '-Wpedantic',
            str(source),
            '-o',
            str(output_path),
        ],
        check=True,
    )


def run_smoke(base: Path, repo_root: Path) -> None:
    (
        documents_path,
        queries_path,
        doc_latents_path,
        query_latents_path,
        output_dir,
    ) = make_records(base)
    payload = output_dir / 'packed_payload.bin'
    summary = output_dir / 'packed_payload_summary.json'
    reader = output_dir / 'research_sae_packed_microblock_reader'
    output_dir.mkdir(parents=True, exist_ok=True)
    compile_reader(repo_root=repo_root, output_path=reader)
    exporter = (
        repo_root / 'scripts'
        / 'research_sae_block_max_export_packed_microblock.py'
    )
    subprocess.run(
        [
            sys.executable,
            str(exporter),
            '--run-id',
            'packed-c-smoke',
            '--documents',
            str(documents_path),
            '--queries',
            str(queries_path),
            '--doc-latents',
            str(doc_latents_path),
            '--query-latents',
            str(query_latents_path),
            '--payload',
            str(payload),
            '--summary',
            str(summary),
            '--score-mode',
            'normalized_idf_dot',
            '--top-k',
            '3',
            '--layout',
            'sae_tree',
            '--micro-block-size',
            '2',
        ],
        check=True,
    )
    result = subprocess.run(
        [str(reader), str(payload)],
        check=True,
        text=True,
        capture_output=True,
    )
    print(result.stdout.strip())
    print('packed SAE micro-block reader smoke passed')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    if args.keep_output:
        base = Path(tempfile.mkdtemp(prefix='sae_packed_microblock_c_'))
        print(f'keeping smoke output in {base}')
        run_smoke(base, repo_root)
        return 0
    with tempfile.TemporaryDirectory(prefix='sae_packed_microblock_c_') as tmp:
        run_smoke(Path(tmp), repo_root)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

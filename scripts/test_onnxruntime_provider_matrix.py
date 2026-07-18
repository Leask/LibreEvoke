#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from test_onnxruntime_smoke import REPO_ROOT, create_tiny_fixture


ORT_PROVIDER_NAMES = {
    'cpu': 'CPUExecutionProvider',
    'cuda': 'CUDAExecutionProvider',
    'coreml': 'CoreMLExecutionProvider',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run CPU/CUDA/CoreML ONNX Runtime provider smoke and stability '
            'checks through direct-debug and shared-service ii42 paths.'
        ),
    )
    parser.add_argument(
        '--pg-bin',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='Directory containing initdb, pg_ctl, and psql.',
    )
    parser.add_argument(
        '--providers',
        nargs='+',
        default=['cpu', 'coreml', 'cuda'],
        choices=['cpu', 'cuda', 'coreml', 'auto'],
    )
    parser.add_argument('--iterations', default=5, type=int)
    parser.add_argument('--cuda-device-id', default=0, type=int)
    parser.add_argument('--coreml-flags', default=0, type=int)
    parser.add_argument(
        '--strict',
        action='store_true',
        help='Fail instead of skip when a requested provider is unavailable.',
    )
    return parser.parse_args()


def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        text=True,
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
        **kwargs,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        result.check_returncode()
    return result


def psql(
    psql_bin: Path,
    socket_dir: Path,
    port: int,
    sql: str,
) -> str:
    result = run(
        [
            str(psql_bin),
            '-X',
            '-q',
            '-t',
            '-A',
            '-h',
            str(socket_dir),
            '-p',
            str(port),
            '-d',
            'postgres',
            '-v',
            'ON_ERROR_STOP=1',
        ],
        input=sql,
    )
    return result.stdout.strip()


def expected_active_provider(
    requested: str,
    available: set[str],
) -> str:
    if requested != 'auto':
        return requested
    if 'CUDAExecutionProvider' in available:
        return 'cuda'
    if 'CoreMLExecutionProvider' in available:
        return 'coreml'
    return 'cpu'


def provider_is_available(provider: str, available: set[str]) -> bool:
    if provider == 'auto':
        return True
    return ORT_PROVIDER_NAMES[provider] in available


def setup_sql(model_path: Path, schema: str, index_basename: str) -> str:
    escaped_path = str(model_path).replace("'", "''")
    return f'''
    CREATE SCHEMA {schema};
    SELECT ii42_model_create_table('{schema}', 'models');
    SELECT ii42_sae_generation_create_table('{schema}', 'generations');
    SELECT ii42_model_register(
        '{schema}.models'::regclass,
        '{model_path.name}',
        '{escaped_path}',
        '{{"purpose": "onnxruntime-provider-matrix"}}'::jsonb
    );

    CREATE TABLE {schema}.docs (
        id int PRIMARY KEY,
        body text NOT NULL
    );
    INSERT INTO {schema}.docs (id, body) VALUES
        (1, 'alpha cuda'),
        (2, 'semantic gpu'),
        (3, 'optimization graph');

    SET search_path TO {schema}, public;
    CREATE INDEX {index_basename}
    ON {schema}.docs
    USING ii42 (body)
    WITH (
        sae = true,
        model = '{model_path.name}',
        model_path = '{escaped_path}',
        generation_table = '{schema}.generations',
        generation_id = 'tiny_generation',
        atom_space = 'ii42_tiny_atoms',
        scoring_profile = 'bm25sae_v1'
    );
    RESET search_path;

    SELECT ii42_model_generation_upsert(
        '{schema}.{index_basename}'::regclass,
        ii42_evidence_atom_build_generation(
            3,
            ARRAY['doc-a', 'doc-b', 'doc-c']::text[],
            ARRAY[
                'latent:gpu',
                'token:cuda',
                'token:optimization'
            ]::text[],
            ARRAY[1, 0, 0]::int2[],
            ARRAY[0, 2, 4, 6]::int4[],
            ARRAY[0, 1, 0, 1, 0, 2]::int4[],
            ARRAY[0.35, 1.00, 0.90, 0.20, 0.40, 0.95]::real[],
            ARRAY[0, 3, 5, 6]::int4[],
            ARRAY[1, 2, 0, 0, 1, 2]::int4[],
            ARRAY[0.90, 0.40, 0.35, 1.00, 0.20, 0.95]::real[]
        ),
        '{{"purpose": "onnxruntime-provider-matrix"}}'::jsonb
    );
    '''


def run_provider_case(
    psql_bin: Path,
    socket_dir: Path,
    port: int,
    model_path: Path,
    provider: str,
    active_provider: str,
    iterations: int,
) -> dict[str, object]:
    schema = f'matrix_{provider}'
    index_basename = 'docs_body_idx'
    index_name = f'{schema}.{index_basename}'
    escaped_path = str(model_path).replace("'", "''")

    psql(psql_bin, socket_dir, port, setup_sql(
        model_path,
        schema,
        index_basename,
    ))
    direct_rows: list[dict[str, object]] = []
    service_rows: list[dict[str, object]] = []
    for iteration in range(iterations):
        direct_sql = f'''
        SELECT ii42_onnxruntime_query_atoms(
            '{escaped_path}',
            'provider matrix iteration {iteration}'
        )::text;
        '''
        direct = json.loads(psql(psql_bin, socket_dir, port, direct_sql))
        if direct['provider']['requested'] != provider:
            raise AssertionError(f'direct requested provider mismatch: {direct}')
        if direct['provider']['active'] != active_provider:
            raise AssertionError(f'direct active provider mismatch: {direct}')
        direct_rows.append(direct)

        service_sql = f'''
        SELECT count(*)
        FROM ii42_search(
            '{index_name}'::regclass,
            'provider matrix shared service {iteration}',
            3
        );
        SELECT ii42_runtime_service_status()::text;
        '''
        output = psql(psql_bin, socket_dir, port, service_sql).splitlines()
        if not output or output[0] != '3':
            raise AssertionError(f'shared service query mismatch: {output}')
        status = json.loads(output[1])
        if status['provider'] != provider:
            raise AssertionError(f'service requested provider mismatch: {status}')
        if status['active_provider'] != active_provider:
            raise AssertionError(f'service active provider mismatch: {status}')
        service_rows.append(status)

    cache = json.loads(
        psql(psql_bin, socket_dir, port, 'SELECT ii42_onnxruntime_cache_state()::text;'),
    )
    return {
        'provider': provider,
        'active_provider': active_provider,
        'iterations': iterations,
        'direct_last': direct_rows[-1],
        'service_last': service_rows[-1],
        'cache': cache,
    }


def main() -> None:
    args = parse_args()
    if args.iterations <= 0:
        raise ValueError('--iterations must be positive')
    pg_bin = Path(args.pg_bin)
    initdb = pg_bin / 'initdb'
    pg_ctl = pg_bin / 'pg_ctl'
    psql_bin = pg_bin / 'psql'

    with tempfile.TemporaryDirectory(prefix='ii42_ort_matrix_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        port = 55433
        socket_dir.mkdir()

        run([str(initdb), '-D', str(data_dir), '-A', 'trust'])
        with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as f:
            f.write("\nshared_preload_libraries = 'ii42'\n")
            f.write("ii42.shared_generation_cache_size = '64MB'\n")
            f.write("listen_addresses = ''\n")
            f.write('max_worker_processes = 16\n')

        started = False
        try:
            run([
                str(pg_ctl),
                '-D',
                str(data_dir),
                '-l',
                str(log_path),
                '-o',
                f'-k {socket_dir} -p {port}',
                'start',
                '-w',
            ])
            started = True
            psql(psql_bin, socket_dir, port, 'CREATE EXTENSION ii42;')
            build_info = psql(
                psql_bin,
                socket_dir,
                port,
                'SELECT ii42_onnxruntime_build_info();',
            )
            if not build_info.startswith('enabled:'):
                raise RuntimeError(
                    f'ONNX Runtime build is not enabled: {build_info}',
                )
            available_state = json.loads(
                psql(
                    psql_bin,
                    socket_dir,
                    port,
                    'SELECT ii42_onnxruntime_cache_state()::text;',
                ),
            )
            available = set(available_state['provider']['available'])
            results = []
            for provider in args.providers:
                if not provider_is_available(provider, available):
                    skipped = {
                        'provider': provider,
                        'status': 'skipped',
                        'reason': 'execution provider unavailable',
                        'available_providers': sorted(available),
                    }
                    if args.strict:
                        raise RuntimeError(json.dumps(skipped, sort_keys=True))
                    results.append(skipped)
                    continue

                model_path = create_tiny_fixture(
                    root,
                    f'ii42_tiny_onnx_{provider}',
                    runtime_provider=provider,
                    cuda_device_id=args.cuda_device_id,
                    coreml_flags=args.coreml_flags,
                )
                active = expected_active_provider(provider, available)
                case = run_provider_case(
                    psql_bin,
                    socket_dir,
                    port,
                    model_path,
                    provider,
                    active,
                    args.iterations,
                )
                case['status'] = 'passed'
                results.append(case)
        except Exception:
            if log_path.exists():
                print(log_path.read_text(encoding='utf-8'), file=sys.stderr)
            raise
        finally:
            if started:
                subprocess.run(
                    [str(pg_ctl), '-D', str(data_dir), 'stop', '-m', 'fast'],
                    text=True,
                    cwd=REPO_ROOT,
                    check=False,
                    capture_output=True,
                )

    print(json.dumps({
        'status': 'passed',
        'available_providers': sorted(available),
        'results': results,
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

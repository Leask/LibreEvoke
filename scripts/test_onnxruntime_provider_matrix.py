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
    parser.add_argument(
        '--model-path',
        type=Path,
        help=(
            'Optional P2 runtime ABI v2 checkout. When supplied, each '
            'provider case creates and queries a native unified index.'
        ),
    )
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


def remove_optional_provider_parameters(model_path: Path) -> None:
    manifest_path = model_path / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    parameters = manifest['runtime_parameters']
    parameters.pop('cuda_device_id', None)
    parameters.pop('coreml_flags', None)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def load_runtime_contract(model_path: Path) -> tuple[str, str]:
    manifest_path = model_path / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    runtime_abi = str(manifest.get('runtime_abi', ''))
    runtime_parameters = manifest.get('runtime_parameters', {})
    if not isinstance(runtime_parameters, dict):
        raise ValueError('runtime_parameters must be an object')
    provider = str(runtime_parameters.get('provider', ''))
    if provider not in {'auto', 'cpu', 'cuda', 'coreml'}:
        raise ValueError(f'unsupported runtime provider: {provider!r}')
    return runtime_abi, provider


def setup_sql(model_path: Path, schema: str, index_basename: str) -> str:
    escaped_path = str(model_path).replace("'", "''")
    return f'''
    CREATE SCHEMA {schema};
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
        model_path = '{escaped_path}',
        consistency = realtime
    );
    RESET search_path;
    '''


def run_provider_case(
    psql_bin: Path,
    socket_dir: Path,
    port: int,
    model_path: Path,
    provider: str,
    active_provider: str,
    iterations: int,
    native_index: bool,
) -> dict[str, object]:
    schema = f'matrix_{provider}'
    index_basename = 'docs_body_idx'
    index_name = f'{schema}.{index_basename}'
    escaped_path = str(model_path).replace("'", "''")

    if native_index:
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

        if native_index:
            service_sql = f'''
            SELECT count(*)
            FROM ii42_search(
                '{index_name}'::regclass,
                'alpha cuda provider matrix {iteration}',
                3
            );
            SELECT ii42_runtime_service_status()::text;
            '''
        else:
            service_sql = f'''
            SELECT ii42_runtime_service_query_atoms(
                '{escaped_path}',
                'provider matrix shared service {iteration}'
            )::text;
            SELECT ii42_runtime_service_status()::text;
            '''
        output = psql(psql_bin, socket_dir, port, service_sql).splitlines()
        if len(output) != 2:
            raise AssertionError(f'shared service query mismatch: {output}')
        if native_index and int(output[0]) < 1:
            raise AssertionError(f'native query returned no rows: {output}')
        if not native_index:
            encoding = json.loads(output[0])
            if not encoding.get('atoms'):
                raise AssertionError(
                    f'shared service returned no atoms: {encoding}'
                )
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
        'native_index': native_index,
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
    supplied_model_path = None
    supplied_runtime_abi = None
    supplied_provider = None
    if args.model_path is not None:
        supplied_model_path = args.model_path.expanduser().resolve()
        supplied_runtime_abi, supplied_provider = load_runtime_contract(
            supplied_model_path,
        )
        if supplied_runtime_abi != 'ii42_p2_unified_text_atoms_v2':
            raise ValueError(
                '--model-path must use ii42_p2_unified_text_atoms_v2'
            )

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
                if (
                    supplied_model_path is not None
                    and provider != supplied_provider
                ):
                    skipped = {
                        'provider': provider,
                        'status': 'skipped',
                        'reason': (
                            'checkout is not validated for the requested '
                            'provider'
                        ),
                        'checkout_provider': supplied_provider,
                    }
                    if args.strict:
                        raise RuntimeError(
                            json.dumps(skipped, sort_keys=True)
                        )
                    results.append(skipped)
                    continue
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

                if supplied_model_path is None:
                    model_path = create_tiny_fixture(
                        root,
                        f'ii42_tiny_onnx_{provider}',
                        runtime_provider=provider,
                        cuda_device_id=args.cuda_device_id,
                        coreml_flags=args.coreml_flags,
                    )
                    remove_optional_provider_parameters(model_path)
                    native_index = False
                else:
                    model_path = supplied_model_path
                    native_index = True
                active = expected_active_provider(provider, available)
                case = run_provider_case(
                    psql_bin,
                    socket_dir,
                    port,
                    model_path,
                    provider,
                    active,
                    args.iterations,
                    native_index,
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

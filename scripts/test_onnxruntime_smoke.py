#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run the direct-debug ONNX Runtime ABI smoke in isolated PG18.'
        ),
    )
    parser.add_argument(
        '--pg-bin',
        type=Path,
        default=Path('/opt/homebrew/opt/postgresql@18/bin'),
    )
    parser.add_argument('--port', type=int, default=55444)
    parser.add_argument('--extension-libdir', type=Path)
    parser.add_argument(
        '--extension-control-dir',
        type=Path,
        help=(
            'PostgreSQL share directory containing extension/ii42.control, '
            'or the extension directory itself.'
        ),
    )
    parser.add_argument('--intra-op-threads', type=int, default=2)
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def run(
    command: list[str],
    *,
    input_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        input=input_text,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        result.check_returncode()
    return result


def create_tiny_fixture(
    root: Path,
    model_id: str,
    runtime_provider: str = 'cpu',
    cuda_device_id: int = 0,
    coreml_flags: int = 0,
) -> Path:
    output = root / model_id
    run(
        [
            sys.executable,
            'scripts/create_runtime_fixture.py',
            '--output',
            str(output),
            '--model-id',
            model_id,
            '--atom-space',
            'ii42_tiny_atoms',
            '--tiny-onnx',
            '--runtime-input-name',
            'tokens',
            '--runtime-atom-ids-name',
            'sparse_ids',
            '--runtime-atom-weights-name',
            'sparse_values',
            '--runtime-max-length',
            '4',
            '--runtime-hash-modulo',
            '1024',
            '--runtime-output-max-atoms',
            '8',
            '--runtime-provider',
            runtime_provider,
            '--runtime-cuda-device-id',
            str(cuda_device_id),
            '--runtime-coreml-flags',
            str(coreml_flags),
            '--overwrite',
        ]
    )
    return output


def create_corrupt_fixture(root: Path) -> Path:
    output = create_tiny_fixture(root, 'ii42_corrupt_onnx')
    manifest_path = output / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    encoder = output / manifest['artifacts']['encoder']['path']
    encoder.write_bytes(b'not an ONNX model')
    manifest['artifacts']['encoder']['sha256'] = hashlib.sha256(
        encoder.read_bytes(),
    ).hexdigest()
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return output


def sql_literal(value: Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def extension_control_root(path: Path) -> Path:
    resolved = path.resolve()
    if (resolved / 'extension' / 'ii42.control').is_file():
        return resolved
    if (resolved / 'ii42.control').is_file():
        return resolved.parent
    raise FileNotFoundError(
        'ii42.control is missing below extension control path: '
        f'{resolved}'
    )


def smoke_sql(
    first: Path,
    second: Path,
    third: Path,
    corrupt: Path,
    expected_intra_op_threads: int,
) -> str:
    first_sql = sql_literal(first)
    second_sql = sql_literal(second)
    third_sql = sql_literal(third)
    corrupt_sql = sql_literal(corrupt)
    return f"""
        CREATE EXTENSION ii42;

        DO $$
        DECLARE
            build_info text;
            probe text;
            runtime_result jsonb;
            cache_status jsonb;
        BEGIN
            SELECT ii42_onnxruntime_build_info() INTO build_info;
            IF build_info NOT LIKE 'enabled:%' THEN
                RAISE EXCEPTION 'ONNX Runtime build is disabled: %',
                    build_info;
            END IF;

            SELECT ii42_onnxruntime_probe() INTO probe;
            IF probe NOT LIKE 'available:%' THEN
                RAISE EXCEPTION 'ONNX Runtime probe failed: %', probe;
            END IF;

            PERFORM set_config(
                'ii42.onnxruntime_session_cache_size',
                '1',
                true
            );
            PERFORM ii42_onnxruntime_cache_clear();
            SELECT ii42_onnxruntime_query_atoms(
                {first_sql},
                'direct runtime io smoke'
            ) INTO runtime_result;

            IF runtime_result#>>'{{runtime_io,input_ids}}' <> 'tokens'
                OR runtime_result#>>'{{runtime_io,atom_ids}}' <> 'sparse_ids'
                OR runtime_result#>>'{{runtime_io,atom_weights}}' <>
                    'sparse_values' THEN
                RAISE EXCEPTION 'runtime IO mismatch: %', runtime_result;
            END IF;
            IF runtime_result#>>'{{provider,requested}}' <> 'cpu'
                OR runtime_result#>>'{{provider,active}}' <> 'cpu' THEN
                RAISE EXCEPTION 'runtime provider mismatch: %',
                    runtime_result;
            END IF;
            IF runtime_result#>>'{{tokenizer,type}}' <>
                    'ii42_token_hash_v1'
                OR (
                    runtime_result#>>'{{tokenizer,max_length}}'
                )::int <> 4
                OR (
                    runtime_result#>>'{{tokenizer,token_count}}'
                )::int <> 4
                OR (
                    runtime_result#>>'{{output_decoder,max_atoms}}'
                )::int <> 8 THEN
                RAISE EXCEPTION 'runtime contract mismatch: %',
                    runtime_result;
            END IF;

            SELECT ii42_onnxruntime_cache_state() INTO cache_status;
            IF (
                cache_status->>'configured_intra_op_threads'
            )::int <> {expected_intra_op_threads} THEN
                RAISE EXCEPTION
                    'ONNX cache state has wrong intra-op thread limit: %',
                    cache_status;
            END IF;
            IF (cache_status->>'cached_sessions')::int <> 1
                OR (cache_status->>'misses')::int < 1 THEN
                RAISE EXCEPTION 'runtime cache miss not recorded: %',
                    cache_status;
            END IF;
            PERFORM ii42_onnxruntime_query_atoms(
                {first_sql},
                'direct runtime io smoke again'
            );
            SELECT ii42_onnxruntime_cache_state() INTO cache_status;
            IF (cache_status->>'hits')::int < 1 THEN
                RAISE EXCEPTION 'runtime cache hit not recorded: %',
                    cache_status;
            END IF;

            PERFORM set_config(
                'ii42.onnxruntime_session_cache_size',
                '2',
                true
            );
            PERFORM ii42_onnxruntime_cache_clear();
            PERFORM ii42_onnxruntime_query_atoms({first_sql}, 'cache one');
            PERFORM ii42_onnxruntime_query_atoms({second_sql}, 'cache two');
            PERFORM ii42_onnxruntime_query_atoms({first_sql}, 'cache one hit');
            PERFORM ii42_onnxruntime_query_atoms({third_sql}, 'cache three');
            SELECT ii42_onnxruntime_cache_state() INTO cache_status;
            IF (cache_status->>'configured_max_sessions')::int <> 2
                OR (cache_status->>'cached_sessions')::int <> 2
                OR (cache_status->>'evictions')::int < 1
                OR jsonb_array_length(cache_status->'entries') <> 2 THEN
                RAISE EXCEPTION 'runtime LRU contract failed: %',
                    cache_status;
            END IF;

            PERFORM set_config(
                'ii42.onnxruntime_session_cache_size',
                '1',
                true
            );
            PERFORM ii42_onnxruntime_cache_clear();
            PERFORM ii42_onnxruntime_query_atoms(
                {first_sql},
                'healthy session before failure'
            );
            BEGIN
                PERFORM ii42_onnxruntime_query_atoms(
                    {corrupt_sql},
                    'corrupt session must fail'
                );
                RAISE EXCEPTION 'corrupt ONNX fixture unexpectedly loaded';
            EXCEPTION WHEN others THEN
                IF position('CreateSession' IN SQLERRM) = 0 THEN
                    RAISE EXCEPTION 'unexpected corrupt-session error: %',
                        SQLERRM;
                END IF;
            END;
            SELECT ii42_onnxruntime_cache_state() INTO cache_status;
            IF (cache_status->>'cached_sessions')::int <> 1
                OR cache_status#>>'{{entries,0,model_path}}' <>
                    {first_sql} THEN
                RAISE EXCEPTION 'failed load corrupted healthy cache: %',
                    cache_status;
            END IF;
        END;
        $$;
    """


def run_smoke(args: argparse.Namespace) -> dict[str, object]:
    initdb = args.pg_bin / 'initdb'
    pg_ctl = args.pg_bin / 'pg_ctl'
    psql = args.pg_bin / 'psql'

    if not 0 <= args.intra_op_threads <= 256:
        raise ValueError('--intra-op-threads must be between 0 and 256')
    if args.extension_libdir is not None:
        args.extension_libdir = args.extension_libdir.resolve()
        if not (args.extension_libdir / 'ii42.so').is_file():
            raise FileNotFoundError(
                f'ii42.so is missing: {args.extension_libdir / "ii42.so"}'
            )
    if args.extension_control_dir is not None:
        args.extension_control_dir = extension_control_root(
            args.extension_control_dir
        )

    with tempfile.TemporaryDirectory(prefix='ii42_onnxruntime_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        first = create_tiny_fixture(root, 'ii42_tiny_onnx_a')
        second = create_tiny_fixture(root, 'ii42_tiny_onnx_b')
        third = create_tiny_fixture(root, 'ii42_tiny_onnx_c')
        corrupt = create_corrupt_fixture(root)

        run([str(initdb), '-D', str(data_dir), '-A', 'trust'])
        with (data_dir / 'postgresql.conf').open('a', encoding='utf-8') as f:
            f.write("\nshared_preload_libraries = 'ii42'\n")
            if args.extension_libdir is not None:
                libdir = str(args.extension_libdir).replace("'", "''")
                f.write(
                    "dynamic_library_path = '"
                    f'{libdir}:$libdir'
                    "'\n"
                )
            if args.extension_control_dir is not None:
                control_dir = str(args.extension_control_dir).replace(
                    "'",
                    "''",
                )
                f.write(
                    "extension_control_path = '"
                    f'{control_dir}:$system'
                    "'\n"
                )
            f.write(
                'ii42.onnxruntime_intra_op_threads = '
                f'{args.intra_op_threads}\n'
            )
            f.write("\nlisten_addresses = ''\n")
            f.write(f"unix_socket_directories = '{socket_dir}'\n")
            f.write(f'port = {args.port}\n')

        started = False
        try:
            run(
                [
                    str(pg_ctl),
                    '-D',
                    str(data_dir),
                    '-l',
                    str(log_path),
                    'start',
                    '-w',
                ]
            )
            started = True
            run(
                [
                    str(psql),
                    '-X',
                    '-v',
                    'ON_ERROR_STOP=1',
                    '-h',
                    str(socket_dir),
                    '-p',
                    str(args.port),
                    '-d',
                    'postgres',
                ],
                input_text=smoke_sql(
                    first,
                    second,
                    third,
                    corrupt,
                    args.intra_op_threads,
                ),
            )
        except Exception:
            if log_path.exists():
                print(log_path.read_text(encoding='utf-8'), file=sys.stderr)
            raise
        finally:
            if started:
                run(
                    [
                        str(pg_ctl),
                        '-D',
                        str(data_dir),
                        'stop',
                        '-m',
                        'fast',
                    ],
                    check=False,
                )

    return {
        'api_version': 'ii42_index_v1',
        'route': 'isolated direct-debug ONNX Runtime ABI',
        'status': 'passed',
        'provider': 'cpu',
        'intra_op_threads': args.intra_op_threads,
        'cache_contract': 'bounded_lru_atomic_failure',
    }


def main() -> None:
    args = parse_args()
    report = run_smoke(args)
    rendered = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')


if __name__ == '__main__':
    main()

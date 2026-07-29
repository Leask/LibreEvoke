#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psycopg

from ii42_test_support import extension_control_root


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the unified runtime-service product smoke.',
    )
    parser.add_argument(
        '--pg-bin',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='Directory containing initdb, pg_ctl, and psql.',
    )
    parser.add_argument(
        '--model-path',
        type=Path,
        required=True,
        help='Production model checkout using the current runtime contract.',
    )
    parser.add_argument('--extension-libdir', type=Path)
    parser.add_argument(
        '--extension-control-dir',
        type=Path,
        help=(
            'PostgreSQL share directory containing extension/ii42.control, '
            'or the extension directory itself.'
        ),
    )
    parser.add_argument(
        '--worker-count',
        type=int,
        default=2,
        choices=range(2, 9),
        metavar='2..8',
        help='Restart-only runtime worker count for this isolated cluster.',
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


def runtime_identity(model_path: Path) -> tuple[str, str, str]:
    manifest = json.loads(
        (model_path / 'manifest.json').read_text(encoding='utf-8')
    )
    if (
        manifest.get('schema_version') != 1
        or manifest.get('api_version') != 'ii42_model_v1'
        or manifest.get('runtime_abi') != 'ii42_p2_unified_text_atoms_v2'
    ):
        raise ValueError(
            'runtime service smoke requires the current II-42 model contract'
        )
    artifacts = manifest.get('artifacts')
    if not isinstance(artifacts, dict):
        raise ValueError('P2 manifest artifacts are missing')

    def artifact_json(name: str) -> dict[str, object]:
        artifact = artifacts.get(name)
        if not isinstance(artifact, dict) or not isinstance(
            artifact.get('path'),
            str,
        ):
            raise ValueError(f'P2 manifest artifact is missing: {name}')
        value = json.loads(
            (model_path / str(artifact['path'])).read_text(encoding='utf-8')
        )
        if not isinstance(value, dict):
            raise ValueError(f'P2 manifest artifact is invalid: {name}')
        return value

    atom_space = artifact_json('atom_space').get('atom_space')
    scoring_profile = artifact_json('scoring_profile').get('profile')
    model_id = manifest.get('model_id')
    if not all(
        isinstance(value, str) and value
        for value in (model_id, atom_space, scoring_profile)
    ):
        raise ValueError('P2 runtime identity is incomplete')
    return str(model_id), str(atom_space), str(scoring_profile)


def runtime_service_sql(model_path: Path, worker_count: int) -> str:
    escaped_path = str(model_path).replace("'", "''")
    model_id, atom_space, scoring_profile = runtime_identity(model_path)
    escaped_model_id = model_id.replace("'", "''")
    escaped_atom_space = atom_space.replace("'", "''")
    escaped_scoring_profile = scoring_profile.replace("'", "''")
    return f'''
    CREATE EXTENSION ii42;
    CREATE TABLE docs (
        id text PRIMARY KEY,
        body text NOT NULL
    );
    INSERT INTO docs (id, body) VALUES
        ('doc-a', 'alpha cuda'),
        ('doc-b', 'semantic gpu'),
        ('doc-c', 'optimization graph');

    CREATE INDEX docs_body_idx
    ON docs
    USING ii42 (body)
    WITH (
        sae = true,
        consistency = eventual,
        auto_rebuild_threshold = 1,
        auto_rebuild_delta_bytes = 1048576
    );

    CREATE ROLE ii42_app_user;
    GRANT USAGE ON SCHEMA public TO ii42_app_user;
    GRANT SELECT ON TABLE docs TO ii42_app_user;

    DO $$
    DECLARE
        service_status jsonb;
        options jsonb;
        status jsonb;
        generation jsonb;
        shared_encoding jsonb;
        batch_encoding jsonb;
        hit_count int;
        hit_ids text[];
        session_cache_context text;
    BEGIN
        SELECT context
        INTO session_cache_context
        FROM pg_settings
        WHERE name = 'ii42.onnxruntime_session_cache_size';
        IF session_cache_context <> 'postmaster' THEN
            RAISE EXCEPTION
                'runtime session cache must be restart-only: %',
                session_cache_context;
        END IF;

        service_status := ii42_runtime_service_status();
        IF (service_status->>'shared_memory_available')::boolean
                IS DISTINCT FROM true
            OR (service_status->>'worker_ready')::boolean
                IS DISTINCT FROM true
            OR service_status->>'queue_policy'
                <> 'bounded_affinity_worker_pool'
            OR service_status->>'queue_timeout_policy' <> 'none'
            OR (service_status->>'queue_capacity')::int <> 8
            OR (service_status->>'response_capacity')::int <> 8
            OR service_status->>'control_database' <> 'template1'
            OR (service_status->>'runtime_liveness_timeout_ms')::int
                <> 300000
            OR (service_status->>'response_slots_in_use')::int <> 0
            OR (service_status->>'response_slots_ready')::int <> 0
            OR (service_status->>'response_slots_writing')::int <> 0
            OR (
                service_status->>'document_response_slots_in_use'
            )::int <> 0
            OR (service_status->>'document_queue_limit')::int <> 2
            OR (service_status->>'document_worker_limit')::int
                <> {worker_count - 1}
            OR (service_status->>'reserved_query_worker_slots')::int <> 1
            OR (
                service_status->>'query_execution_lane_reserved'
            )::boolean IS DISTINCT FROM true
            OR jsonb_array_length(service_status->'workers')
                <> {worker_count} THEN
            RAISE EXCEPTION 'runtime service is not ready: %',
                service_status;
        END IF;
        IF EXISTS (
            SELECT 1
            FROM jsonb_array_elements(service_status->'workers') AS worker
            WHERE NOT (
                worker ? 'starts'
                AND worker ? 'recoveries'
                AND worker ? 'successes'
                AND worker ? 'failures'
                AND worker ? 'runtime_total_us'
                AND worker ? 'runtime_max_us'
                AND worker ? 'runtime_terminations'
                AND worker ? 'runtime_liveness_timeouts'
                AND worker ? 'terminate_requested'
                AND worker ? 'processing_started_at'
                AND worker ? 'last_progress_at'
            )
        ) THEN
            RAISE EXCEPTION 'runtime worker counters are incomplete: %',
                service_status;
        END IF;
        IF NOT (service_status ? 'canceled_requests')
            OR NOT (service_status ? 'orphan_responses')
            OR NOT (service_status ? 'worker_recoveries')
            OR NOT (service_status ? 'runtime_runs')
            OR NOT (service_status ? 'encoded_texts')
            OR NOT (service_status ? 'batch_successes')
            OR NOT (service_status ? 'runtime_terminations')
            OR NOT (service_status ? 'runtime_liveness_timeouts')
            OR NOT (service_status ? 'last_batch_size')
            OR NOT (service_status ? 'max_observed_batch_size') THEN
            RAISE EXCEPTION 'runtime recovery counters missing: %',
                service_status;
        END IF;
        IF (service_status->>'encoded_texts')::int8 <> 3
            OR (service_status->>'runtime_runs')::int8 <> 1
            OR (service_status->>'batch_successes')::int8 <> 1
            OR (service_status->>'last_batch_size')::int <> 3 THEN
            RAISE EXCEPTION 'index build did not use explicit batching: %',
                service_status;
        END IF;

        options := ii42_index_options('docs_body_idx'::regclass);
        IF options->>'index_type' <> 'bm25s_sae'
            OR options->>'model_path_source' <> 'environment'
            OR options->>'model_path' <> '{escaped_path}'
            OR options->>'model' <> '{escaped_model_id}'
            OR options->>'atom_space' <> '{escaped_atom_space}'
            OR options->>'scoring_profile' <> '{escaped_scoring_profile}'
            OR options->>'payload_owner' <> 'index_relation'
            OR options->>'lifecycle' <> 'postgresql_index' THEN
            RAISE EXCEPTION 'unified SAE options mismatch: %', options;
        END IF;

        status := ii42_index_status('docs_body_idx'::regclass);
        generation := status->'generation';
        IF status->>'api_version' <> 'ii42_index_v1'
            OR (status->>'query_ready')::boolean IS DISTINCT FROM true
            OR status->>'blocker' <> 'none'
            OR (generation->>'atomic')::boolean IS DISTINCT FROM true
            OR (generation->>'valid')::boolean IS DISTINCT FROM true
            OR NULLIF(generation->>'generation_id', '') IS NULL
            OR generation#>>'{{primary,role}}' <> 'identity_map'
            OR (generation#>>'{{primary,payload_bytes}}')::int8 <> 0
            OR (generation#>>'{{primary,pages}}')::int <= 0
            OR generation#>>'{{posting,role}}' <> 'unified_posting'
            OR (generation#>>'{{posting,present}}')::boolean
                IS DISTINCT FROM true
            OR (generation#>>'{{posting,active}}')::boolean
                IS DISTINCT FROM true
            OR (generation#>>'{{posting,record_count}}')::int <> 3 THEN
            RAISE EXCEPTION 'unified generation mismatch: %', status;
        END IF;

        SELECT count(*), array_agg(docs.id ORDER BY docs.id)
        INTO hit_count, hit_ids
        FROM ii42_search(
            'docs_body_idx'::regclass,
            'alpha semantic optimization',
            3
        ) AS hit
        JOIN docs ON docs.ctid = hit.ctid;
        IF hit_count <> 3
            OR hit_ids IS DISTINCT FROM ARRAY['doc-a', 'doc-b', 'doc-c']
        THEN
            RAISE EXCEPTION
                'runtime product query mismatch: count=%, ids=%',
                hit_count,
                hit_ids;
        END IF;

        batch_encoding := ii42_runtime_service_query_atoms_batch(
            '{escaped_path}',
            ARRAY[
                'runtime parity sentinel',
                'runtime second batch row'
            ]
        );
        shared_encoding := ii42_runtime_service_query_atoms(
            '{escaped_path}',
            'runtime parity sentinel'
        );
        IF batch_encoding#>'{{results,0,atoms}}' IS DISTINCT FROM
                shared_encoding->'atoms'
            OR batch_encoding#>'{{results,0,weights}}' IS DISTINCT FROM
                shared_encoding->'weights' THEN
            RAISE EXCEPTION
                'single/batch runtime parity mismatch: batch=%, single=%',
                batch_encoding,
                shared_encoding;
        END IF;

        service_status := ii42_runtime_service_status();
        IF service_status->>'provider' <> 'cpu'
            OR service_status->>'active_provider' <> 'cpu'
            OR (service_status->>'last_batch_size')::int <> 1
            OR (service_status->>'batch_successes')::int8 < 2 THEN
            RAISE EXCEPTION 'runtime service provider mismatch: %',
                service_status;
        END IF;
    END;
    $$;
    '''


def run_concurrent_runtime_queries(socket_dir: Path, port: int) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    client_count = 64

    def query_once(worker_id: int) -> int:
        with psycopg.connect(dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT count(*)
                    FROM ii42_search(
                        'docs_body_idx'::regclass,
                        %s,
                        3
                    )
                    """,
                    (
                        'alpha semantic optimization '
                        f'concurrent runtime worker {worker_id}',
                    ),
                )
                row = cur.fetchone()
        if row is None:
            raise AssertionError('concurrent query returned no row')
        return int(row[0])

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=client_count,
    ) as executor:
        futures = [
            executor.submit(query_once, worker_id)
            for worker_id in range(client_count)
        ]
        counts = [future.result() for future in futures]

    if counts != [3] * client_count:
        raise AssertionError(f'unexpected concurrent row counts: {counts}')

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT ii42_runtime_service_status()')
            status = cur.fetchone()[0]
    if status.get('queue_policy') != 'bounded_affinity_worker_pool':
        raise AssertionError(f'worker-pool queue policy missing: {status}')
    if status.get('queue_timeout_policy') != 'none':
        raise AssertionError(f'queue timeout policy changed: {status}')
    if int(status.get('queue_capacity', 0)) != 8:
        raise AssertionError(f'worker queue capacity mismatch: {status}')
    if int(status.get('response_capacity', 0)) != 8:
        raise AssertionError(f'response slot capacity mismatch: {status}')
    if int(status.get('queue_capacity', 0)) != int(
        status.get('response_capacity', -1)
    ):
        raise AssertionError(
            f'queue/response capacity contract diverged: {status}'
        )
    if int(status.get('response_slots_in_use', -1)) != 0:
        raise AssertionError(f'response slots leaked after queries: {status}')
    if int(status.get('response_slots_ready', -1)) != 0:
        raise AssertionError(f'ready response slots were not consumed: {status}')
    if int(status.get('response_slots_writing', -1)) != 0:
        raise AssertionError(f'writing response slots were not released: {status}')
    if int(status.get('document_response_slots_in_use', -1)) != 0:
        raise AssertionError(
            f'document response slots were not released: {status}'
        )
    if int(status.get('document_queue_limit', 0)) != 2:
        raise AssertionError(f'document queue limit missing: {status}')
    if int(status.get('document_worker_limit', 0)) <= 0:
        raise AssertionError(f'document worker limit missing: {status}')
    if int(status.get('reserved_query_worker_slots', 0)) != 1:
        raise AssertionError(f'query execution reservation missing: {status}')
    if status.get('query_execution_lane_reserved') is not True:
        raise AssertionError(f'query execution lane is not reserved: {status}')
    if int(status.get('reserved_query_response_slots', 0)) != 1:
        raise AssertionError(f'query response reservation missing: {status}')
    if int(status.get('document_response_limit', 0)) != 7:
        raise AssertionError(f'document response limit mismatch: {status}')
    for key in (
        'canceled_requests',
        'orphan_responses',
        'worker_recoveries',
        'runtime_terminations',
        'runtime_liveness_timeouts',
    ):
        if key not in status:
            raise AssertionError(f'runtime recovery counter missing: {status}')
    if int(status.get('requests', 0)) < client_count:
        raise AssertionError(f'concurrent queries did not hit service: {status}')
    if int(status.get('successes', 0)) < client_count:
        raise AssertionError(f'concurrent queries did not complete: {status}')


def run_parallel_worker_probe(
    socket_dir: Path,
    port: int,
    model_path: Path,
    worker_count: int,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    barrier = threading.Barrier(2)

    def encode_batch(worker_id: int) -> bool:
        texts = [
            (
                f'parallel runtime worker {worker_id} row {row} '
                + ('semantic posting concurrency sentinel ' * 12)
            )
            for row in range(32)
        ]
        with psycopg.connect(dsn, autocommit=True) as conn:
            barrier.wait(timeout=10)
            with conn.cursor() as cursor:
                cursor.execute(
                    'SELECT ii42_runtime_service_query_atoms_batch(%s, %s)',
                    (str(model_path), texts),
                )
                return cursor.fetchone() is not None

    with psycopg.connect(dsn, autocommit=True) as control:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(encode_batch, worker_id)
                for worker_id in range(2)
            ]
            deadline = time.monotonic() + 20.0
            observed_parallel = False
            last_status: dict[str, object] = {}
            while time.monotonic() < deadline:
                with control.cursor() as cursor:
                    cursor.execute('SELECT ii42_runtime_service_status()')
                    last_status = dict(cursor.fetchone()[0])
                if int(last_status.get('worker_count_busy', 0)) >= 2:
                    observed_parallel = True
                    break
                if all(future.done() for future in futures):
                    break
                time.sleep(0.002)
            results = [future.result(timeout=20) for future in futures]

    if results != [True, True]:
        raise AssertionError(f'parallel runtime requests failed: {results}')
    if not observed_parallel:
        raise AssertionError(
            'runtime requests did not overlap on two workers: '
            f'{last_status}'
        )
    if int(last_status.get('worker_count_configured', 0)) != worker_count:
        raise AssertionError(f'configured worker count mismatch: {last_status}')
    if int(last_status.get('worker_count_ready', 0)) != worker_count:
        raise AssertionError(f'worker pool was not fully ready: {last_status}')


def run_model_affinity_probe(
    socket_dir: Path,
    port: int,
    model_path: Path,
    scratch_dir: Path,
) -> None:
    aliases = [
        scratch_dir / 'runtime-model-a',
        scratch_dir / 'runtime-model-b',
    ]
    for alias in aliases:
        alias.symlink_to(model_path, target_is_directory=True)

    dsn = f'host={socket_dir} port={port} dbname=postgres'
    barrier = threading.Barrier(2)

    def query_once(alias: Path, round_id: int) -> bool:
        with psycopg.connect(dsn, autocommit=True) as conn:
            barrier.wait(timeout=10)
            with conn.cursor() as cursor:
                cursor.execute(
                    'SELECT ii42_runtime_service_query_atoms(%s, %s)',
                    (
                        str(alias),
                        f'model affinity round {round_id} for {alias.name}',
                    ),
                )
                result = cursor.fetchone()[0]
        return isinstance(result, dict) and bool(result.get('atoms'))

    def query_batch(alias: Path, lane: int) -> bool:
        texts = [
            (
                f'affinity steal lane {lane} row {row} '
                + ('semantic model affinity backlog sentinel ' * 32)
            )
            for row in range(32)
        ]
        with psycopg.connect(dsn, autocommit=True) as conn:
            barrier.wait(timeout=10)
            with conn.cursor() as cursor:
                cursor.execute(
                    'SELECT ii42_runtime_service_query_atoms_batch(%s, %s)',
                    (str(alias), texts),
                )
                result = cursor.fetchone()[0]
        return (
            isinstance(result, dict)
            and len(list(result.get('results', []))) == len(texts)
        )

    with psycopg.connect(dsn, autocommit=True) as control:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            for round_id in range(4):
                warm_results = [
                    future.result(timeout=30)
                    for future in (
                        executor.submit(query_once, aliases[0], round_id),
                        executor.submit(query_once, aliases[1], round_id),
                    )
                ]
                if warm_results != [True, True]:
                    raise AssertionError(
                        f'model affinity warmup failed: {warm_results}'
                    )

            with control.cursor() as cursor:
                cursor.execute('SELECT ii42_runtime_service_status()')
                before = dict(cursor.fetchone()[0])

            results = []
            for round_id in range(4, 28):
                results.extend(
                    future.result(timeout=30)
                    for future in (
                        executor.submit(query_once, aliases[0], round_id),
                        executor.submit(query_once, aliases[1], round_id),
                    )
                )

            steal_futures = [
                executor.submit(query_batch, aliases[0], lane)
                for lane in range(2)
            ]
            observed_affinity_steal = False
            steal_deadline = time.monotonic() + 20.0
            last_steal_status: dict[str, object] = {}
            while time.monotonic() < steal_deadline:
                with control.cursor() as cursor:
                    cursor.execute('SELECT ii42_runtime_service_status()')
                    last_steal_status = dict(cursor.fetchone()[0])
                if int(last_steal_status.get('worker_count_busy', 0)) >= 2:
                    observed_affinity_steal = True
                    break
                if all(future.done() for future in steal_futures):
                    break
                time.sleep(0.002)
            if not all(
                future.result(timeout=30)
                for future in steal_futures
            ):
                raise AssertionError('model affinity steal batches failed')
            if not observed_affinity_steal:
                raise AssertionError(
                    'same-model backlog did not use an idle non-affinity '
                    f'worker: {last_steal_status}'
                )

        with control.cursor() as cursor:
            cursor.execute('SELECT ii42_runtime_service_status()')
            after = dict(cursor.fetchone()[0])

    if not all(results):
        raise AssertionError('model affinity requests returned invalid atoms')
    load_delta = int(after.get('session_cache_loads', 0)) - int(
        before.get('session_cache_loads', 0)
    )
    if load_delta > 2:
        raise AssertionError(
            'model affinity caused repeated session reloads: '
            f'load_delta={load_delta}, before={before}, after={after}'
        )
    if int(after.get('affinity_dispatches', 0)) <= int(
        before.get('affinity_dispatches', 0)
    ):
        raise AssertionError(
            f'model affinity dispatches did not advance: {after}'
        )


def run_same_path_checkout_reload_probe(
    socket_dir: Path,
    port: int,
    model_path: Path,
    scratch_dir: Path,
) -> None:
    checkout_path = scratch_dir / 'runtime-model-same-path'
    checkout_path.mkdir()
    for child in model_path.iterdir():
        destination = checkout_path / child.name
        if child.name == 'manifest.json':
            destination.write_bytes(child.read_bytes())
        elif child.name == 'calibration':
            shutil.copytree(child, destination)
        else:
            destination.symlink_to(
                child,
                target_is_directory=child.is_dir(),
            )

    dsn = f'host={socket_dir} port={port} dbname=postgres'

    def status(cursor: psycopg.Cursor[object]) -> dict[str, object]:
        cursor.execute('SELECT ii42_runtime_service_status()')
        return dict(cursor.fetchone()[0])

    def query(
        cursor: psycopg.Cursor[object],
    ) -> tuple[list[object], str, float]:
        cursor.execute(
            'SELECT ii42_runtime_service_query_atoms(%s, %s)',
            (
                str(checkout_path),
                'same path checkout cache identity probe',
            ),
        )
        result = cursor.fetchone()[0]
        atoms = result.get('atoms') if isinstance(result, dict) else None
        signature = (
            result.get('checkout_signature')
            if isinstance(result, dict)
            else None
        )
        compiler = result.get('compiler') if isinstance(result, dict) else None
        lexical_proxy = (
            compiler.get('lexical_proxy')
            if isinstance(compiler, dict)
            else None
        )
        if not isinstance(atoms, list) or not atoms:
            raise AssertionError(
                f'same-path checkout returned invalid atoms: {result}'
            )
        if (
            not isinstance(signature, str)
            or len(signature) != 64
            or any(character not in '0123456789abcdef'
                   for character in signature)
        ):
            raise AssertionError(
                'same-path checkout returned an invalid manifest identity: '
                f'{result}'
            )
        if not isinstance(lexical_proxy, (float, int)) or lexical_proxy <= 0:
            raise AssertionError(
                'same-path checkout returned invalid compiler diagnostics: '
                f'{result}'
            )
        return atoms, signature, float(lexical_proxy)

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cursor:
            first_atoms, first_signature, first_lexical_proxy = query(cursor)
            after_first = status(cursor)
            (
                second_atoms,
                second_signature,
                second_lexical_proxy,
            ) = query(cursor)
            before_update = status(cursor)
            if (
                second_atoms != first_atoms
                or second_signature != first_signature
                or second_lexical_proxy != first_lexical_proxy
            ):
                raise AssertionError(
                    'unchanged checkout produced an unstable response'
                )
            if int(before_update.get('session_cache_loads', 0)) != int(
                after_first.get('session_cache_loads', 0)
            ):
                raise AssertionError(
                    'unchanged checkout did not reuse its ONNX session: '
                    f'first={after_first}, second={before_update}'
                )

            manifest_path = checkout_path / 'manifest.json'
            updated_manifest = json.loads(
                manifest_path.read_text(encoding='utf-8')
            )
            updated_manifest['session_cache_identity_revision'] = 1
            replacement_path = checkout_path / 'manifest.json.next'
            replacement_path.write_text(
                json.dumps(
                    updated_manifest,
                    indent=2,
                    sort_keys=True,
                )
                + '\n',
                encoding='utf-8',
            )
            os.replace(replacement_path, manifest_path)

            (
                updated_atoms,
                updated_signature,
                updated_lexical_proxy,
            ) = query(cursor)
            after_update = status(cursor)
            (
                cached_atoms,
                cached_signature,
                cached_lexical_proxy,
            ) = query(cursor)
            after_cached = status(cursor)

            calibration_relpath = updated_manifest[
                'artifacts'
            ]['query_calibration_runtime']['path']
            calibration_path = checkout_path / calibration_relpath
            calibration = bytearray(calibration_path.read_bytes())
            lexical_dims = int(
                updated_manifest['runtime_output']['lexical_dims']
            )
            for atom_id in range(lexical_dims):
                offset = 24 + atom_id * 4
                value = struct.unpack_from('<f', calibration, offset)[0]
                struct.pack_into('<f', calibration, offset, value * 1.25)
            calibration_next = calibration_path.with_suffix('.next')
            calibration_next.write_bytes(calibration)
            os.replace(calibration_next, calibration_path)
            updated_manifest[
                'artifacts'
            ]['query_calibration_runtime']['sha256'] = hashlib.sha256(
                calibration
            ).hexdigest()
            updated_manifest['compiler_cache_identity_revision'] = 1
            replacement_path.write_text(
                json.dumps(
                    updated_manifest,
                    indent=2,
                    sort_keys=True,
                )
                + '\n',
                encoding='utf-8',
            )
            os.replace(replacement_path, manifest_path)

            (
                calibration_atoms,
                calibration_signature,
                calibration_lexical_proxy,
            ) = query(cursor)
            after_calibration = status(cursor)
            (
                calibration_cached_atoms,
                calibration_cached_signature,
                calibration_cached_lexical_proxy,
            ) = query(cursor)
            after_calibration_cached = status(cursor)

    if updated_atoms != first_atoms or cached_atoms != first_atoms:
        raise AssertionError(
            'manifest-only checkout update changed deterministic atoms'
        )
    if (
        updated_signature == first_signature
        or cached_signature != updated_signature
        or updated_lexical_proxy != first_lexical_proxy
        or cached_lexical_proxy != updated_lexical_proxy
    ):
        raise AssertionError(
            'manifest-only checkout update did not publish a new stable '
            'worker identity'
        )
    if (
        calibration_signature == updated_signature
        or calibration_cached_signature != calibration_signature
        or calibration_atoms != first_atoms
        or calibration_cached_atoms != calibration_atoms
        or calibration_lexical_proxy == updated_lexical_proxy
        or calibration_cached_lexical_proxy != calibration_lexical_proxy
    ):
        raise AssertionError(
            'same-path calibration update did not replace and retain the '
            'posting compiler cache'
        )
    load_delta = int(after_update.get('session_cache_loads', 0)) - int(
        before_update.get('session_cache_loads', 0)
    )
    if load_delta != 1:
        raise AssertionError(
            'same-path checkout update did not load one new ONNX session: '
            f'load_delta={load_delta}, before={before_update}, '
            f'after={after_update}'
        )
    if int(after_cached.get('session_cache_loads', 0)) != int(
        after_update.get('session_cache_loads', 0)
    ):
        raise AssertionError(
            'updated checkout did not reuse its replacement ONNX session: '
            f'updated={after_update}, cached={after_cached}'
        )
    calibration_load_delta = int(
        after_calibration.get('session_cache_loads', 0)
    ) - int(after_cached.get('session_cache_loads', 0))
    if calibration_load_delta != 1:
        raise AssertionError(
            'same-path calibration update did not load one new ONNX session: '
            f'load_delta={calibration_load_delta}, '
            f'before={after_cached}, after={after_calibration}'
        )
    if int(
        after_calibration_cached.get('session_cache_loads', 0)
    ) != int(after_calibration.get('session_cache_loads', 0)):
        raise AssertionError(
            'calibration-updated checkout did not reuse its replacement '
            f'ONNX session: updated={after_calibration}, '
            f'cached={after_calibration_cached}'
        )


def run_mixed_query_document_probe(
    socket_dir: Path,
    port: int,
    model_path: Path,
    worker_count: int,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    expected_document_workers = worker_count - 1
    document_request_count = expected_document_workers + 1
    barrier = threading.Barrier(document_request_count)

    def encode_document_batch(lane: int) -> bool:
        texts = [
            (
                f'document lane {lane} row {row} '
                + ('long semantic document inference sentinel ' * 36)
            )
            for row in range(32)
        ]
        with psycopg.connect(dsn, autocommit=True) as conn:
            barrier.wait(timeout=10)
            with conn.cursor() as cursor:
                cursor.execute(
                    'SELECT ii42_runtime_service_document_atoms_batch(%s, %s)',
                    (str(model_path), texts),
                )
                result = cursor.fetchone()[0]
        return isinstance(result, dict) and bool(result.get('results'))

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=document_request_count
    ) as executor:
        document_futures = [
            executor.submit(encode_document_batch, lane)
            for lane in range(document_request_count)
        ]
        with psycopg.connect(dsn, autocommit=True) as control:
            deadline = time.monotonic() + 20.0
            observed_reserved_lane = False
            last_status: dict[str, object] = {}
            while time.monotonic() < deadline:
                with control.cursor() as cursor:
                    cursor.execute('SELECT ii42_runtime_service_status()')
                    last_status = dict(cursor.fetchone()[0])
                if (
                    int(last_status.get('document_workers_busy', 0))
                        == expected_document_workers
                    and (
                        int(last_status.get('queue_depth', 0)) >= 1
                        or int(
                            last_status.get('response_slots_in_use', 0)
                        ) >= int(
                            last_status.get('document_response_limit', 0)
                        )
                    )
                ):
                    observed_reserved_lane = True
                    break
                if all(future.done() for future in document_futures):
                    break
                time.sleep(0.002)

            if not observed_reserved_lane:
                raise AssertionError(
                    'document work did not preserve one execution lane: '
                    f'{last_status}'
                )
            if int(
                last_status.get('document_response_slots_in_use', -1)
            ) > int(last_status.get('document_response_limit', 0)):
                raise AssertionError(
                    'document work consumed the reserved query response '
                    f'slot: {last_status}'
                )

            with control.cursor() as cursor:
                cursor.execute(
                    'SELECT ii42_runtime_service_query_atoms(%s, %s)',
                    (
                        str(model_path),
                        'latency-sensitive query lane sentinel',
                    ),
                )
                query_result = cursor.fetchone()[0]
            query_preempted_waiting_document = not all(
                future.done()
                for future in document_futures
            )
            document_results = [
                future.result(timeout=30)
                for future in document_futures
            ]

    if not isinstance(query_result, dict) or not query_result.get('atoms'):
        raise AssertionError(
            f'reserved query lane returned invalid output: {query_result}'
        )
    if not query_preempted_waiting_document:
        raise AssertionError(
            'query completed only after all document requests; '
            'the reserved execution lane was ineffective'
        )
    if document_results != [True] * document_request_count:
        raise AssertionError(
            f'mixed document batches failed: {document_results}'
        )


def run_completed_response_reservation_probe(
    socket_dir: Path,
    port: int,
    model_path: Path,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    document_connections = [
        psycopg.connect(dsn, autocommit=True)
        for _ in range(8)
    ]
    backend_pids: list[int] = []
    stopped_pids: list[int] = []
    futures: list[concurrent.futures.Future[bool]] = []
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=8)
    control = psycopg.connect(dsn, autocommit=True)

    def runtime_status() -> dict[str, object]:
        with control.cursor() as cursor:
            cursor.execute('SELECT ii42_runtime_service_status()')
            return dict(cursor.fetchone()[0])

    def encode_document_batch(
        connection: psycopg.Connection[tuple[object, ...]],
        lane: int,
    ) -> bool:
        texts = [
            (
                f'completed response reservation lane {lane} row {row} '
                + ('semantic document response occupancy sentinel ' * 39)
            )
            for row in range(32)
        ]
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT ii42_runtime_service_document_atoms_batch(%s, %s)',
                (str(model_path), texts),
            )
            result = cursor.fetchone()[0]
        return isinstance(result, dict) and bool(result.get('results'))

    try:
        for connection in document_connections:
            with connection.cursor() as cursor:
                cursor.execute('SELECT pg_backend_pid()')
                backend_pids.append(int(cursor.fetchone()[0]))

        for lane in range(7):
            future = executor.submit(
                encode_document_batch,
                document_connections[lane],
                lane,
            )
            futures.append(future)
            deadline = time.monotonic() + 20.0
            status: dict[str, object] = {}
            while time.monotonic() < deadline:
                status = runtime_status()
                if (
                    status.get('request_processing') is True
                    and int(status.get('processing_owner_pid', 0))
                        == backend_pids[lane]
                ):
                    break
                if future.done():
                    raise AssertionError(
                        'document response completed before its owner could '
                        f'be paused: lane={lane}, status={status}'
                    )
                time.sleep(0.001)
            else:
                raise AssertionError(
                    'document response owner never entered processing: '
                    f'lane={lane}, status={status}'
                )

            os.kill(backend_pids[lane], signal.SIGSTOP)
            stopped_pids.append(backend_pids[lane])
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                status = runtime_status()
                if (
                    int(status.get('response_slots_ready', 0)) >= lane + 1
                    and int(
                        status.get(
                            'document_response_slots_in_use',
                            0,
                        )
                    ) == lane + 1
                ):
                    break
                time.sleep(0.002)
            else:
                raise AssertionError(
                    'paused document owner did not retain its completed '
                    f'response: lane={lane}, status={status}'
                )

        eighth = executor.submit(
            encode_document_batch,
            document_connections[7],
            7,
        )
        futures.append(eighth)
        deadline = time.monotonic() + 1.0
        status = {}
        while time.monotonic() < deadline:
            status = runtime_status()
            if int(
                status.get('document_response_slots_in_use', 0)
            ) > int(status.get('document_response_limit', 0)):
                raise AssertionError(
                    'completed document responses consumed the reserved '
                    f'query slot: {status}'
                )
            if eighth.done():
                raise AssertionError(
                    'eighth document bypassed the completed-response '
                    f'admission limit: {status}'
                )
            time.sleep(0.005)

        with control.cursor() as cursor:
            cursor.execute("SET statement_timeout = '15s'")
            cursor.execute(
                'SELECT ii42_runtime_service_query_atoms(%s, %s)',
                (
                    str(model_path),
                    'query admitted beside seven completed document responses',
                ),
            )
            query_result = cursor.fetchone()[0]
            cursor.execute('RESET statement_timeout')
        if (
            not isinstance(query_result, dict)
            or not query_result.get('atoms')
        ):
            raise AssertionError(
                f'reserved query response was invalid: {query_result}'
            )
        for backend_pid in stopped_pids:
            os.kill(backend_pid, signal.SIGCONT)
        stopped_pids.clear()
        document_results = [
            future.result(timeout=30)
            for future in futures
        ]
        if document_results != [True] * 8:
            raise AssertionError(
                'document responses did not drain after reserved query: '
                f'{document_results}'
            )
    finally:
        active_error = sys.exc_info()[0] is not None
        cleanup_error: Exception | None = None
        for backend_pid in stopped_pids:
            try:
                os.kill(backend_pid, signal.SIGCONT)
            except ProcessLookupError:
                pass
        for future in futures:
            try:
                future.result(timeout=30)
            except Exception as exc:
                if cleanup_error is None:
                    cleanup_error = exc
        executor.shutdown(wait=True, cancel_futures=True)
        for connection in document_connections:
            connection.close()
        control.close()
        if not active_error and cleanup_error is not None:
            raise cleanup_error


def run_single_build_pipeline_probe(
    socket_dir: Path,
    port: int,
    model_path: Path,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    escaped_model_path = str(model_path).replace("'", "''")

    with psycopg.connect(dsn, autocommit=True) as control:
        with control.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE runtime_pipeline_docs (
                    id integer PRIMARY KEY,
                    body text NOT NULL
                )
                """
            )
            cursor.execute(
                """
                INSERT INTO runtime_pipeline_docs (id, body)
                SELECT
                    value,
                    'pipeline document ' || value || ' ' ||
                    repeat(
                        'semantic lexical posting concurrency sentinel ',
                        24
                    )
                FROM generate_series(1, 512) AS value
                """
            )
            cursor.execute('SELECT ii42_runtime_service_status()')
            before = dict(cursor.fetchone()[0])

        def build_index(index_name: str) -> None:
            with psycopg.connect(dsn, autocommit=True) as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        f"""
                        CREATE INDEX {index_name}
                        ON runtime_pipeline_docs
                        USING ii42 (body)
                        WITH (
                            sae = true,
                            model_path = '{escaped_model_path}',
                            consistency = manual
                        )
                        """
                    )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            build = executor.submit(
                build_index,
                'runtime_pipeline_docs_a_idx',
            )
            observed_parallel = False
            last_status: dict[str, object] = {}
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                with control.cursor() as cursor:
                    cursor.execute('SELECT ii42_runtime_service_status()')
                    last_status = dict(cursor.fetchone()[0])
                if int(last_status.get('document_workers_busy', 0)) >= 2:
                    observed_parallel = True
                    break
                if build.done():
                    break
                time.sleep(0.002)
            build.result(timeout=120)

        if not observed_parallel:
            raise AssertionError(
                'one CREATE INDEX did not keep two document batches in '
                f'flight: {last_status}'
            )

        build_index('runtime_pipeline_docs_b_idx')
        with control.cursor() as cursor:
            cursor.execute('SELECT ii42_runtime_service_status()')
            after = dict(cursor.fetchone()[0])
            cursor.execute(
                """
                SELECT
                    index_name::text,
                    (ii42_index_status(index_name)->>'query_ready')::boolean,
                    (
                        ii42_index_status(index_name)
                        #>> '{generation,posting,record_count}'
                    )::integer
                FROM unnest(
                    ARRAY[
                        'runtime_pipeline_docs_a_idx'::regclass,
                        'runtime_pipeline_docs_b_idx'::regclass
                    ]
                ) AS index_name
                ORDER BY index_name::text
                """
            )
            index_rows = cursor.fetchall()

        if any(
            ready is not True or int(record_count) != 512
            for _, ready, record_count in index_rows
        ):
            raise AssertionError(
                f'pipelined index generations are invalid: {index_rows}'
            )
        if int(after.get('document_dispatches', 0)) - int(
            before.get('document_dispatches', 0)
        ) < 4:
            raise AssertionError(
                'pipelined builds did not dispatch multiple document batches: '
                f'before={before}, after={after}'
            )

        queries = (
            'semantic posting concurrency',
            'lexical pipeline document',
            'sentinel 417',
        )
        for query in queries:
            rankings: list[list[tuple[int, float]]] = []
            with control.cursor() as cursor:
                for index_name in (
                    'runtime_pipeline_docs_a_idx',
                    'runtime_pipeline_docs_b_idx',
                ):
                    cursor.execute(
                        """
                        SELECT source.id, hit.score::float8
                        FROM ii42_search(%s::regclass, %s, 25) AS hit
                        JOIN runtime_pipeline_docs AS source
                            ON source.ctid = hit.ctid
                        ORDER BY hit.score DESC, source.id
                        """,
                        (index_name, query),
                    )
                    rankings.append(
                        [
                            (int(document_id), float(score))
                            for document_id, score in cursor.fetchall()
                        ]
                    )
            if rankings[0] != rankings[1]:
                raise AssertionError(
                    f'pipelined build ranking is nondeterministic for {query!r}'
                )

        with control.cursor() as cursor:
            cursor.execute('DROP TABLE runtime_pipeline_docs CASCADE')


def run_runtime_owner_cancellation_probe(
    socket_dir: Path,
    port: int,
    model_path: Path,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    victim = psycopg.connect(dsn, autocommit=True)
    control = psycopg.connect(dsn, autocommit=True)

    try:
        with victim.cursor() as cursor:
            cursor.execute('SELECT pg_backend_pid()')
            victim_pid = int(cursor.fetchone()[0])
        with control.cursor() as cursor:
            cursor.execute('SELECT ii42_runtime_service_status()')
            before = dict(cursor.fetchone()[0])

        texts = [
            (
                f'cancellation batch row {row} '
                + ('semantic runtime owner cancellation sentinel ' * 40)
            )
            for row in range(32)
        ]

        def submit_victim() -> str:
            with victim.cursor() as cursor:
                cursor.execute(
                    'SELECT ii42_runtime_service_query_atoms_batch(%s, %s)',
                    (str(model_path), texts),
                )
                row = cursor.fetchone()
            return 'completed' if row is not None else 'missing'

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(submit_victim)
            deadline = time.monotonic() + 15.0
            observed_processing = False
            while time.monotonic() < deadline:
                with control.cursor() as cursor:
                    cursor.execute('SELECT ii42_runtime_service_status()')
                    current = dict(cursor.fetchone()[0])
                if (
                    current.get('request_processing') is True
                    and int(current.get('processing_owner_pid', 0))
                        == victim_pid
                    and int(current.get('processing_batch_count', 0)) == 32
                ):
                    observed_processing = True
                    break
                if future.done():
                    break
                time.sleep(0.005)
            if not observed_processing:
                raise AssertionError(
                    'large runtime batch completed before cancellation '
                    f'could observe it: status={current}'
                )

            with control.cursor() as cursor:
                cursor.execute('SELECT pg_cancel_backend(%s)', (victim_pid,))
                canceled = bool(cursor.fetchone()[0])
            if not canceled:
                raise AssertionError(
                    f'pg_cancel_backend({victim_pid}) returned false'
                )
            try:
                future.result(timeout=15)
            except psycopg.errors.QueryCanceled:
                pass
            else:
                raise AssertionError(
                    'runtime owner request completed despite cancellation'
                )
        victim.close()

        with control.cursor() as cursor:
            cursor.execute(
                'SELECT ii42_runtime_service_query_atoms(%s, %s)',
                (str(model_path), 'post cancellation service sentinel'),
            )
            if cursor.fetchone() is None:
                raise AssertionError(
                    'post-cancellation runtime request returned no row'
                )

        deadline = time.monotonic() + 15.0
        after: dict[str, object] = {}
        while time.monotonic() < deadline:
            with control.cursor() as cursor:
                cursor.execute('SELECT ii42_runtime_service_status()')
                after = dict(cursor.fetchone()[0])
            if (
                after.get('request_processing') is False
                and int(after.get('response_slots_in_use', -1)) == 0
                and int(after.get('response_slots_ready', -1)) == 0
                and int(after.get('response_slots_writing', -1)) == 0
            ):
                break
            time.sleep(0.01)
        else:
            raise AssertionError(
                f'runtime slots did not drain after cancellation: {after}'
            )

        if int(after.get('canceled_requests', 0)) <= int(
            before.get('canceled_requests', 0)
        ):
            raise AssertionError(
                f'caller cancellation was not recorded: before={before}, '
                f'after={after}'
            )
        if int(after.get('orphan_responses', 0)) <= int(
            before.get('orphan_responses', 0)
        ):
            raise AssertionError(
                f'orphan response was not discarded: before={before}, '
                f'after={after}'
            )
        if int(after.get('runtime_terminations', 0)) <= int(
            before.get('runtime_terminations', 0)
        ):
            raise AssertionError(
                'in-flight ONNX execution was not cooperatively terminated: '
                f'before={before}, after={after}'
            )
        if int(after.get('runtime_liveness_timeouts', 0)) != int(
            before.get('runtime_liveness_timeouts', 0)
        ):
            raise AssertionError(
                'caller cancellation was misclassified as a liveness timeout: '
                f'before={before}, after={after}'
            )
    finally:
        victim.close()
        control.close()


def run_batch_request_validation_probe(
    socket_dir: Path,
    port: int,
    model_path: Path,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    cases = [
        (
            'empty batch',
            [],
            'must be one-dimensional',
        ),
        (
            'null row',
            ['valid row', None],
            'must not contain nulls',
        ),
        (
            'row limit',
            [f'row {index}' for index in range(33)],
            'invalid ii42 runtime text batch size',
        ),
        (
            'packed text limit',
            ['a' * 40_000, 'b' * 40_000],
            'transport limit',
        ),
    ]
    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            for label, texts, expected_error in cases:
                try:
                    cur.execute(
                        'SELECT ii42_runtime_service_query_atoms_batch(%s, %s)',
                        (str(model_path), texts),
                    )
                except psycopg.Error as exc:
                    if expected_error not in str(exc):
                        raise AssertionError(
                            f'{label} returned unexpected error: {exc}'
                        ) from exc
                else:
                    raise AssertionError(f'{label} should have failed')

            cur.execute('SELECT ii42_runtime_service_status()')
            status = cur.fetchone()[0]
    if status.get('worker_ready') is not True:
        raise AssertionError(
            f'batch validation errors damaged the runtime worker: {status}'
        )


def expect_database_error(
    cursor: psycopg.Cursor[tuple[object, ...]],
    sql: str,
    expected_error: str,
) -> None:
    try:
        cursor.execute(sql)
    except psycopg.Error as exc:
        if expected_error not in str(exc):
            raise AssertionError(
                f'unexpected database error for {sql!r}: {exc}'
            ) from exc
    else:
        raise AssertionError(f'statement should have failed: {sql}')


def run_semantic_product_contract_probe(
    socket_dir: Path,
    port: int,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    with psycopg.connect(dsn, autocommit=True) as connection:
        with connection.cursor() as cursor:
            expect_database_error(
                cursor,
                "SELECT ii42_index_options('docs_pkey'::regclass)",
                'must use ii42 access method',
            )
            expect_database_error(
                cursor,
                """
                CREATE INDEX invalid_sae_k1_idx
                ON docs USING ii42 (body)
                WITH (sae = true, k1 = 1.2)
                """,
                'not valid with sae=true',
            )
            cursor.execute(
                """
                CREATE INDEX valid_sae_automatic_idx
                ON docs USING ii42 (body)
                WITH (
                    sae = true,
                    consistency = realtime,
                    auto_rebuild_threshold = 1,
                    auto_rebuild_delta_bytes = 1024
                )
                """
            )
            cursor.execute(
                """
                SELECT
                    auto_rebuild_threshold,
                    auto_rebuild_delta_bytes
                FROM ii42_index_details(
                    'valid_sae_automatic_idx'::regclass
                )
                """
            )
            automatic_details = cursor.fetchone()
            if automatic_details != (1, 1024):
                raise AssertionError(
                    'SAE realtime compaction thresholds were not preserved: '
                    f'{automatic_details}'
                )
            cursor.execute('DROP INDEX valid_sae_automatic_idx')

            cursor.execute(
                """
                SELECT
                    auto_rebuild_threshold,
                    auto_rebuild_delta_bytes,
                    auto_rebuild_churn_ratio,
                    query_overlay_max_records,
                    query_overlay_max_bytes
                FROM ii42_index_details('docs_body_idx'::regclass)
                """
            )
            details = cursor.fetchone()
            if details != (1, 1048576, None, None, None):
                raise AssertionError(
                    f'SAE details expose inapplicable policy fields: {details}'
                )

            cursor.execute(
                """
                SELECT
                    details.index_bytes,
                    (
                        status#>>'{generation,posting,bytes}'
                    )::int8
                FROM ii42_index_details(
                    'docs_body_idx'::regclass
                ) AS details
                CROSS JOIN LATERAL (
                    SELECT ii42_index_status(
                        'docs_body_idx'::regclass
                    ) AS status
                ) AS current_status
                """
            )
            reported_bytes, posting_bytes = cursor.fetchone()
            if reported_bytes <= 0 or reported_bytes != posting_bytes:
                raise AssertionError(
                    'SAE index_bytes does not report the active unified '
                    f'posting payload: details={reported_bytes} '
                    f'posting={posting_bytes}'
                )

            cursor.execute(
                """
                SELECT
                    recommended_options,
                    recommended_consistency,
                    recommended_auto_rebuild_threshold,
                    recommended_auto_rebuild_delta_bytes,
                    recommended_auto_rebuild_churn_ratio
                FROM ii42_index_policy_recommend(
                    'docs_body_idx'::regclass,
                    'balanced'
                )
                """
            )
            balanced = cursor.fetchone()
            if balanced != (
                "WITH (consistency = 'realtime')",
                'realtime',
                None,
                None,
                None,
            ):
                raise AssertionError(
                    f'illegal SAE balanced recommendation: {balanced}'
                )

            cursor.execute(
                """
                SELECT
                    recommended_options,
                    recommended_consistency,
                    recommended_auto_rebuild_threshold,
                    recommended_auto_rebuild_delta_bytes,
                    recommended_auto_rebuild_churn_ratio
                FROM ii42_index_policy_recommend(
                    'docs_body_idx'::regclass,
                    'query_first'
                )
                """
            )
            query_first = cursor.fetchone()
            if query_first != (
                "WITH (consistency = 'eventual', "
                'auto_rebuild_threshold = 50000)',
                'eventual',
                50000,
                None,
                None,
            ):
                raise AssertionError(
                    f'illegal SAE query-first recommendation: {query_first}'
                )

            expect_database_error(
                cursor,
                """
                SELECT *
                FROM ii42_index_policy_recommend(
                    'docs_body_idx'::regclass,
                    'heavy_insert_skew'
                )
                """,
                'applies only to sae=false indexes',
            )

            cursor.execute(
                """
                CREATE TABLE semantic_realtime_docs (
                    id integer PRIMARY KEY,
                    body text NOT NULL
                )
                """
            )
            cursor.execute(
                """
                INSERT INTO semantic_realtime_docs VALUES
                    (1, 'realtime semantic first'),
                    (2, 'realtime semantic second')
                """
            )
            cursor.execute(
                """
                CREATE INDEX semantic_realtime_docs_idx
                ON semantic_realtime_docs USING ii42 (body)
                WITH (sae = true, consistency = realtime)
                """
            )
            cursor.execute(
                """
                SELECT ii42_index_status(
                    'semantic_realtime_docs_idx'::regclass
                )
                """
            )
            initial_realtime_status = cursor.fetchone()[0]
            initial_realtime_generation = initial_realtime_status[
                'generation'
            ]['generation_id']
            cursor.execute(
                """
                SELECT ii42_index_try_maintenance_lock(
                    'semantic_realtime_docs_idx'::regclass
                )
                """
            )
            lock_row = cursor.fetchone()
            if lock_row is None or lock_row[0] is not True:
                raise AssertionError(
                    'could not fence realtime SAE delta observation'
                )
            cursor.execute(
                """
                INSERT INTO semantic_realtime_docs
                VALUES (3, 'realtime semantic committed third')
                """
            )
            cursor.execute(
                """
                SELECT
                    ii42_index_status(
                        'semantic_realtime_docs_idx'::regclass
                    ),
                    (
                        SELECT count(*)
                        FROM ii42_search(
                            'semantic_realtime_docs_idx'::regclass,
                            'realtime semantic committed third',
                            3
                        )
                    )
                """
            )
            realtime_status, realtime_hits = cursor.fetchone()
            if (
                int(realtime_hits) != 3
                or realtime_status['generation']['generation_id']
                != initial_realtime_generation
                or int(realtime_status['generation']['docs']) != 2
                or int(realtime_status['details']['pending_writes']) != 1
                or int(realtime_status['details']['delta_records']) != 1
                or int(realtime_status['details']['delta_bytes']) <= 0
            ):
                raise AssertionError(
                    'realtime SAE insert did not expose one exact delta: '
                    f'{realtime_status}, hits={realtime_hits}'
                )
            cursor.execute(
                """
                SELECT source.id
                FROM ii42_search(
                    'semantic_realtime_docs_idx'::regclass,
                    'realtime semantic committed third',
                    3
                ) AS hit
                JOIN semantic_realtime_docs AS source
                  ON source.ctid = hit.ctid
                LIMIT 1
                """
            )
            deleted_id = int(cursor.fetchone()[0])
            cursor.execute(
                'DELETE FROM semantic_realtime_docs WHERE id = %s',
                (deleted_id,),
            )
            cursor.execute(
                """
                SELECT array_agg(source.id)
                FROM ii42_search(
                    'semantic_realtime_docs_idx'::regclass,
                    'realtime semantic committed third',
                    2
                ) AS hit
                JOIN semantic_realtime_docs AS source
                  ON source.ctid = hit.ctid
                """
            )
            remaining_ids = cursor.fetchone()[0]
            if (
                remaining_ids is None
                or len(remaining_ids) != 2
                or deleted_id in remaining_ids
            ):
                raise AssertionError(
                    'SAE visibility left a deleted candidate in top-k: '
                    f'deleted={deleted_id}, remaining={remaining_ids}'
                )
            cursor.execute('VACUUM semantic_realtime_docs')
            cursor.execute(
                """
                SELECT ii42_index_status(
                    'semantic_realtime_docs_idx'::regclass
                )
                """
            )
            vacuumed_status = cursor.fetchone()[0]
            if (
                vacuumed_status['generation']['generation_id']
                != initial_realtime_generation
                or int(vacuumed_status['generation']['docs']) != 2
                or int(vacuumed_status['details']['pending_deletes']) < 1
                or int(vacuumed_status['details']['delta_records']) < 2
                or int(vacuumed_status['details']['delta_bytes']) <= 0
            ):
                raise AssertionError(
                    'realtime SAE vacuum did not publish a tombstone delta: '
                    f'{vacuumed_status}'
                )
            cursor.execute(
                """
                SELECT ii42_index_maintenance_unlock(
                    'semantic_realtime_docs_idx'::regclass
                )
                """
            )
            maintenance_results = []
            compacted_status = vacuumed_status
            for _ in range(4):
                cursor.execute(
                    """
                    SELECT ii42_index_maintain(
                        'semantic_realtime_docs_idx'::regclass
                    )
                    """
                )
                maintenance_results.append(str(cursor.fetchone()[0]))
                cursor.execute(
                    """
                    SELECT ii42_index_status(
                        'semantic_realtime_docs_idx'::regclass
                    )
                    """
                )
                compacted_status = cursor.fetchone()[0]
                if (
                    compacted_status['generation']['generation_id']
                    != initial_realtime_generation
                    and int(
                        compacted_status['details']['delta_records']
                    ) == 0
                ):
                    break
            if (
                compacted_status['generation']['generation_id']
                == initial_realtime_generation
                or int(compacted_status['generation']['docs']) != 2
                or int(compacted_status['details']['pending_writes']) != 0
                or int(compacted_status['details']['pending_deletes']) != 0
                or int(compacted_status['details']['delta_records']) != 0
                or int(compacted_status['details']['delta_bytes']) != 0
            ):
                raise AssertionError(
                    'realtime SAE delta did not compact exactly: '
                    f'results={maintenance_results}, '
                    f'status={compacted_status}'
                )
            cursor.execute('DROP TABLE semantic_realtime_docs')


def run_low_work_mem_semantic_rebuild_probe(
    socket_dir: Path,
    port: int,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    with psycopg.connect(dsn, autocommit=True) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                'SHOW ii42.maintenance_rebuild_memory_budget',
            )
            previous_budget = str(cursor.fetchone()[0])
            cursor.execute(
                "ALTER SYSTEM SET "
                "ii42.maintenance_rebuild_memory_budget = '1MB'",
            )
            cursor.execute('SELECT pg_reload_conf()')
            deadline = time.monotonic() + 5.0
            while True:
                cursor.execute(
                    'SHOW ii42.maintenance_rebuild_memory_budget',
                )
                if str(cursor.fetchone()[0]) == '1MB':
                    break
                if time.monotonic() >= deadline:
                    raise AssertionError(
                        'semantic rebuild memory budget did not reload',
                    )
                time.sleep(0.05)

            try:
                cursor.execute("SET work_mem = '64kB'")
                cursor.execute(
                    """
                    CREATE TABLE semantic_spill_docs (
                        id integer PRIMARY KEY,
                        body text NOT NULL
                    )
                    """
                )
                cursor.execute(
                    """
                    INSERT INTO semantic_spill_docs
                    SELECT
                        value,
                        'semantic spill batch document ' || value || ' group '
                            || (value % 97)
                    FROM pg_catalog.generate_series(1, 4096) AS value
                    """
                )
                cursor.execute(
                    """
                    CREATE INDEX semantic_spill_docs_idx
                    ON semantic_spill_docs
                    USING ii42 (body)
                    WITH (
                        sae = true,
                        consistency = realtime,
                        auto_rebuild_threshold = 1000000,
                        auto_rebuild_delta_bytes = 2147483647
                    )
                    """
                )
                cursor.execute(
                    """
                    SELECT ii42_index_status(
                        'semantic_spill_docs_idx'::regclass
                    )
                    """
                )
                initial_status = cursor.fetchone()[0]
                cursor.execute(
                    """
                    SELECT ii42_generation_cache_state_json(
                        'semantic_spill_docs_idx'::regclass
                    )
                    """
                )
                initial_cache = cursor.fetchone()[0]
                cursor.execute(
                    """
                    SELECT count(*)
                    FROM ii42_search(
                        'semantic_spill_docs_idx'::regclass,
                        'semantic spill batch group 31',
                        10
                    )
                    """
                )
                initial_hits = int(cursor.fetchone()[0])
                cursor.execute(
                    """
                    UPDATE semantic_spill_docs
                    SET body = body || ' rebuilt'
                    WHERE id <= 256
                    """
                )
                cursor.execute(
                    """
                    ALTER INDEX semantic_spill_docs_idx SET (
                        auto_rebuild_threshold = 1
                    )
                    """
                )
                budget_results: list[str] = []
                for _ in range(3):
                    cursor.execute(
                        """
                        SELECT ii42_index_try_maintain(
                            'semantic_spill_docs_idx'::regclass
                        )
                        """
                    )
                    budget_result = str(cursor.fetchone()[0])
                    budget_results.append(budget_result)
                    if 'reason=shared_unified_delta' not in budget_result:
                        break
                cursor.execute(
                    """
                    SELECT ii42_index_status(
                        'semantic_spill_docs_idx'::regclass
                    )
                    """
                )
                budget_status = cursor.fetchone()[0]
                cursor.execute(
                    """
                    SELECT count(*)
                    FROM ii42_search(
                        'semantic_spill_docs_idx'::regclass,
                        'semantic spill batch rebuilt',
                        100
                    ) AS hit
                    JOIN semantic_spill_docs AS docs
                      ON docs.ctid = hit.ctid
                    WHERE docs.id <= 256
                    """
                )
                budget_hits = int(cursor.fetchone()[0])
                cursor.execute('REINDEX INDEX semantic_spill_docs_idx')
                cursor.execute(
                    """
                    SELECT ii42_index_status(
                        'semantic_spill_docs_idx'::regclass
                    )
                    """
                )
                rebuilt_status = cursor.fetchone()[0]
                cursor.execute(
                    """
                    SELECT ii42_generation_cache_state_json(
                        'semantic_spill_docs_idx'::regclass
                    )
                    """
                )
                rebuilt_cache = cursor.fetchone()[0]
                cursor.execute('DROP TABLE semantic_spill_docs')
            finally:
                cursor.execute(
                    'ALTER SYSTEM RESET '
                    'ii42.maintenance_rebuild_memory_budget',
                )
                cursor.execute('SELECT pg_reload_conf()')
                deadline = time.monotonic() + 5.0
                while True:
                    cursor.execute(
                        'SHOW ii42.maintenance_rebuild_memory_budget',
                    )
                    if str(cursor.fetchone()[0]) == previous_budget:
                        break
                    if time.monotonic() >= deadline:
                        raise AssertionError(
                            'semantic rebuild memory budget did not reset',
                        )
                    time.sleep(0.05)

    initial_generation = initial_status['generation']
    budget_generation = budget_status['generation']
    rebuilt_generation = rebuilt_status['generation']
    if initial_hits != 10:
        raise AssertionError(
            f'low-work-mem semantic query returned {initial_hits} rows'
        )
    if (
        not initial_generation['atomic']
        or not initial_generation['valid']
        or int(initial_generation['docs']) != 4096
        or initial_cache['generation']['rebuild_builder']
            != 'semantic_stream'
    ):
        raise AssertionError(
            f'low-work-mem initial generation is invalid: {initial_status}'
        )
    if (
        'reason=memory_budget' not in budget_result
        or budget_generation['generation_id']
            != initial_generation['generation_id']
        or int(budget_status['details']['delta_records']) <= 0
        or int(budget_status['details']['pending_writes']) <= 0
        or budget_hits <= 0
    ):
        raise AssertionError(
            'automatic semantic compaction did not preserve exact delta under '
            f'the memory gate: results={budget_results}, '
            f'status={budget_status}, hits={budget_hits}'
        )
    if (
        not rebuilt_generation['atomic']
        or not rebuilt_generation['valid']
        or int(rebuilt_generation['docs']) != 4096
        or rebuilt_cache['generation']['rebuild_builder']
            != 'semantic_stream'
        or rebuilt_generation['generation_id']
            == initial_generation['generation_id']
    ):
        raise AssertionError(
            f'low-work-mem rebuilt generation is invalid: {rebuilt_status}'
        )


def run_database_lifecycle_probe(
    socket_dir: Path,
    port: int,
    worker_count: int,
) -> None:
    database_name = 'ii42_worker_lifecycle_probe'
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    with psycopg.connect(dsn, autocommit=True) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT application_name, count(*)
                FROM pg_catalog.pg_stat_activity
                WHERE datname = 'template1'
                  AND pid <> pg_catalog.pg_backend_pid()
                GROUP BY application_name
                """
            )
            template_sessions = {
                str(application_name): int(count)
                for application_name, count in cursor.fetchall()
            }
            expected_control_sessions = {
                'ii42 runtime service': worker_count,
                'ii42 background supervisor': 1,
            }
            if template_sessions != expected_control_sessions:
                raise AssertionError(
                    'ii42 workers did not attach only to the configured '
                    f'control database: {template_sessions}'
                )

            cursor.execute(
                f'CREATE DATABASE {database_name} TEMPLATE template0'
            )

        probe_dsn = (
            f'host={socket_dir} port={port} dbname={database_name}'
        )
        with psycopg.connect(probe_dsn, autocommit=True) as probe_connection:
            with probe_connection.cursor() as probe_cursor:
                probe_cursor.execute('CREATE EXTENSION ii42')
                probe_cursor.execute(
                    """
                    CREATE TABLE docs (
                        id integer PRIMARY KEY,
                        body text NOT NULL
                    )
                    """
                )
                probe_cursor.execute(
                    """
                    INSERT INTO docs
                    SELECT value, 'worker lifecycle document ' || value
                    FROM pg_catalog.generate_series(1, 100) AS value
                    """
                )
                probe_cursor.execute(
                    """
                    CREATE INDEX docs_body_idx
                    ON docs
                    USING ii42 (body)
                    WITH (
                        sae = false,
                        consistency = eventual,
                        auto_rebuild_threshold = 1
                    )
                    """
                )
                probe_cursor.execute(
                    """
                    UPDATE docs
                    SET body = body || ' updated'
                    WHERE id <= 10
                    """
                )
                probe_cursor.execute('SELECT ii42_index_touch_maintenance()')

        # Give the supervisor enough time to visit this database and verify
        # that its one-shot worker releases the database connection afterward.
        time.sleep(2.0)
        deadline = time.monotonic() + 10.0
        while True:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT application_name
                    FROM pg_catalog.pg_stat_activity
                    WHERE datname = %s
                    """,
                    (database_name,),
                )
                sessions = [row[0] for row in cursor.fetchall()]
            if not sessions:
                break
            if time.monotonic() >= deadline:
                raise AssertionError(
                    'ii42 worker kept application database pinned: '
                    f'{sessions}'
                )
            time.sleep(0.1)

        with connection.cursor() as cursor:
            cursor.execute(f'DROP DATABASE {database_name}')


def run_control_database_independence_probe(
    socket_dir: Path,
    port: int,
    model_path: Path,
) -> None:
    control_dsn = f'host={socket_dir} port={port} dbname=template1'
    primary_database = 'ii42_application_primary'
    second_database = 'ii42_application_second'
    database_names = (primary_database, second_database)

    with psycopg.connect(control_dsn, autocommit=True) as control:
        with control.cursor() as cursor:
            cursor.execute(
                f'ALTER DATABASE postgres RENAME TO {primary_database}'
            )
            cursor.execute(
                f'CREATE DATABASE {second_database} TEMPLATE template0'
            )

        try:
            for database_name in database_names:
                dsn = (
                    f'host={socket_dir} port={port} '
                    f'dbname={database_name}'
                )
                with psycopg.connect(dsn, autocommit=True) as application:
                    with application.cursor() as cursor:
                        if database_name == second_database:
                            cursor.execute('CREATE EXTENSION ii42')
                        cursor.execute(
                            'SELECT ii42_runtime_service_query_atoms(%s, %s)',
                            (
                                str(model_path),
                                f'control database probe {database_name}',
                            ),
                        )
                        encoding = cursor.fetchone()[0]
                        if not isinstance(encoding, dict) or not encoding.get(
                            'atoms'
                        ):
                            raise AssertionError(
                                'runtime encoding failed without a postgres '
                                f'database: {database_name}={encoding}'
                            )
                        cursor.execute(
                            """
                            CREATE TABLE control_database_docs (
                                id integer PRIMARY KEY,
                                body text NOT NULL
                            )
                            """
                        )
                        cursor.execute(
                            """
                            INSERT INTO control_database_docs
                            SELECT
                                value,
                                'control database maintenance row ' || value
                            FROM generate_series(1, 32) AS value
                            """
                        )
                        cursor.execute(
                            """
                            CREATE INDEX control_database_docs_idx
                            ON control_database_docs
                            USING ii42 (body)
                            WITH (
                                sae = false,
                                consistency = eventual,
                                auto_rebuild_threshold = 1
                            )
                            """
                        )
                        cursor.execute(
                            """
                            UPDATE control_database_docs
                            SET body = body || ' changed'
                            WHERE id <= 4
                            """
                        )
                        cursor.execute(
                            'SELECT ii42_index_touch_maintenance()'
                        )

            deadline = time.monotonic() + 20.0
            last_states: dict[str, tuple[int, int]] = {}
            while time.monotonic() < deadline:
                last_states = {}
                for database_name in database_names:
                    dsn = (
                        f'host={socket_dir} port={port} '
                        f'dbname={database_name}'
                    )
                    with psycopg.connect(dsn, autocommit=True) as application:
                        with application.cursor() as cursor:
                            cursor.execute(
                                """
                                SELECT
                                    (
                                        ii42_index_status(
                                            'control_database_docs_idx'
                                                ::regclass
                                        )
                                        #>> '{details,delta_records}'
                                    )::integer,
                                    (
                                        ii42_index_status(
                                            'control_database_docs_idx'
                                                ::regclass
                                        )
                                        #>> '{details,pending_writes}'
                                    )::integer
                                """
                            )
                            delta_records, pending_writes = cursor.fetchone()
                            last_states[database_name] = (
                                int(delta_records),
                                int(pending_writes),
                            )
                if all(state == (0, 0) for state in last_states.values()):
                    break
                time.sleep(0.1)
            else:
                raise AssertionError(
                    'maintenance did not converge across application '
                    f'databases without postgres: {last_states}'
                )
        finally:
            for database_name in database_names:
                dsn = (
                    f'host={socket_dir} port={port} '
                    f'dbname={database_name}'
                )
                try:
                    with psycopg.connect(
                        dsn,
                        autocommit=True,
                    ) as application:
                        with application.cursor() as cursor:
                            cursor.execute(
                                'DROP TABLE IF EXISTS '
                                'control_database_docs CASCADE'
                            )
                except psycopg.Error:
                    pass
            with control.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT pg_terminate_backend(pid)
                    FROM pg_stat_activity
                    WHERE datname = %s
                      AND pid <> pg_backend_pid()
                    """,
                    (second_database,),
                )
                cursor.execute(
                    f'DROP DATABASE IF EXISTS {second_database}'
                )
                cursor.execute(
                    f'ALTER DATABASE {primary_database} RENAME TO postgres'
                )


def run_maintenance_lock_contention_probe(
    socket_dir: Path,
    port: int,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    with (
        psycopg.connect(dsn, autocommit=False) as lock_conn,
        psycopg.connect(dsn, autocommit=True) as worker_conn,
    ):
        acquired = False
        for _ in range(50):
            with lock_conn.cursor() as lock_cur:
                lock_cur.execute(
                    """
                    SELECT ii42_index_try_maintenance_lock(
                        'docs_body_idx'::regclass
                    )
                    """,
                )
                acquired = lock_cur.fetchone()[0] is True
            if acquired:
                break
            lock_conn.rollback()
            time.sleep(0.1)
        if not acquired:
            raise AssertionError('failed to acquire maintenance lock')

        try:
            with worker_conn.cursor() as worker_cur:
                worker_cur.execute(
                    """
                    SELECT ii42_index_status('docs_body_idx'::regclass)
                    """,
                )
                before_status = worker_cur.fetchone()[0]
                worker_cur.execute(
                    """
                    INSERT INTO docs (id, body)
                    VALUES ('doc-d', 'lock protected semantic lifecycle')
                    """,
                )
                worker_cur.execute(
                    """
                    SELECT ii42_index_try_maintain(
                        'docs_body_idx'::regclass
                    )
                    """,
                )
                busy_result = str(worker_cur.fetchone()[0])
                worker_cur.execute(
                    """
                    SELECT ii42_index_status('docs_body_idx'::regclass)
                    """,
                )
                pending_status = worker_cur.fetchone()[0]

            if 'reason=lock_busy' not in busy_result:
                raise AssertionError(
                    f'maintenance lock did not block worker: {busy_result}',
                )
            if pending_status['generation']['generation_id'] != (
                before_status['generation']['generation_id']
            ):
                raise AssertionError(
                    'blocked maintenance published a partial generation',
                )
            if int(pending_status['generation']['posting']['record_count']) != 3:
                raise AssertionError(
                    f'blocked unified generation changed: {pending_status}',
                )
            if int(pending_status['details']['pending_writes']) < 1:
                raise AssertionError(
                    f'insert did not enter unified lifecycle debt: {pending_status}',
                )
        finally:
            with lock_conn.cursor() as lock_cur:
                lock_cur.execute(
                    """
                    SELECT ii42_index_maintenance_unlock(
                        'docs_body_idx'::regclass
                    )
                    """,
                )
            lock_conn.commit()

        with worker_conn.cursor() as worker_cur:
            maintenance_results = []
            converged_status = pending_status
            for _ in range(4):
                worker_cur.execute(
                    """
                    SELECT ii42_index_maintain('docs_body_idx'::regclass)
                    """,
                )
                maintenance_results.append(str(worker_cur.fetchone()[0]))
                worker_cur.execute(
                    """
                    SELECT ii42_index_status('docs_body_idx'::regclass)
                    """,
                )
                converged_status = worker_cur.fetchone()[0]
                if (
                    converged_status['generation']['generation_id']
                    != before_status['generation']['generation_id']
                    and int(
                        converged_status['details']['delta_records']
                    ) == 0
                ):
                    break
            worker_cur.execute(
                """
                SELECT source.id
                FROM ii42_search(
                    'docs_body_idx'::regclass,
                    'lock protected semantic lifecycle',
                    4
                ) AS hit
                JOIN docs AS source ON source.ctid = hit.ctid
                """,
            )
            result_ids = {str(row[0]) for row in worker_cur.fetchall()}

        generation = converged_status['generation']
        if generation['generation_id'] == before_status['generation'][
            'generation_id'
        ]:
            raise AssertionError(
                'maintenance did not publish a generation: '
                f'results={maintenance_results}, '
                f'status={converged_status}'
            )
        if not generation['atomic'] or not generation['valid']:
            raise AssertionError(
                f'converged generation is not atomic: {converged_status}',
            )
        if int(generation['posting']['record_count']) != 4:
            raise AssertionError(
                f'semantic section did not converge: {converged_status}',
            )
        if 'doc-d' not in result_ids:
            raise AssertionError(
                f'converged document is not queryable: {result_ids}',
            )


def run_semantic_generation_reuse_probe(
    socket_dir: Path,
    port: int,
) -> None:
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    with (
        psycopg.connect(dsn, autocommit=True) as lock_conn,
        psycopg.connect(dsn, autocommit=True) as worker_conn,
    ):
        def encoded_texts() -> int:
            with worker_conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT (
                        ii42_runtime_service_status()->>'encoded_texts'
                    )::int8
                    """
                )
                return int(cursor.fetchone()[0])

        def maintain_until_compacted(
            index_name: str,
            results_out: list[str] | None = None,
        ) -> dict[str, object]:
            deadline = time.monotonic() + 10.0
            results: list[str] = []
            last_status: dict[str, object] = {}

            while time.monotonic() < deadline:
                with worker_conn.cursor() as cursor:
                    cursor.execute(
                        'SELECT ii42_index_maintain(%s::regclass)',
                        (index_name,),
                    )
                    results.append(str(cursor.fetchone()[0]))
                    if results_out is not None:
                        results_out.append(results[-1])
                    cursor.execute(
                        'SELECT ii42_index_status(%s::regclass)',
                        (index_name,),
                    )
                    last_status = dict(cursor.fetchone()[0])
                details = dict(last_status.get('details', {}))
                if (
                    int(details.get('delta_records', -1)) == 0
                    and int(details.get('pending_writes', -1)) == 0
                    and int(details.get('pending_deletes', -1)) == 0
                ):
                    return last_status
                time.sleep(0.05)
            raise AssertionError(
                f'index maintenance did not converge: index={index_name}, '
                f'results={results}, status={last_status}'
            )

        before_initial_build = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE semantic_reuse_docs (
                    id integer PRIMARY KEY,
                    body text NOT NULL
                )
                """
            )
            cursor.execute(
                """
                INSERT INTO semantic_reuse_docs
                SELECT value, 'semantic reuse base ' || value
                FROM pg_catalog.generate_series(1, 8) AS value
                """
            )
            cursor.execute(
                """
                CREATE INDEX semantic_reuse_docs_idx
                ON semantic_reuse_docs USING ii42 (body)
                WITH (
                    sae = true,
                    consistency = eventual,
                    auto_rebuild_threshold = 1
                )
                """
            )
        after_initial_build = encoded_texts()
        if after_initial_build - before_initial_build != 8:
            raise AssertionError(
                'initial SAE build did not encode each source document once: '
                f'before={before_initial_build}, '
                f'after={after_initial_build}'
            )

        def acquire_lock(
            index_name: str = 'semantic_reuse_docs_idx',
        ) -> None:
            for _ in range(50):
                with lock_conn.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT ii42_index_try_maintenance_lock(%s::regclass)
                        """,
                        (index_name,),
                    )
                    if cursor.fetchone()[0] is True:
                        return
                time.sleep(0.05)
            raise AssertionError(
                f'failed to lock semantic reuse index {index_name}'
            )

        def release_lock(
            index_name: str = 'semantic_reuse_docs_idx',
        ) -> None:
            with lock_conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT ii42_index_maintenance_unlock(%s::regclass)
                    """,
                    (index_name,),
                )

        def status_and_pages() -> tuple[dict[str, object], int]:
            with worker_conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        ii42_index_status(
                            'semantic_reuse_docs_idx'::regclass
                        ),
                        pages
                    FROM ii42_index_details(
                        'semantic_reuse_docs_idx'::regclass
                    )
                    """
                )
                row = cursor.fetchone()
            return row[0], int(row[1])

        def search_ids(query: str) -> set[int]:
            with worker_conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT docs.id
                    FROM ii42_search(
                        'semantic_reuse_docs_idx'::regclass,
                        %s,
                        100
                    ) AS hit
                    JOIN semantic_reuse_docs AS docs
                      ON docs.ctid = hit.ctid
                    """,
                    (query,),
                )
                return {int(row[0]) for row in cursor.fetchall()}

        initial_status, _ = status_and_pages()
        previous_generation = initial_status['generation']['generation_id']
        saw_reuse = False
        saw_truncate = False

        for cycle in range(1, 5):
            acquire_lock()
            try:
                before_insert = encoded_texts()
                with worker_conn.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO semantic_reuse_docs (id, body)
                        VALUES (%s, %s)
                        """,
                        (
                            8 + cycle,
                            f'semantic reuse committed cycle {cycle}',
                        ),
                    )
                    cursor.execute(
                        """
                        SELECT ii42_index_try_maintain(
                            'semantic_reuse_docs_idx'::regclass
                        )
                        """
                    )
                    busy_result = str(cursor.fetchone()[0])
                after_insert = encoded_texts()
                if after_insert != before_insert:
                    raise AssertionError(
                        'eventual SAE insert performed foreground inference: '
                        f'before={before_insert}, '
                        f'after={after_insert}'
                    )
                pending_status, _ = status_and_pages()
                if 'reason=lock_busy' not in busy_result:
                    raise AssertionError(
                        'semantic reuse maintenance ignored its lock: '
                        f'{busy_result}'
                    )
                pending_generation = pending_status['generation']
                pending_delta = pending_generation.get('delta')
                expected_doc_id = 8 + cycle
                pending_result_ids = search_ids(
                    f'semantic reuse committed cycle {cycle}'
                )
                if (
                    pending_generation['generation_id'] != previous_generation
                    or not pending_generation['atomic']
                    or not pending_generation['valid']
                    or int(pending_status['details']['pending_writes']) < 1
                    or int(pending_status['details']['delta_records']) != 1
                    or int(pending_status['details']['delta_bytes']) <= 0
                    or not isinstance(pending_delta, dict)
                    or int(pending_delta.get('records', -1)) != 1
                    or int(pending_delta.get('bytes', 0)) <= 0
                    or int(
                        pending_delta['semantic_completion']['pending']
                    ) != 1
                    or bool(
                        pending_delta['semantic_completion']['converged']
                    )
                    or pending_generation['posting']['role']
                    != 'unified_posting'
                    or expected_doc_id not in pending_result_ids
                ):
                    raise AssertionError(
                        'pending SAE mutation did not expose one unified '
                        f'delta: status={pending_status}, '
                        f'results={pending_result_ids}'
                    )
            finally:
                release_lock()

            before_completion = encoded_texts()
            with worker_conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT ii42_index_try_maintain(
                        'semantic_reuse_docs_idx'::regclass
                    )
                    """
                )
                completion_result = str(cursor.fetchone()[0])
            after_completion = encoded_texts()
            compaction_results: list[str] = []
            converged_status = maintain_until_compacted(
                'semantic_reuse_docs_idx',
                compaction_results,
            )
            after_compaction = encoded_texts()
            _, relation_pages = status_and_pages()
            generation = converged_status['generation']
            active_pages = (
                int(generation['primary']['pages'])
                + int(generation['posting']['pages'])
            )
            page_budget = max(active_pages * 3 + 16, 32)
            expected_docs = 8 + cycle
            maintenance_results = [
                completion_result,
                *compaction_results,
            ]
            maintenance_summary = ' '.join(maintenance_results)
            if (
                'reason=semantic_completed' not in completion_result
                or after_completion - before_completion != 1
                or 'maintained=true' not in maintenance_summary
                or 'builder=incremental_unified'
                not in maintenance_summary
                or after_compaction != after_completion
                or not generation['atomic']
                or not generation['valid']
                or generation['generation_id'] == previous_generation
                or int(generation['docs']) != expected_docs
                or int(generation['posting']['record_count']) != expected_docs
                or relation_pages > page_budget
            ):
                raise AssertionError(
                    'unified generation did not converge within its storage '
                    f'bound: results={maintenance_results}, '
                    f'status={converged_status}, pages={relation_pages}, '
                    f'budget={page_budget}, '
                    f'encoded_before={before_completion}, '
                    f'encoded_after_completion={after_completion}, '
                    f'encoded_after_compaction={after_compaction}'
                )
            saw_reuse = (
                saw_reuse
                or 'segment_reused=true' in maintenance_summary
            )
            saw_truncate = (
                saw_truncate
                or 'retired_tail_truncated=true' in maintenance_summary
            )
            previous_generation = generation['generation_id']

        if not saw_reuse or not saw_truncate:
            raise AssertionError(
                'unified generations did not reuse and truncate retired '
                f'storage: reuse={saw_reuse}, truncate={saw_truncate}'
            )

        acquire_lock()
        try:
            before_update = encoded_texts()
            with worker_conn.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE semantic_reuse_docs
                    SET body = 'semantic reuse updated boundary document'
                    WHERE id = 2
                    """
                )
            after_update = encoded_texts()
            pending_update_status, _ = status_and_pages()
            update_result_ids = search_ids(
                'semantic reuse updated boundary document'
            )
            if (
                after_update != before_update
                or int(
                    pending_update_status['details']['pending_writes']
                ) < 1
                or int(
                    pending_update_status['details']['delta_records']
                ) != 1
                or int(
                    pending_update_status['generation']['delta'][
                        'semantic_completion'
                    ]['pending']
                ) != 1
                or 2 not in update_result_ids
            ):
                raise AssertionError(
                    'eventual SAE update did not expose one lexical pending '
                    'record without foreground inference: '
                    f'before={before_update}, after={after_update}, '
                    f'status={pending_update_status}, '
                    f'results={update_result_ids}'
                )
        finally:
            release_lock()

        before_update_completion = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT ii42_index_maintain(
                    'semantic_reuse_docs_idx'::regclass
                )
                """
            )
            update_completion_result = str(cursor.fetchone()[0])
        after_update_completion = encoded_texts()
        update_compaction_results: list[str] = []
        updated_status = maintain_until_compacted(
            'semantic_reuse_docs_idx',
            update_compaction_results,
        )
        after_update_compaction = encoded_texts()
        update_maintenance_results = [
            update_completion_result,
            *update_compaction_results,
        ]
        update_maintenance_summary = ' '.join(update_maintenance_results)
        if (
            'reason=semantic_completed' not in update_completion_result
            or after_update_completion - before_update_completion != 1
            or 'builder=incremental_unified'
            not in update_maintenance_summary
            or after_update_compaction != after_update_completion
            # The pre-VACUUM generation retains both UPDATE TIDs so an older
            # snapshot can still resolve the prior tuple version.
            or int(updated_status['generation']['docs']) != 13
            or int(
                updated_status['generation']['posting']['record_count']
            ) != 13
            or int(updated_status['details']['delta_records']) != 0
        ):
            raise AssertionError(
                'eventual SAE update did not complete exactly once before '
                'compaction: '
                f'results={update_maintenance_results}, '
                f'status={updated_status}, '
                f'encoded_before={before_update_completion}, '
                f'encoded_after_completion={after_update_completion}, '
                f'encoded_after_compaction={after_update_compaction}'
            )

        before_delete = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute('DELETE FROM semantic_reuse_docs WHERE id = 1')
        after_delete = encoded_texts()
        if after_delete != before_delete:
            raise AssertionError(
                'SAE delete unexpectedly invoked document inference: '
                f'before={before_delete}, after={after_delete}'
            )

        acquire_lock()
        try:
            with worker_conn.cursor() as cursor:
                cursor.execute('VACUUM semantic_reuse_docs')
            pending_delete_status, _ = status_and_pages()
            pending_delete_generation = pending_delete_status['generation']
            pending_delete_delta = pending_delete_generation.get('delta')
            deleted_result_ids = search_ids('semantic reuse base 1')
            pending_delete_records = int(
                pending_delete_status['details']['delta_records']
            )
            pending_delete_bytes = int(
                pending_delete_status['details']['delta_bytes']
            )
            if (
                int(
                    pending_delete_status['details']['pending_deletes']
                ) < 1
                or pending_delete_records < 1
                or pending_delete_bytes < 1
                or not isinstance(pending_delete_delta, dict)
                or int(pending_delete_delta.get('records', -1))
                != pending_delete_records
                or int(pending_delete_delta.get('bytes', -1))
                != pending_delete_bytes
                or 1 in deleted_result_ids
            ):
                raise AssertionError(
                    'SAE delete/vacuum did not expose the relation-owned '
                    f'tombstone delta: status={pending_delete_status}, '
                    f'results={deleted_result_ids}, '
                    f'encoded_before={before_delete}, '
                    f'encoded_after={after_delete}'
                )
        finally:
            release_lock()

        before_delete_maintain = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT ii42_index_try_maintain(
                    'semantic_reuse_docs_idx'::regclass
                )
                """
            )
            delete_maintain_result = str(cursor.fetchone()[0])
        after_delete_maintain = encoded_texts()
        final_status, final_pages = status_and_pages()
        final_generation = final_status['generation']
        final_active_pages = (
            int(final_generation['primary']['pages'])
            + int(final_generation['posting']['pages'])
        )
        if (
            'maintained=true' not in delete_maintain_result
            or 'builder=incremental_unified'
            not in delete_maintain_result
            or after_delete_maintain != before_delete_maintain
            or int(final_generation['docs']) != 11
            or int(final_generation['posting']['record_count']) != 11
            or int(final_status['details']['pending_deletes']) != 0
            or int(final_status['details']['delta_records']) != 0
            or int(final_status['details']['delta_bytes']) != 0
            or final_pages > max(final_active_pages * 3 + 16, 32)
        ):
            raise AssertionError(
                'SAE delete/vacuum did not converge atomically: '
                f'result={delete_maintain_result}, status={final_status}, '
                f'pages={final_pages}, '
                f'encoded_before={before_delete_maintain}, '
                f'encoded_after={after_delete_maintain}'
            )

        before_reindex = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute('REINDEX INDEX semantic_reuse_docs_idx')
        after_reindex = encoded_texts()
        if after_reindex - before_reindex != 11:
            raise AssertionError(
                'explicit SAE REINDEX did not globally re-encode the live '
                f'corpus: before={before_reindex}, after={after_reindex}'
            )

        with worker_conn.cursor() as cursor:
            cursor.execute('DROP TABLE semantic_reuse_docs')

        before_realtime_build = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE semantic_realtime_reuse_docs (
                    id integer PRIMARY KEY,
                    body text NOT NULL
                )
                """
            )
            cursor.execute(
                """
                INSERT INTO semantic_realtime_reuse_docs
                SELECT value, 'semantic realtime base ' || value
                FROM pg_catalog.generate_series(1, 4) AS value
                """
            )
            cursor.execute(
                """
                CREATE INDEX semantic_realtime_reuse_docs_idx
                ON semantic_realtime_reuse_docs USING ii42 (body)
                WITH (sae = true, consistency = realtime)
                """
            )
        after_realtime_build = encoded_texts()
        if after_realtime_build - before_realtime_build != 4:
            raise AssertionError(
                'initial realtime SAE build did not encode four documents: '
                f'before={before_realtime_build}, '
                f'after={after_realtime_build}'
            )
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT ii42_index_status(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            realtime_base_status = cursor.fetchone()[0]
        realtime_base_generation = realtime_base_status['generation'][
            'generation_id'
        ]

        acquire_lock('semantic_realtime_reuse_docs_idx')
        before_realtime_insert = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO semantic_realtime_reuse_docs (id, body)
                VALUES (5, 'semantic realtime inserted document')
                """
            )
        after_realtime_insert = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT ii42_index_status(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            realtime_insert_status = cursor.fetchone()[0]
        if (
            after_realtime_insert - before_realtime_insert != 1
            or realtime_insert_status['generation']['generation_id']
            != realtime_base_generation
            or int(realtime_insert_status['generation']['docs']) != 4
            or int(realtime_insert_status['details']['delta_records']) != 1
            or int(realtime_insert_status['details']['pending_writes']) != 1
        ):
            raise AssertionError(
                'realtime insert did not expose one encoded delta: '
                f'before={before_realtime_insert}, '
                f'after={after_realtime_insert}, '
                f'status={realtime_insert_status}'
            )

        before_realtime_update = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE semantic_realtime_reuse_docs
                SET body = 'semantic realtime updated document'
                WHERE id = 2
                """
            )
        after_realtime_update = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT ii42_index_status(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            realtime_update_status = cursor.fetchone()[0]
        if (
            after_realtime_update - before_realtime_update != 1
            or realtime_update_status['generation']['generation_id']
            != realtime_base_generation
            or int(realtime_update_status['generation']['docs']) != 4
            or int(realtime_update_status['details']['delta_records']) != 2
            or int(realtime_update_status['details']['pending_writes']) != 2
        ):
            raise AssertionError(
                'realtime update did not append one encoded delta: '
                f'before={before_realtime_update}, '
                f'after={after_realtime_update}, '
                f'status={realtime_update_status}'
            )
        release_lock('semantic_realtime_reuse_docs_idx')

        before_realtime_compact = encoded_texts()
        realtime_compacted_status = maintain_until_compacted(
            'semantic_realtime_reuse_docs_idx'
        )
        after_realtime_compact = encoded_texts()
        if (
            after_realtime_compact != before_realtime_compact
            or realtime_compacted_status['generation']['generation_id']
            == realtime_base_generation
            # UPDATE compaction retains both tuple versions until VACUUM.
            or int(realtime_compacted_status['generation']['docs']) != 6
            or int(
                realtime_compacted_status['details']['delta_records']
            ) != 0
            or int(
                realtime_compacted_status['details']['pending_writes']
            ) != 0
        ):
            raise AssertionError(
                'realtime write deltas did not compact without inference: '
                f'before={before_realtime_compact}, '
                f'after={after_realtime_compact}, '
                f'status={realtime_compacted_status}'
            )
        realtime_live_generation = realtime_compacted_status['generation'][
            'generation_id'
        ]

        acquire_lock('semantic_realtime_reuse_docs_idx')
        before_realtime_delete = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                'DELETE FROM semantic_realtime_reuse_docs WHERE id = 1'
            )
            cursor.execute('VACUUM semantic_realtime_reuse_docs')
            cursor.execute(
                """
                SELECT ii42_index_status(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            realtime_delete_status = cursor.fetchone()[0]
        after_realtime_delete = encoded_texts()
        if (
            after_realtime_delete != before_realtime_delete
            or realtime_delete_status['generation']['generation_id']
            != realtime_live_generation
            or int(realtime_delete_status['generation']['docs']) != 6
            or int(realtime_delete_status['details']['delta_records']) < 1
            or int(realtime_delete_status['details']['pending_deletes']) < 1
        ):
            raise AssertionError(
                'realtime delete/vacuum did not expose a tombstone delta: '
                f'before={before_realtime_delete}, '
                f'after={after_realtime_delete}, '
                f'status={realtime_delete_status}'
            )
        release_lock('semantic_realtime_reuse_docs_idx')

        before_delete_compaction = encoded_texts()
        delete_compaction_status = maintain_until_compacted(
            'semantic_realtime_reuse_docs_idx'
        )
        after_delete_compaction = encoded_texts()
        if (
            after_delete_compaction != before_delete_compaction
            or int(delete_compaction_status['generation']['docs']) != 4
            or int(delete_compaction_status['details']['delta_records']) != 0
            or int(
                delete_compaction_status['details']['pending_deletes']
            ) != 0
        ):
            raise AssertionError(
                'realtime tombstone did not compact without inference: '
                f'before={before_delete_compaction}, '
                f'after={after_delete_compaction}, '
                f'status={delete_compaction_status}'
            )

        acquire_lock('semantic_realtime_reuse_docs_idx')
        before_empty_compaction = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute('DELETE FROM semantic_realtime_reuse_docs')
            cursor.execute('VACUUM semantic_realtime_reuse_docs')
            cursor.execute(
                """
                SELECT ii42_index_status(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            pending_empty_status = cursor.fetchone()[0]
        after_empty_compaction = encoded_texts()
        if (
            after_empty_compaction != before_empty_compaction
            or int(pending_empty_status['generation']['docs']) != 4
            or int(pending_empty_status['details']['delta_records']) < 4
            or int(pending_empty_status['details']['pending_deletes']) < 4
        ):
            raise AssertionError(
                'realtime delete-all did not expose tombstone deltas: '
                f'before={before_empty_compaction}, '
                f'after={after_empty_compaction}, '
                f'status={pending_empty_status}'
            )
        release_lock('semantic_realtime_reuse_docs_idx')

        before_empty_maintain = encoded_texts()
        empty_compaction_status = maintain_until_compacted(
            'semantic_realtime_reuse_docs_idx'
        )
        after_empty_maintain = encoded_texts()
        if (
            after_empty_maintain != before_empty_maintain
            or int(empty_compaction_status['generation']['docs']) != 0
            or int(empty_compaction_status['details']['delta_records']) != 0
            or int(empty_compaction_status['details']['pending_deletes']) != 0
        ):
            raise AssertionError(
                'realtime empty generation did not compact without inference: '
                f'before={before_empty_maintain}, '
                f'after={after_empty_maintain}, '
                f'status={empty_compaction_status}'
            )
        empty_generation = empty_compaction_status['generation'][
            'generation_id'
        ]

        before_empty_reinsert = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO semantic_realtime_reuse_docs (id, body)
                VALUES (6, 'semantic realtime after empty compaction')
                """
            )
            cursor.execute(
                """
                SELECT ii42_index_status(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            empty_reinsert_status = cursor.fetchone()[0]
        after_empty_reinsert = encoded_texts()
        if (
            after_empty_reinsert - before_empty_reinsert != 1
            or empty_reinsert_status['generation']['generation_id']
            != empty_generation
            or int(empty_reinsert_status['generation']['docs']) != 0
            or int(empty_reinsert_status['details']['delta_records']) != 1
            or int(empty_reinsert_status['details']['pending_writes']) != 1
        ):
            raise AssertionError(
                'realtime insert after empty compaction was not a delta: '
                f'before={before_empty_reinsert}, '
                f'after={after_empty_reinsert}, '
                f'status={empty_reinsert_status}'
            )

        before_reinsert_compact = encoded_texts()
        reinsert_compacted_status = maintain_until_compacted(
            'semantic_realtime_reuse_docs_idx'
        )
        after_reinsert_compact = encoded_texts()
        if (
            after_reinsert_compact != before_reinsert_compact
            or int(reinsert_compacted_status['generation']['docs']) != 1
            or int(
                reinsert_compacted_status['details']['delta_records']
            ) != 0
            or int(
                reinsert_compacted_status['details']['pending_writes']
            ) != 0
        ):
            raise AssertionError(
                'realtime reinsert did not compact without inference: '
                f'before={before_reinsert_compact}, '
                f'after={after_reinsert_compact}, '
                f'status={reinsert_compacted_status}'
            )

        with worker_conn.cursor() as cursor:
            cursor.execute('DROP TABLE semantic_realtime_reuse_docs')


def run_app_role_product_query(
    psql_bin: Path,
    socket_dir: Path,
    port: int,
) -> None:
    output = psql(
        psql_bin,
        socket_dir,
        port,
        """
        SET ROLE ii42_app_user;
        SELECT count(*)
        FROM ii42_search(
            'docs_body_idx'::regclass,
            'alpha semantic optimization ordinary app role query',
            3
        );
        SELECT
            ii42_index_status('docs_body_idx'::regclass)->>'query_ready',
            ii42_index_status('docs_body_idx'::regclass)
                #>>'{generation,atomic}';
        RESET ROLE;
        """,
    ).splitlines()

    if not output or output[0] != '3':
        raise AssertionError(f'app role product query mismatch: {output}')
    if len(output) < 2 or output[1] != 'true|true':
        raise AssertionError(f'app role lifecycle status mismatch: {output}')


def main() -> None:
    args = parse_args()
    if (args.extension_libdir is None) != (
        args.extension_control_dir is None
    ):
        raise ValueError(
            '--extension-libdir and --extension-control-dir must be '
            'provided together'
        )
    if args.extension_libdir is not None:
        args.extension_libdir = args.extension_libdir.resolve()
    if args.extension_control_dir is not None:
        args.extension_control_dir = extension_control_root(
            args.extension_control_dir
        )
    pg_bin = Path(args.pg_bin)
    initdb = pg_bin / 'initdb'
    pg_ctl = pg_bin / 'pg_ctl'
    psql_bin = pg_bin / 'psql'

    with tempfile.TemporaryDirectory(prefix='ii42_runtime_service_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        port = 55432
        socket_dir.mkdir()
        model_path = args.model_path.expanduser().resolve()
        if not (model_path / 'manifest.json').is_file():
            raise FileNotFoundError(
                f'model manifest was not found: {model_path}'
            )
        escaped_model_path = str(model_path).replace("'", "''")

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
                control_dir = str(
                    args.extension_control_dir
                ).replace("'", "''")
                f.write(
                    "extension_control_path = '"
                    f'{control_dir}:$system'
                    "'\n"
                )
            f.write("ii42.shared_generation_cache_size = '64MB'\n")
            f.write(f"ii42.sae_model_path = '{escaped_model_path}'\n")
            f.write("ii42.control_database = 'template1'\n")
            f.write(
                f'ii42.runtime_worker_count = {args.worker_count}\n'
            )
            f.write("listen_addresses = ''\n")
            f.write('max_worker_processes = 16\n')
            f.write("ii42.maintenance_timer_interval_ms = '1000ms'\n")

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
            try:
                run_database_lifecycle_probe(
                    socket_dir,
                    port,
                    args.worker_count,
                )
                psql(
                    psql_bin,
                    socket_dir,
                    port,
                    runtime_service_sql(model_path, args.worker_count),
                )
                run_batch_request_validation_probe(
                    socket_dir,
                    port,
                    model_path,
                )
                run_semantic_product_contract_probe(socket_dir, port)
                run_low_work_mem_semantic_rebuild_probe(socket_dir, port)
                run_maintenance_lock_contention_probe(socket_dir, port)
                run_semantic_generation_reuse_probe(socket_dir, port)
                run_concurrent_runtime_queries(socket_dir, port)
                run_parallel_worker_probe(
                    socket_dir,
                    port,
                    model_path,
                    args.worker_count,
                )
                run_model_affinity_probe(
                    socket_dir,
                    port,
                    model_path,
                    root,
                )
                run_same_path_checkout_reload_probe(
                    socket_dir,
                    port,
                    model_path,
                    root,
                )
                run_mixed_query_document_probe(
                    socket_dir,
                    port,
                    model_path,
                    args.worker_count,
                )
                if args.worker_count == 2:
                    run_completed_response_reservation_probe(
                        socket_dir,
                        port,
                        model_path,
                    )
                if args.worker_count >= 3:
                    run_single_build_pipeline_probe(
                        socket_dir,
                        port,
                        model_path,
                    )
                run_runtime_owner_cancellation_probe(
                    socket_dir,
                    port,
                    model_path,
                )
                run_app_role_product_query(psql_bin, socket_dir, port)
                run_control_database_independence_probe(
                    socket_dir,
                    port,
                    model_path,
                )
                log_text = log_path.read_text(encoding='utf-8')
                if "you don't own a lock of type ExclusiveLock" in log_text:
                    raise AssertionError(
                        'mutation lifecycle released an unowned advisory lock'
                    )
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

    print('Runtime service temp PostgreSQL smoke passed')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psycopg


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


def runtime_service_sql(model_path: Path) -> str:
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
    BEGIN
        service_status := ii42_runtime_service_status();
        IF (service_status->>'shared_memory_available')::boolean
                IS DISTINCT FROM true
            OR (service_status->>'worker_ready')::boolean
                IS DISTINCT FROM true
            OR service_status->>'queue_policy' <> 'fifo_bounded'
            OR service_status->>'queue_timeout_policy' <> 'none'
            OR (service_status->>'queue_capacity')::int <= 0
            OR (service_status->>'response_capacity')::int <> 8
            OR (service_status->>'response_slots_in_use')::int <> 0
            OR (service_status->>'response_slots_ready')::int <> 0
            OR (service_status->>'response_slots_writing')::int <> 0
            OR (service_status->>'document_queue_limit')::int <> 2 THEN
            RAISE EXCEPTION 'runtime service is not ready: %',
                service_status;
        END IF;
        IF NOT (service_status ? 'canceled_requests')
            OR NOT (service_status ? 'orphan_responses')
            OR NOT (service_status ? 'worker_recoveries')
            OR NOT (service_status ? 'runtime_runs')
            OR NOT (service_status ? 'encoded_texts')
            OR NOT (service_status ? 'batch_successes')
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

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(query_once, worker_id)
            for worker_id in range(8)
        ]
        counts = [future.result() for future in futures]

    if counts != [3] * 8:
        raise AssertionError(f'unexpected concurrent row counts: {counts}')

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT ii42_runtime_service_status()')
            status = cur.fetchone()[0]
    if status.get('queue_policy') != 'fifo_bounded':
        raise AssertionError(f'FIFO queue policy missing: {status}')
    if status.get('queue_timeout_policy') != 'none':
        raise AssertionError(f'queue timeout policy changed: {status}')
    if int(status.get('queue_capacity', 0)) <= 0:
        raise AssertionError(f'FIFO queue capacity missing: {status}')
    if int(status.get('response_capacity', 0)) != 8:
        raise AssertionError(f'response slot capacity mismatch: {status}')
    if int(status.get('response_slots_in_use', -1)) != 0:
        raise AssertionError(f'response slots leaked after queries: {status}')
    if int(status.get('response_slots_ready', -1)) != 0:
        raise AssertionError(f'ready response slots were not consumed: {status}')
    if int(status.get('response_slots_writing', -1)) != 0:
        raise AssertionError(f'writing response slots were not released: {status}')
    if int(status.get('document_queue_limit', 0)) != 2:
        raise AssertionError(f'document queue limit missing: {status}')
    for key in ('canceled_requests', 'orphan_responses', 'worker_recoveries'):
        if key not in status:
            raise AssertionError(f'runtime recovery counter missing: {status}')
    if int(status.get('requests', 0)) < 8:
        raise AssertionError(f'concurrent queries did not hit service: {status}')
    if int(status.get('successes', 0)) < 8:
        raise AssertionError(f'concurrent queries did not complete: {status}')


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
                SELECT ii42_index_maintain(
                    'semantic_realtime_docs_idx'::regclass
                )
                """
            )
            cursor.fetchone()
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
                == initial_realtime_generation
                or int(compacted_status['generation']['docs']) != 2
                or int(compacted_status['details']['pending_writes']) != 0
                or int(compacted_status['details']['pending_deletes']) != 0
                or int(compacted_status['details']['delta_records']) != 0
                or int(compacted_status['details']['delta_bytes']) != 0
            ):
                raise AssertionError(
                    'realtime SAE delta did not compact exactly: '
                    f'{compacted_status}'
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


def run_database_lifecycle_probe(socket_dir: Path, port: int) -> None:
    database_name = 'ii42_worker_lifecycle_probe'
    dsn = f'host={socket_dir} port={port} dbname=postgres'
    with psycopg.connect(dsn, autocommit=True) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT count(*)
                FROM pg_catalog.pg_stat_activity
                WHERE datname = 'template1'
                  AND pid <> pg_catalog.pg_backend_pid()
                """
            )
            template_sessions = int(cursor.fetchone()[0])
            if template_sessions != 0:
                raise AssertionError(
                    'ii42 background workers block template1: '
                    f'{template_sessions} sessions'
                )

            cursor.execute(f'CREATE DATABASE {database_name}')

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
            worker_cur.execute(
                """
                SELECT ii42_index_maintain('docs_body_idx'::regclass)
                """,
            )
            worker_cur.fetchone()
            worker_cur.execute(
                """
                SELECT ii42_index_status('docs_body_idx'::regclass)
                """,
            )
            converged_status = worker_cur.fetchone()[0]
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
            raise AssertionError('maintenance did not publish a generation')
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
        psycopg.connect(dsn, autocommit=False) as lock_conn,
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

        def acquire_lock() -> None:
            for _ in range(50):
                with lock_conn.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT ii42_index_try_maintenance_lock(
                            'semantic_reuse_docs_idx'::regclass
                        )
                        """
                    )
                    if cursor.fetchone()[0] is True:
                        return
                lock_conn.rollback()
                time.sleep(0.05)
            raise AssertionError('failed to lock semantic reuse index')

        def release_lock() -> None:
            with lock_conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT ii42_index_maintenance_unlock(
                        'semantic_reuse_docs_idx'::regclass
                    )
                    """
                )
            lock_conn.commit()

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
                if after_insert - before_insert != 1:
                    raise AssertionError(
                        'SAE insert did not encode exactly one changed '
                        f'document: before={before_insert}, '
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

            before_maintain = encoded_texts()
            with worker_conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT ii42_index_try_maintain(
                        'semantic_reuse_docs_idx'::regclass
                    )
                    """
                )
                maintain_result = str(cursor.fetchone()[0])
            after_maintain = encoded_texts()
            converged_status, relation_pages = status_and_pages()
            generation = converged_status['generation']
            active_pages = (
                int(generation['primary']['pages'])
                + int(generation['posting']['pages'])
            )
            page_budget = max(active_pages * 3 + 16, 32)
            expected_docs = 8 + cycle
            if (
                'maintained=true' not in maintain_result
                or 'builder=incremental_unified' not in maintain_result
                or after_maintain != before_maintain
                or not generation['atomic']
                or not generation['valid']
                or generation['generation_id'] == previous_generation
                or int(generation['docs']) != expected_docs
                or int(generation['posting']['record_count']) != expected_docs
                or relation_pages > page_budget
            ):
                raise AssertionError(
                    'unified generation did not converge within its storage '
                    f'bound: result={maintain_result}, '
                    f'status={converged_status}, pages={relation_pages}, '
                    f'budget={page_budget}, '
                    f'encoded_before={before_maintain}, '
                    f'encoded_after={after_maintain}'
                )
            saw_reuse = saw_reuse or 'segment_reused=true' in maintain_result
            saw_truncate = (
                saw_truncate
                or 'retired_tail_truncated=true' in maintain_result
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
                after_update - before_update != 1
                or int(
                    pending_update_status['details']['pending_writes']
                ) < 1
                or int(
                    pending_update_status['details']['delta_records']
                ) != 1
                or 2 not in update_result_ids
            ):
                raise AssertionError(
                    'SAE indexed update did not expose one encoded delta: '
                    f'before={before_update}, after={after_update}, '
                    f'status={pending_update_status}, '
                    f'results={update_result_ids}'
                )
        finally:
            release_lock()

        before_update_maintain = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT ii42_index_maintain(
                    'semantic_reuse_docs_idx'::regclass
                )
                """
            )
            update_maintain_result = str(cursor.fetchone()[0])
        after_update_maintain = encoded_texts()
        updated_status, _ = status_and_pages()
        if (
            'ii42_access_index' not in update_maintain_result
            or after_update_maintain != before_update_maintain
            # The pre-VACUUM generation retains both UPDATE TIDs so an older
            # snapshot can still resolve the prior tuple version.
            or int(updated_status['generation']['docs']) != 13
            or int(
                updated_status['generation']['posting']['record_count']
            ) != 13
            or int(updated_status['details']['delta_records']) != 0
        ):
            raise AssertionError(
                'SAE indexed update did not compact without inference: '
                f'result={update_maintain_result}, '
                f'status={updated_status}, '
                f'encoded_before={before_update_maintain}, '
                f'encoded_after={after_update_maintain}'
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

        before_realtime_compact = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT ii42_index_maintain(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            cursor.fetchone()
            cursor.execute(
                """
                SELECT ii42_index_status(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            realtime_compacted_status = cursor.fetchone()[0]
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

        before_delete_compaction = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT ii42_index_maintain(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            cursor.fetchone()
            cursor.execute(
                """
                SELECT ii42_index_status(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            delete_compaction_status = cursor.fetchone()[0]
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

        before_empty_maintain = encoded_texts()
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT ii42_index_maintain(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            cursor.fetchone()
            cursor.execute(
                """
                SELECT ii42_index_status(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            empty_compaction_status = cursor.fetchone()[0]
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
        with worker_conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT ii42_index_maintain(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            cursor.fetchone()
            cursor.execute(
                """
                SELECT ii42_index_status(
                    'semantic_realtime_reuse_docs_idx'::regclass
                )
                """
            )
            reinsert_compacted_status = cursor.fetchone()[0]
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
            f.write("ii42.shared_generation_cache_size = '64MB'\n")
            f.write(f"ii42.sae_model_path = '{escaped_model_path}'\n")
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
                run_database_lifecycle_probe(socket_dir, port)
                psql(psql_bin, socket_dir, port, runtime_service_sql(model_path))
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
                run_runtime_owner_cancellation_probe(
                    socket_dir,
                    port,
                    model_path,
                )
                run_app_role_product_query(psql_bin, socket_dir, port)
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

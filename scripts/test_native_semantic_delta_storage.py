#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Verify native ii42 semantic delta page storage.'
    )
    parser.add_argument(
        '--bindir',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='PostgreSQL bin directory containing initdb, pg_ctl, and psql.',
    )
    parser.add_argument('--keep', action='store_true')
    return parser.parse_args()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])


def run(
    cmd: list[str],
    *,
    input_sql: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        input=input_sql,
        text=True,
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
    )
    if check and result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        result.check_returncode()
    return result


def psql_cmd(args: argparse.Namespace, pgdata: Path, port: int) -> list[str]:
    return [
        str(Path(args.bindir) / 'psql'),
        '-X',
        '-Atq',
        '-h',
        str(pgdata),
        '-p',
        str(port),
        '-d',
        'postgres',
        '-v',
        'ON_ERROR_STOP=1',
    ]


def psql(args: argparse.Namespace, pgdata: Path, port: int, sql: str) -> str:
    result = run(psql_cmd(args, pgdata, port), input_sql=sql)
    return result.stdout.strip()


def psql_no_check(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    sql: str,
) -> subprocess.CompletedProcess[str]:
    return run(psql_cmd(args, pgdata, port), input_sql=sql, check=False)


def init_cluster(args: argparse.Namespace, pgdata: Path, port: int) -> None:
    bindir = Path(args.bindir)

    run([
        str(bindir / 'initdb'),
        '-D',
        str(pgdata),
        '-A',
        'trust',
        '-U',
        os.environ.get('USER', 'postgres'),
    ])
    with (pgdata / 'postgresql.conf').open('a', encoding='utf-8') as conf:
        conf.write("\nlisten_addresses = ''\n")
        conf.write(f"unix_socket_directories = '{pgdata}'\n")
        conf.write(f'port = {port}\n')
        conf.write("shared_preload_libraries = 'ii42'\n")
        conf.write("ii42.shared_generation_cache_size = '64MB'\n")

    run([
        str(bindir / 'pg_ctl'),
        '-D',
        str(pgdata),
        '-l',
        str(pgdata / 'postgres.log'),
        '-w',
        'start',
    ])


def stop_cluster(
    args: argparse.Namespace,
    pgdata: Path,
    *,
    mode: str = 'fast',
) -> None:
    subprocess.run(
        [
            str(Path(args.bindir) / 'pg_ctl'),
            '-D',
            str(pgdata),
            '-m',
            mode,
            '-w',
            'stop',
        ],
        text=True,
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
    )


def start_cluster(args: argparse.Namespace, pgdata: Path) -> None:
    run([
        str(Path(args.bindir) / 'pg_ctl'),
        '-D',
        str(pgdata),
        '-l',
        str(pgdata / 'postgres.log'),
        '-w',
        'start',
    ])


def crash_restart_cluster(args: argparse.Namespace, pgdata: Path) -> None:
    stop_cluster(args, pgdata, mode='immediate')
    start_cluster(args, pgdata)


def wait_for_global_maintenance_lock(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    proc: subprocess.Popen[str],
) -> None:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stdout, stderr = proc.communicate()
            raise RuntimeError(
                'maintenance lock holder exited early: '
                f'stdout={stdout!r}, stderr={stderr!r}'
            )
        probe = psql(
            args,
            pgdata,
            port,
            '''
            SELECT ii42_index_try_maintenance_lock(
                'docs_ii42_idx'::regclass
            );
            ''',
        )
        if probe == 'f':
            return
        if probe == 't':
            psql(
                args,
                pgdata,
                port,
                '''
                SELECT ii42_index_maintenance_unlock(
                    'docs_ii42_idx'::regclass
                );
                ''',
            )
        time.sleep(0.1)
    raise TimeoutError('maintenance lock holder did not acquire lock')


def start_global_maintenance_lock_holder(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        psql_cmd(args, pgdata, port),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=REPO_ROOT,
    )
    assert proc.stdin is not None
    proc.stdin.write(
        '''
        BEGIN;
        SELECT ii42_index_try_maintenance_lock('docs_ii42_idx'::regclass);
        SELECT pg_sleep(5);
        COMMIT;
        '''
    )
    proc.stdin.close()
    proc.stdin = None
    wait_for_global_maintenance_lock(args, pgdata, port, proc)
    return proc


def stop_global_maintenance_lock_holder(
    proc: subprocess.Popen[str],
) -> tuple[str, str]:
    try:
        return proc.communicate(timeout=8)
    except subprocess.TimeoutExpired:
        proc.terminate()
    try:
        return proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.communicate(timeout=5)


def setup_index(args: argparse.Namespace, pgdata: Path, port: int) -> None:
    psql(
        args,
        pgdata,
        port,
        '''
        CREATE EXTENSION ii42;
        CREATE TABLE docs (
            id int primary key,
            tokens text[] not null
        );
        INSERT INTO docs
        SELECT gs, ARRAY['native', 'semantic', gs::text]
        FROM generate_series(1, 128) gs;
        CREATE INDEX docs_ii42_idx
            ON docs USING ii42 (tokens)
            WITH (consistency = 'eventual');
        ''',
    )


def verify_mutable_dml_lifecycle_matrix(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        CREATE TABLE lifecycle_docs (
            id int primary key,
            tokens text[] not null,
            note text not null default ''
        );
        INSERT INTO lifecycle_docs (id, tokens) VALUES
            (1, ARRAY['lifecycle_alpha', 'base']),
            (2, ARRAY['lifecycle_beta', 'base']);
        CREATE INDEX lifecycle_docs_idx
            ON lifecycle_docs USING ii42 (tokens)
            WITH (
                consistency = 'eventual',
                auto_preload = 0,
                auto_rebuild_threshold = 1000000,
                auto_rebuild_delta_bytes = 0
            );

        DO $$
        DECLARE
            actual int[];
            state jsonb;
        BEGIN
            SELECT COALESCE(array_agg(d.id ORDER BY d.id), '{}'::int[])
            INTO actual
            FROM ii42_query_tokens(
                'lifecycle_docs_idx'::regclass,
                ARRAY['lifecycle_alpha'],
                10,
                NULL
            ) h
            JOIN lifecycle_docs d ON d.ctid = h.ctid
            WHERE h.score > 0.0;
            IF actual IS DISTINCT FROM ARRAY[1]::int[] THEN
                RAISE EXCEPTION
                    'lifecycle base query mismatch: %',
                    actual;
            END IF;
        END;
        $$;

        INSERT INTO lifecycle_docs (id, tokens, note)
        VALUES (3, ARRAY['lifecycle_gamma', 'delta'], 'inserted');

        DO $$
        DECLARE
            state jsonb;
        BEGIN
            /*
             * In eventual mode a fresh row may remain freshness debt until the
             * maintenance path folds the delta. The hard contract is that the
             * debt is visible and wakes maintenance, not that this unpreloaded
             * base-only query must see the row immediately.
             */
            SELECT ii42_generation_cache_state_json(
                'lifecycle_docs_idx'::regclass
            )
            INTO state;
            IF (state #>> '{index,pending_writes}')::int8 < 1
                OR (state #>> '{index,delta_records}')::int8 < 1 THEN
                RAISE EXCEPTION
                    'lifecycle insert debt was not recorded: %',
                    state;
            END IF;
        END;
        $$;

        SELECT ii42_index_maintain('lifecycle_docs_idx'::regclass);

        DO $$
        DECLARE
            actual int[];
            state jsonb;
        BEGIN
            SELECT COALESCE(array_agg(d.id ORDER BY d.id), '{}'::int[])
            INTO actual
            FROM ii42_query_tokens(
                'lifecycle_docs_idx'::regclass,
                ARRAY['lifecycle_gamma'],
                10,
                NULL
            ) h
            JOIN lifecycle_docs d ON d.ctid = h.ctid
            WHERE h.score > 0.0;
            IF actual IS DISTINCT FROM ARRAY[3]::int[] THEN
                RAISE EXCEPTION
                    'lifecycle maintained insert query mismatch: %',
                    actual;
            END IF;
        END;
        $$;

        UPDATE lifecycle_docs
        SET note = 'non-indexed update'
        WHERE id = 3;

        DO $$
        DECLARE
            actual int[];
            state jsonb;
        BEGIN
            SELECT COALESCE(array_agg(d.id ORDER BY d.id), '{}'::int[])
            INTO actual
            FROM ii42_query_tokens(
                'lifecycle_docs_idx'::regclass,
                ARRAY['lifecycle_gamma'],
                10,
                NULL
            ) h
            JOIN lifecycle_docs d ON d.ctid = h.ctid
            WHERE h.score > 0.0;
            IF actual IS DISTINCT FROM ARRAY[3]::int[] THEN
                RAISE EXCEPTION
                    'lifecycle non-indexed HOT update visibility mismatch: %',
                    actual;
            END IF;

            SELECT ii42_generation_cache_state_json(
                'lifecycle_docs_idx'::regclass
            )
            INTO state;
            IF (state #>> '{index,pending_writes}')::int8 <> 0
                OR (state #>> '{index,delta_records}')::int8 <> 0 THEN
                RAISE EXCEPTION
                    'lifecycle non-indexed HOT update created index debt: %',
                    state;
            END IF;
        END;
        $$;

        UPDATE lifecycle_docs
        SET tokens = ARRAY['lifecycle_alpha_replaced', 'delta']
        WHERE id = 1;

        DO $$
        DECLARE
            state jsonb;
        BEGIN
            SELECT ii42_generation_cache_state_json(
                'lifecycle_docs_idx'::regclass
            )
            INTO state;
            IF (state #>> '{index,pending_writes}')::int8 < 1
                OR (state #>> '{index,delta_records}')::int8 < 1 THEN
                RAISE EXCEPTION
                    'lifecycle indexed update debt was not recorded: %',
                    state;
            END IF;
        END;
        $$;

        SELECT ii42_index_maintain('lifecycle_docs_idx'::regclass);

        DO $$
        DECLARE
            actual int[];
        BEGIN
            SELECT COALESCE(array_agg(d.id ORDER BY d.id), '{}'::int[])
            INTO actual
            FROM ii42_query_tokens(
                'lifecycle_docs_idx'::regclass,
                ARRAY['lifecycle_alpha_replaced'],
                10,
                NULL
            ) h
            JOIN lifecycle_docs d ON d.ctid = h.ctid
            WHERE h.score > 0.0;
            IF actual IS DISTINCT FROM ARRAY[1]::int[] THEN
                RAISE EXCEPTION
                    'lifecycle indexed update new token mismatch: %',
                    actual;
            END IF;

            SELECT COALESCE(array_agg(d.id ORDER BY d.id), '{}'::int[])
            INTO actual
            FROM ii42_query_tokens(
                'lifecycle_docs_idx'::regclass,
                ARRAY['lifecycle_alpha'],
                10,
                NULL
            ) h
            JOIN lifecycle_docs d ON d.ctid = h.ctid
            WHERE h.score > 0.0;
            IF actual <> '{}'::int[] THEN
                RAISE EXCEPTION
                    'lifecycle indexed update leaked old token: %',
                    actual;
            END IF;
        END;
        $$;

        DELETE FROM lifecycle_docs WHERE id = 2;

        DO $$
        DECLARE
            actual int[];
        BEGIN
            SELECT COALESCE(array_agg(d.id ORDER BY d.id), '{}'::int[])
            INTO actual
            FROM ii42_query_tokens(
                'lifecycle_docs_idx'::regclass,
                ARRAY['lifecycle_beta'],
                10,
                NULL
            ) h
            JOIN lifecycle_docs d ON d.ctid = h.ctid
            WHERE h.score > 0.0;
            IF actual <> '{}'::int[] THEN
                RAISE EXCEPTION
                    'lifecycle delete leaked before vacuum: %',
                    actual;
            END IF;
        END;
        $$;

        VACUUM lifecycle_docs;

        DO $$
        DECLARE
            actual int[];
            state jsonb;
            maintain_result text;
        BEGIN
            SELECT COALESCE(array_agg(d.id ORDER BY d.id), '{}'::int[])
            INTO actual
            FROM ii42_query_tokens(
                'lifecycle_docs_idx'::regclass,
                ARRAY['lifecycle_beta'],
                10,
                NULL
            ) h
            JOIN lifecycle_docs d ON d.ctid = h.ctid
            WHERE h.score > 0.0;
            IF actual <> '{}'::int[] THEN
                RAISE EXCEPTION
                    'lifecycle delete leaked after vacuum: %',
                    actual;
            END IF;

            SELECT ii42_index_maintain('lifecycle_docs_idx'::regclass)
            INTO maintain_result;
            IF maintain_result NOT LIKE '%pending_writes=0%'
                AND maintain_result NOT LIKE '%reason=no_pending%'
                AND NOT (
                    maintain_result LIKE '%stale=false%'
                    AND maintain_result LIKE '%rebuild_required=false%'
                ) THEN
                RAISE EXCEPTION
                    'lifecycle blocking maintain returned unexpected result: %',
                    maintain_result;
            END IF;

            SELECT ii42_generation_cache_state_json(
                'lifecycle_docs_idx'::regclass
            )
            INTO state;
            IF (state #>> '{index,pending_writes}')::int8 <> 0
                OR (state #>> '{index,pending_deletes}')::int8 <> 0
                OR (state #>> '{index,delta_records}')::int8 <> 0 THEN
                RAISE EXCEPTION
                    'lifecycle final state kept stale debt: %',
                    state;
            END IF;

            SELECT COALESCE(array_agg(d.id ORDER BY d.id), '{}'::int[])
            INTO actual
            FROM ii42_query_tokens(
                'lifecycle_docs_idx'::regclass,
                ARRAY['lifecycle_alpha_replaced', 'lifecycle_gamma'],
                10,
                NULL
            ) h
            JOIN lifecycle_docs d ON d.ctid = h.ctid
            WHERE h.score > 0.0;
            IF actual IS DISTINCT FROM ARRAY[1, 3]::int[] THEN
                RAISE EXCEPTION
                    'lifecycle final visible docs mismatch: %',
                    actual;
            END IF;
        END;
        $$;

        SELECT ii42_generation_cache_state(
            'lifecycle_docs_idx'::regclass
        );
        ''',
    )


def verify_crash_recovery(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            status text;
            cache_state jsonb;
            payload_hex text := repeat('ab', 9000);
        BEGIN
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION
                    'semantic payload did not survive crash recovery';
            END IF;
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%bytes=9000%'
                OR status NOT LIKE '%checked_pages=2%' THEN
                RAISE EXCEPTION
                    'semantic validation did not survive crash recovery: %',
                    status;
            END IF;
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_delta,present}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,validation_reason}'
                    <> 'ok'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 9000 THEN
                RAISE EXCEPTION
                    'semantic cache state did not survive crash recovery: %',
                    cache_state;
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_delta_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_native_debt_log_pages(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            status text;
            tail_status text;
            validation text;
            cache_state jsonb;
            semantic_payload_hex text := repeat('ab', 9000);
            debt_log_hex text := repeat('de', 11000);
        BEGIN
            status := ii42_index_native_semantic_debt_log_status(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=false%' THEN
                RAISE EXCEPTION
                    'unexpected initial native debt log status: %',
                    status;
            END IF;
            validation := ii42_index_native_semantic_debt_log_validate(
                'docs_ii42_idx'::regclass
            );
            IF validation NOT LIKE '%present=false%'
                OR validation NOT LIKE '%valid=true%'
                OR validation NOT LIKE '%reason=not_present%' THEN
                RAISE EXCEPTION
                    'unexpected initial native debt log validation: %',
                    validation;
            END IF;

            status := ii42_index_native_semantic_debt_log_store(
                'docs_ii42_idx'::regclass,
                decode(debt_log_hex, 'hex'),
                13
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%record_count=13%'
                OR status NOT LIKE '%bytes=11000%' THEN
                RAISE EXCEPTION
                    'unexpected stored native debt log status: %',
                    status;
            END IF;
            validation := ii42_index_native_semantic_debt_log_validate(
                'docs_ii42_idx'::regclass
            );
            IF validation NOT LIKE '%present=true%'
                OR validation NOT LIKE '%valid=true%'
                OR validation NOT LIKE '%checked_pages=2%' THEN
                RAISE EXCEPTION
                    'unexpected stored native debt log validation: %',
                    validation;
            END IF;
            tail_status := ii42_index_native_semantic_tail_status(
                'docs_ii42_idx'::regclass
            );
            IF tail_status NOT LIKE '%present=true%'
                OR tail_status NOT LIKE '%valid=true%'
                OR tail_status NOT LIKE '%tail_bytes=20000%'
                OR tail_status NOT LIKE '%tail_records=20%'
                OR tail_status NOT LIKE '%semantic_delta_present=true%'
                OR tail_status NOT LIKE '%semantic_delta_valid=true%'
                OR tail_status NOT LIKE '%semantic_delta_bytes=9000%'
                OR tail_status NOT LIKE '%semantic_debt_log_present=true%'
                OR tail_status NOT LIKE '%semantic_debt_log_valid=true%'
                OR tail_status NOT LIKE '%semantic_debt_log_bytes=11000%'
                OR tail_status NOT LIKE '%semantic_tombstone_present=false%' THEN
                RAISE EXCEPTION
                    'unexpected native tail status after debt log store: %',
                    tail_status;
            END IF;
            IF encode(
                ii42_index_native_semantic_debt_log_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> debt_log_hex THEN
                RAISE EXCEPTION 'native semantic debt log changed after load';
            END IF;

            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_debt,log_pages_attached}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_debt,log_present}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_debt,log_valid}'
                    <> 'true'
                OR (cache_state #>> '{native_semantic_debt,log_bytes}')::int8
                    <> 11000
                OR (
                    cache_state
                    #>> '{native_semantic_debt,log_validation_checked_pages}'
                )::int4 <> 2 THEN
                RAISE EXCEPTION
                    'native debt log cache state mismatch: %',
                    cache_state;
            END IF;

            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> semantic_payload_hex THEN
                RAISE EXCEPTION
                    'semantic payload changed after native debt log store';
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_debt_log_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_native_debt_log_crash_recovery(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            status text;
            validation text;
            cache_state jsonb;
            debt_log_hex text := repeat('de', 11000);
        BEGIN
            IF encode(
                ii42_index_native_semantic_debt_log_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> debt_log_hex THEN
                RAISE EXCEPTION
                    'native semantic debt log did not survive crash recovery';
            END IF;
            status := ii42_index_native_semantic_debt_log_status(
                'docs_ii42_idx'::regclass
            );
            validation := ii42_index_native_semantic_debt_log_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%bytes=11000%'
                OR validation NOT LIKE '%valid=true%'
                OR validation NOT LIKE '%checked_pages=2%' THEN
                RAISE EXCEPTION
                    'native debt log crash validation mismatch: %, %',
                    status,
                    validation;
            END IF;

            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_debt,log_present}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_debt,log_valid}'
                    <> 'true'
                OR (cache_state #>> '{native_semantic_debt,log_bytes}')::int8
                    <> 11000 THEN
                RAISE EXCEPTION
                    'native debt log crash cache state mismatch: %',
                    cache_state;
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_debt_log_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_native_tombstone_pages(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            status text;
            tail_status text;
            validation text;
            cache_state jsonb;
            preload_result text;
            tail_payload bytea;
            tail_payload_metadata jsonb;
            delta_hex text := repeat('ab', 9000);
            tombstone_hex text := repeat('51', 13000);
        BEGIN
            status := ii42_index_native_semantic_tombstone_status(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=false%' THEN
                RAISE EXCEPTION
                    'unexpected initial native tombstone status: %',
                    status;
            END IF;
            validation := ii42_index_native_semantic_tombstone_validate(
                'docs_ii42_idx'::regclass
            );
            IF validation NOT LIKE '%present=false%'
                OR validation NOT LIKE '%valid=true%'
                OR validation NOT LIKE '%reason=not_present%' THEN
                RAISE EXCEPTION
                    'unexpected initial native tombstone validation: %',
                    validation;
            END IF;

            status := ii42_index_native_semantic_tombstone_store(
                'docs_ii42_idx'::regclass,
                decode(tombstone_hex, 'hex'),
                17
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%record_count=17%'
                OR status NOT LIKE '%bytes=13000%' THEN
                RAISE EXCEPTION
                    'unexpected stored native tombstone status: %',
                    status;
            END IF;
            validation := ii42_index_native_semantic_tombstone_validate(
                'docs_ii42_idx'::regclass
            );
            IF validation NOT LIKE '%present=true%'
                OR validation NOT LIKE '%valid=true%'
                OR validation NOT LIKE '%checked_pages=2%' THEN
                RAISE EXCEPTION
                    'unexpected stored native tombstone validation: %',
                    validation;
            END IF;
            tail_status := ii42_index_native_semantic_tail_status(
                'docs_ii42_idx'::regclass
            );
            IF tail_status NOT LIKE '%present=true%'
                OR tail_status NOT LIKE '%valid=true%'
                OR tail_status NOT LIKE '%tail_bytes=33000%'
                OR tail_status NOT LIKE '%tail_records=37%'
                OR tail_status NOT LIKE '%semantic_delta_present=true%'
                OR tail_status NOT LIKE '%semantic_delta_valid=true%'
                OR tail_status NOT LIKE '%semantic_delta_bytes=9000%'
                OR tail_status NOT LIKE '%semantic_debt_log_present=true%'
                OR tail_status NOT LIKE '%semantic_debt_log_valid=true%'
                OR tail_status NOT LIKE '%semantic_debt_log_bytes=11000%'
                OR tail_status NOT LIKE '%semantic_tombstone_present=true%'
                OR tail_status NOT LIKE '%semantic_tombstone_valid=true%'
                OR tail_status NOT LIKE '%semantic_tombstone_bytes=13000%' THEN
                RAISE EXCEPTION
                    'unexpected native tail status after tombstone store: %',
                    tail_status;
            END IF;
            IF encode(
                ii42_index_native_semantic_tombstone_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> tombstone_hex THEN
                RAISE EXCEPTION 'native semantic tombstone changed after load';
            END IF;
            tail_payload := ii42_index_native_semantic_tail_payload_load(
                'docs_ii42_idx'::regclass
            );
            tail_payload_metadata :=
                ii42_native_semantic_tail_metadata(tail_payload);
            IF tail_payload_metadata->>'format' <> 'II42NST1'
                OR (
                    tail_payload_metadata->>'native_tail_bundle_bytes'
                )::int <= 32
                OR (tail_payload_metadata->>'delta_payload_bytes')::int
                    <> 9000
                OR (tail_payload_metadata->>'tombstone_payload_bytes')::int
                    <> 13000
                OR tail_payload_metadata->>'delta_payload_sha256'
                    <> ii42_bytea_sha256(decode(delta_hex, 'hex'))
                OR tail_payload_metadata->>'tombstone_payload_sha256'
                    <> ii42_bytea_sha256(decode(tombstone_hex, 'hex')) THEN
                RAISE EXCEPTION
                    'native tail bundle metadata mismatch: %',
                    tail_payload_metadata;
            END IF;
            IF encode(
                ii42_native_semantic_tail_delta_payload(tail_payload),
                'hex'
            ) <> delta_hex THEN
                RAISE EXCEPTION
                    'native semantic delta changed after tail bundle load';
            END IF;
            IF encode(
                ii42_native_semantic_tail_tombstone_payload(tail_payload),
                'hex'
            ) <> tombstone_hex THEN
                RAISE EXCEPTION
                    'native semantic tombstone changed after tail bundle load';
            END IF;

            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_tombstone,present}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_tombstone,valid}'
                    <> 'true'
                OR (
                    cache_state #>> '{native_semantic_tombstone,bytes}'
                )::int8 <> 13000
                OR (
                    cache_state
                    #>> '{native_semantic_tombstone,validation_checked_pages}'
                )::int4 <> 2 THEN
                RAISE EXCEPTION
                    'native tombstone cache state mismatch: %',
                    cache_state;
            END IF;

            SELECT ii42_generation_cache_preload('docs_ii42_idx'::regclass)
            INTO preload_result;
            IF preload_result NOT LIKE
                    '%native_semantic_tombstone_prewarmed_pages=2%' THEN
                RAISE EXCEPTION
                    'preload did not warm native tombstone pages: %',
                    preload_result;
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_tombstone_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_native_tombstone_crash_recovery(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            status text;
            validation text;
            cache_state jsonb;
            tombstone_hex text := repeat('51', 13000);
        BEGIN
            IF encode(
                ii42_index_native_semantic_tombstone_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> tombstone_hex THEN
                RAISE EXCEPTION
                    'native semantic tombstone did not survive crash recovery';
            END IF;
            status := ii42_index_native_semantic_tombstone_status(
                'docs_ii42_idx'::regclass
            );
            validation := ii42_index_native_semantic_tombstone_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%bytes=13000%'
                OR validation NOT LIKE '%valid=true%'
                OR validation NOT LIKE '%checked_pages=2%' THEN
                RAISE EXCEPTION
                    'native tombstone crash validation mismatch: %, %',
                    status,
                    validation;
            END IF;

            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_tombstone,present}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_tombstone,valid}'
                    <> 'true'
                OR (
                    cache_state #>> '{native_semantic_tombstone,bytes}'
                )::int8 <> 13000 THEN
                RAISE EXCEPTION
                    'native tombstone crash cache state mismatch: %',
                    cache_state;
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_tombstone_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_vacuum_preserves_native_payload(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        INSERT INTO docs
        VALUES (90001, ARRAY['native', 'vacuum', 'gone']);
        DELETE FROM docs
        WHERE id = 90001;
        VACUUM (INDEX_CLEANUP ON) docs;

        DO $$
        DECLARE
            status text;
            cache_state jsonb;
            payload_hex text := repeat('ab', 9000);
        BEGIN
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION
                    'semantic payload changed after vacuum';
            END IF;
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%bytes=9000%'
                OR status NOT LIKE '%checked_pages=2%' THEN
                RAISE EXCEPTION
                    'semantic validation failed after vacuum: %',
                    status;
            END IF;
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_delta,present}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,validation_reason}'
                    <> 'ok'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 9000 THEN
                RAISE EXCEPTION
                    'semantic cache state changed after vacuum: %',
                    cache_state;
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_delta_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_preload_warms_native_payload(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            preload_result text;
            payload_hex text := repeat('ab', 9000);
        BEGIN
            SELECT ii42_generation_cache_preload('docs_ii42_idx'::regclass)
            INTO preload_result;
            IF preload_result NOT LIKE '%native_semantic_prewarmed_pages=2%' THEN
                RAISE EXCEPTION
                    'preload did not warm native semantic pages: %',
                    preload_result;
            END IF;
            IF preload_result NOT LIKE
                    '%native_semantic_debt_log_prewarmed_pages=2%' THEN
                RAISE EXCEPTION
                    'preload did not warm native semantic debt-log pages: %',
                    preload_result;
            END IF;
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION
                    'semantic payload changed after preload';
            END IF;
        END;
        $$;
        SELECT ii42_generation_cache_preload('docs_ii42_idx'::regclass);
        ''',
    )


def verify_clear_crash_recovery(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    cleared_status = psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            status text;
            cache_state jsonb;
        BEGIN
            PERFORM ii42_index_native_semantic_delta_clear(
                'docs_ii42_idx'::regclass
            );
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=false%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%reason=not_present%' THEN
                RAISE EXCEPTION
                    'native semantic clear validation failed: %',
                    status;
            END IF;
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_delta,present}' <> 'false'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 0 THEN
                RAISE EXCEPTION
                    'native semantic clear cache state mismatch: %',
                    cache_state;
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_delta_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )

    crash_restart_cluster(args, pgdata)
    psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            status text;
            cache_state jsonb;
        BEGIN
            IF length(ii42_index_native_semantic_delta_load(
                'docs_ii42_idx'::regclass
            )) <> 0 THEN
                RAISE EXCEPTION
                    'native semantic payload survived clear crash recovery';
            END IF;
            IF encode(
                ii42_index_native_semantic_debt_log_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> repeat('de', 11000) THEN
                RAISE EXCEPTION
                    'semantic clear removed native debt log pages';
            END IF;
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=false%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%reason=not_present%' THEN
                RAISE EXCEPTION
                    'native semantic clear did not survive crash recovery: %',
                    status;
            END IF;
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_delta,present}' <> 'false'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 0 THEN
                RAISE EXCEPTION
                    'native semantic clear crash cache state mismatch: %',
                    cache_state;
            END IF;
        END;
        $$;
        ''',
    )
    return cleared_status


def verify_shrink_crash_recovery(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    shrink_status = psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            status text;
            cache_state jsonb;
            payload_hex text := repeat('34', 1000);
        BEGIN
            PERFORM ii42_index_native_semantic_delta_store(
                'docs_ii42_idx'::regclass,
                decode(payload_hex, 'hex'),
                4
            );
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION
                    'native semantic shrink payload changed before crash';
            END IF;
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%bytes=1000%'
                OR status NOT LIKE '%checked_pages=1%' THEN
                RAISE EXCEPTION
                    'native semantic shrink validation failed: %',
                    status;
            END IF;
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_delta,present}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 1000 THEN
                RAISE EXCEPTION
                    'native semantic shrink cache state mismatch: %',
                    cache_state;
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_delta_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )

    crash_restart_cluster(args, pgdata)
    psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            status text;
            cache_state jsonb;
            payload_hex text := repeat('34', 1000);
        BEGIN
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION
                    'native semantic shrink payload changed after crash';
            END IF;
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%bytes=1000%'
                OR status NOT LIKE '%checked_pages=1%' THEN
                RAISE EXCEPTION
                    'native semantic shrink did not survive crash recovery: %',
                    status;
            END IF;
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_delta,present}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 1000 THEN
                RAISE EXCEPTION
                    'native semantic shrink crash cache state mismatch: %',
                    cache_state;
            END IF;
        END;
        $$;
        ''',
    )
    return shrink_status


def restore_large_native_payload(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            status text;
            payload_hex text := repeat('ab', 9000);
        BEGIN
            PERFORM ii42_index_native_semantic_delta_store(
                'docs_ii42_idx'::regclass,
                decode(payload_hex, 'hex'),
                7
            );
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%bytes=9000%' THEN
                RAISE EXCEPTION
                    'native semantic large payload restore failed: %',
                    status;
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_delta_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_store_and_load(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            status text;
            tail_status text;
            cache_state jsonb;
            tail_payload bytea;
            tail_payload_metadata jsonb;
            payload_hex text := repeat('ab', 9000);
            large_pages int8;
            small_pages int8;
            cleared_pages int8;
        BEGIN
            status := ii42_index_native_semantic_delta_status(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=false%' THEN
                RAISE EXCEPTION 'unexpected initial status: %', status;
            END IF;
            tail_status := ii42_index_native_semantic_tail_status(
                'docs_ii42_idx'::regclass
            );
            IF tail_status NOT LIKE '%present=false%'
                OR tail_status NOT LIKE '%valid=true%'
                OR tail_status NOT LIKE '%tail_bytes=0%'
                OR tail_status NOT LIKE '%semantic_delta_present=false%'
                OR tail_status NOT LIKE '%semantic_debt_log_present=false%'
                OR tail_status NOT LIKE '%semantic_tombstone_present=false%' THEN
                RAISE EXCEPTION
                    'unexpected initial native tail status: %',
                    tail_status;
            END IF;
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=false%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%reason=not_present%' THEN
                RAISE EXCEPTION
                    'unexpected initial validation status: %',
                    status;
            END IF;

            status := ii42_index_native_semantic_delta_store(
                'docs_ii42_idx'::regclass,
                decode(payload_hex, 'hex'),
                7
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%record_count=7%'
                OR status NOT LIKE '%bytes=9000%' THEN
                RAISE EXCEPTION 'unexpected stored status: %', status;
            END IF;
            tail_status := ii42_index_native_semantic_tail_status(
                'docs_ii42_idx'::regclass
            );
            IF tail_status NOT LIKE '%present=true%'
                OR tail_status NOT LIKE '%valid=true%'
                OR tail_status NOT LIKE '%tail_bytes=9000%'
                OR tail_status NOT LIKE '%tail_records=7%'
                OR tail_status NOT LIKE '%semantic_delta_present=true%'
                OR tail_status NOT LIKE '%semantic_delta_valid=true%'
                OR tail_status NOT LIKE '%semantic_delta_bytes=9000%'
                OR tail_status NOT LIKE '%semantic_debt_log_present=false%'
                OR tail_status NOT LIKE '%semantic_tombstone_present=false%' THEN
                RAISE EXCEPTION
                    'unexpected stored native tail status: %',
                    tail_status;
            END IF;
            tail_payload := ii42_index_native_semantic_tail_payload_load(
                'docs_ii42_idx'::regclass
            );
            tail_payload_metadata :=
                ii42_native_semantic_tail_metadata(tail_payload);
            IF tail_payload_metadata->>'format' <> 'II42NST1'
                OR (
                    tail_payload_metadata->>'native_tail_bundle_bytes'
                )::int <= 32
                OR (tail_payload_metadata->>'delta_payload_bytes')::int
                    <> 9000
                OR (tail_payload_metadata->>'tombstone_payload_bytes')::int
                    <> 0
                OR tail_payload_metadata->>'native_tail_bundle_sha256'
                    IS NULL
                OR tail_payload_metadata->>'delta_payload_sha256'
                    <> ii42_bytea_sha256(decode(payload_hex, 'hex')) THEN
                RAISE EXCEPTION
                    'semantic tail bundle metadata mismatch: %',
                    tail_payload_metadata;
            END IF;
            IF encode(
                ii42_native_semantic_tail_delta_payload(tail_payload),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION
                    'semantic payload changed after tail bundle load';
            END IF;
            IF length(
                ii42_native_semantic_tail_tombstone_payload(tail_payload)
            ) <> 0 THEN
                RAISE EXCEPTION
                    'empty tombstone changed after tail bundle load';
            END IF;
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%checked_pages=2%' THEN
                RAISE EXCEPTION
                    'unexpected stored validation status: %',
                    status;
            END IF;
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_delta,present}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,validation_reason}'
                    <> 'ok'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 9000
                OR (
                    cache_state
                    #>> '{native_semantic_delta,validation_checked_pages}'
                )::int4 <> 2 THEN
                RAISE EXCEPTION
                    'unexpected stored cache state: %',
                    cache_state;
            END IF;
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION 'semantic payload changed after load';
            END IF;
            SELECT pg_relation_size('docs_ii42_idx'::regclass) / 8192
            INTO large_pages;

            payload_hex := repeat('cd', 1000);
            status := ii42_index_native_semantic_delta_store(
                'docs_ii42_idx'::regclass,
                decode(payload_hex, 'hex'),
                3
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%record_count=3%'
                OR status NOT LIKE '%bytes=1000%' THEN
                RAISE EXCEPTION 'unexpected resized status: %', status;
            END IF;
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%checked_pages=1%' THEN
                RAISE EXCEPTION
                    'unexpected resized validation status: %',
                    status;
            END IF;
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION 'semantic payload changed after resize';
            END IF;
            SELECT pg_relation_size('docs_ii42_idx'::regclass) / 8192
            INTO small_pages;
            IF small_pages >= large_pages THEN
                RAISE EXCEPTION
                    'semantic tail was not truncated after smaller rewrite: large=% small=%',
                    large_pages,
                    small_pages;
            END IF;

            status := ii42_index_native_semantic_delta_clear(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=false%' THEN
                RAISE EXCEPTION 'unexpected cleared status: %', status;
            END IF;
            tail_status := ii42_index_native_semantic_tail_status(
                'docs_ii42_idx'::regclass
            );
            IF tail_status NOT LIKE '%present=false%'
                OR tail_status NOT LIKE '%valid=true%'
                OR tail_status NOT LIKE '%tail_bytes=0%'
                OR tail_status NOT LIKE '%semantic_delta_present=false%'
                OR tail_status NOT LIKE '%semantic_debt_log_present=false%'
                OR tail_status NOT LIKE '%semantic_tombstone_present=false%' THEN
                RAISE EXCEPTION
                    'unexpected cleared native tail status: %',
                    tail_status;
            END IF;
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=false%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%reason=not_present%' THEN
                RAISE EXCEPTION
                    'unexpected cleared validation status: %',
                    status;
            END IF;
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_delta,present}' <> 'false'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,validation_reason}'
                    <> 'not_present'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 0 THEN
                RAISE EXCEPTION
                    'unexpected cleared cache state: %',
                    cache_state;
            END IF;
            SELECT pg_relation_size('docs_ii42_idx'::regclass) / 8192
            INTO cleared_pages;
            IF cleared_pages >= small_pages THEN
                RAISE EXCEPTION
                    'semantic tail was not truncated after clear: small=% cleared=%',
                    small_pages,
                    cleared_pages;
            END IF;

            payload_hex := repeat('ab', 9000);
            status := ii42_index_native_semantic_delta_store(
                'docs_ii42_idx'::regclass,
                decode(payload_hex, 'hex'),
                7
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%record_count=7%'
                OR status NOT LIKE '%bytes=9000%' THEN
                RAISE EXCEPTION 'unexpected restored status: %', status;
            END IF;
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%' THEN
                RAISE EXCEPTION
                    'unexpected restored validation status: %',
                    status;
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_delta_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_restart_and_refresh(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            status text;
            payload_hex text := repeat('78', 9000);
        BEGIN
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION 'semantic payload did not survive restart';
            END IF;
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%' THEN
                RAISE EXCEPTION
                    'semantic validation did not survive restart: %',
                    status;
            END IF;

            PERFORM ii42_index_refresh('docs_ii42_idx'::regclass);
            status := ii42_index_native_semantic_delta_status(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=false%' THEN
                RAISE EXCEPTION 'refresh did not clear semantic delta: %',
                    status;
            END IF;
            IF length(ii42_index_native_semantic_delta_load(
                'docs_ii42_idx'::regclass
            )) <> 0 THEN
                RAISE EXCEPTION 'semantic payload remained after refresh';
            END IF;
            IF length(ii42_index_native_semantic_debt_log_load(
                'docs_ii42_idx'::regclass
            )) <> 0 THEN
                RAISE EXCEPTION
                    'native semantic debt log remained after refresh';
            END IF;
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=false%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%reason=not_present%' THEN
                RAISE EXCEPTION
                    'refresh did not clear semantic validation: %',
                    status;
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_delta_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_reindex_clears_native_payload(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            status text;
        BEGIN
            PERFORM ii42_index_native_semantic_delta_store(
                'docs_ii42_idx'::regclass,
                decode(repeat('ef', 4096), 'hex'),
                11
            );
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%bytes=4096%' THEN
                RAISE EXCEPTION
                    'native semantic payload was not restored before reindex: %',
                    status;
            END IF;
        END;
        $$;
        REINDEX INDEX docs_ii42_idx;
        DO $$
        DECLARE
            status text;
            cache_state jsonb;
        BEGIN
            status := ii42_index_native_semantic_delta_status(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=false%' THEN
                RAISE EXCEPTION
                    'reindex preserved stale native semantic status: %',
                    status;
            END IF;
            IF length(ii42_index_native_semantic_delta_load(
                'docs_ii42_idx'::regclass
            )) <> 0 THEN
                RAISE EXCEPTION
                    'reindex preserved stale native semantic payload';
            END IF;
            IF length(ii42_index_native_semantic_debt_log_load(
                'docs_ii42_idx'::regclass
            )) <> 0 THEN
                RAISE EXCEPTION
                    'reindex preserved stale native semantic debt log';
            END IF;
            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=false%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%reason=not_present%' THEN
                RAISE EXCEPTION
                    'reindex did not reset native semantic validation: %',
                    status;
            END IF;
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_delta,present}' <> 'false'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,validation_reason}'
                    <> 'not_present'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 0 THEN
                RAISE EXCEPTION
                    'reindex did not reset native semantic cache state: %',
                    cache_state;
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_delta_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_raw_page_primitives_respect_maintenance_lock(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    payload_hex = 'aa' * 9000
    tombstone_hex = 'bb' * 13000
    blocked_delta_hex = 'cc' * 9000
    blocked_tail_hex = 'dd' * 9000
    blocked_tombstone_hex = 'ee' * 13000
    setup_sql = f'''
        SELECT ii42_index_native_semantic_delta_store(
            'docs_ii42_idx'::regclass,
            decode('{payload_hex}', 'hex'),
            9
        );
        SELECT ii42_index_native_semantic_tombstone_store(
            'docs_ii42_idx'::regclass,
            decode('{tombstone_hex}', 'hex'),
            13
        );
    '''
    psql(args, pgdata, port, setup_sql)

    lock_holder = start_global_maintenance_lock_holder(args, pgdata, port)
    try:
        attempts = {
            'delta_store': f'''
                SET statement_timeout = '3s';
                SELECT ii42_index_native_semantic_delta_store(
                    'docs_ii42_idx'::regclass,
                    decode('{blocked_delta_hex}', 'hex'),
                    19
                );
            ''',
            'tail_store': f'''
                SET statement_timeout = '3s';
                SELECT ii42_index_native_semantic_tail_store(
                    'docs_ii42_idx'::regclass,
                    decode('{blocked_tail_hex}', 'hex'),
                    21,
                    decode('{blocked_tombstone_hex}', 'hex'),
                    23
                );
            ''',
            'tombstone_clear': '''
                SET statement_timeout = '3s';
                SELECT ii42_index_native_semantic_tombstone_clear(
                    'docs_ii42_idx'::regclass
                );
            ''',
        }
        for label, sql in attempts.items():
            result = psql_no_check(args, pgdata, port, sql)
            combined = result.stdout + result.stderr
            if result.returncode == 0:
                raise RuntimeError(
                    f'{label} unexpectedly mutated while lock was held: '
                    f'{combined}'
                )
            if 'ii42 per-index maintenance lock is busy' not in combined:
                raise RuntimeError(
                    f'{label} returned unexpected lock conflict: '
                    f'rc={result.returncode}, output={combined}'
                )
    finally:
        stop_global_maintenance_lock_holder(lock_holder)

    lock_probe = psql(
        args,
        pgdata,
        port,
        '''
        SELECT ii42_index_try_maintenance_lock('docs_ii42_idx'::regclass);
        ''',
    )
    if lock_probe != 't':
        raise RuntimeError('maintenance lock was not released by holder')
    psql(
        args,
        pgdata,
        port,
        '''
        SELECT ii42_index_maintenance_unlock('docs_ii42_idx'::regclass);
        ''',
    )

    return psql(
        args,
        pgdata,
        port,
        f'''
        DO $$
        BEGIN
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> '{payload_hex}' THEN
                RAISE EXCEPTION
                    'raw lock conflict changed native semantic payload';
            END IF;
            IF encode(
                ii42_index_native_semantic_tombstone_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> '{tombstone_hex}' THEN
                RAISE EXCEPTION
                    'raw lock conflict changed native tombstone payload';
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_tail_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_lightweight_fold_preserves_native_payload(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        ALTER INDEX docs_ii42_idx SET (auto_rebuild_threshold = 1);
        INSERT INTO docs
        VALUES (10001, ARRAY['native', 'fold', 'preserve']);

        DO $$
        DECLARE
            status text;
            payload_hex text := repeat('ab', 9000);
            debt_log_hex text := repeat('fa', 21000);
            tombstone_hex text := repeat('51', 13000);
            maintain_result text;
            cache_state jsonb;
        BEGIN
            PERFORM ii42_index_native_semantic_debt_log_store(
                'docs_ii42_idx'::regclass,
                decode(debt_log_hex, 'hex'),
                21
            );
            status := ii42_index_native_semantic_debt_log_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%bytes=21000%' THEN
                RAISE EXCEPTION
                    'native semantic debt log invalid before fold: %',
                    status;
            END IF;

            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%bytes=9000%' THEN
                RAISE EXCEPTION
                    'native semantic payload invalid before fold: %',
                    status;
            END IF;

            PERFORM ii42_index_native_semantic_tombstone_store(
                'docs_ii42_idx'::regclass,
                decode(tombstone_hex, 'hex'),
                17
            );
            status := ii42_index_native_semantic_tombstone_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%bytes=13000%' THEN
                RAISE EXCEPTION
                    'native semantic tombstone invalid before fold: %',
                    status;
            END IF;

            SELECT ii42_index_try_maintain('docs_ii42_idx'::regclass)
            INTO maintain_result;
            IF maintain_result NOT LIKE '%reason=lightweight_delta_fold%' THEN
                RAISE EXCEPTION
                    'expected lightweight fold to consume lexical delta: %',
                    maintain_result;
            END IF;
            IF maintain_result
                    NOT LIKE '%native_semantic_prewarmed_pages=2%' THEN
                RAISE EXCEPTION
                    'lightweight fold did not prewarm native semantic pages: %',
                    maintain_result;
            END IF;
            IF maintain_result NOT LIKE
                    '%native_semantic_debt_log_prewarmed_pages=3%' THEN
                RAISE EXCEPTION
                    'lightweight fold did not prewarm native debt-log pages: %',
                    maintain_result;
            END IF;
            IF maintain_result NOT LIKE
                    '%native_semantic_tombstone_prewarmed_pages=2%' THEN
                RAISE EXCEPTION
                    'lightweight fold did not prewarm native tombstone pages: %',
                    maintain_result;
            END IF;
            IF maintain_result NOT LIKE
                    '%native_side_pages_valid_after_truncate=true%'
                OR maintain_result NOT LIKE
                    '%native_side_page_validation_blocker_after_truncate=none%'
                OR maintain_result NOT LIKE
                    '%native_semantic_validation_reason_after_truncate=ok%'
                OR maintain_result NOT LIKE
                    '%native_semantic_debt_log_validation_reason_after_truncate=ok%'
                OR maintain_result NOT LIKE
                    '%native_semantic_tombstone_validation_reason_after_truncate=ok%'
                    THEN
                RAISE EXCEPTION
                    'lightweight fold did not prove native pages after truncate: %',
                    maintain_result;
            END IF;
            IF maintain_result
                    NOT LIKE '%native_semantic_present_before=true%'
                OR maintain_result
                    NOT LIKE '%native_semantic_present_after=true%'
                OR maintain_result
                    NOT LIKE '%native_semantic_pages_after=2%'
                OR maintain_result
                    NOT LIKE '%native_semantic_start_blkno_after=%'
                OR maintain_result
                    NOT LIKE '%native_semantic_generation_after=%'
                OR maintain_result
                    NOT LIKE '%native_semantic_records_after=7%'
                OR maintain_result
                    NOT LIKE '%native_semantic_bytes_after=9000%'
                OR maintain_result
                    NOT LIKE '%native_semantic_preserved=true%' THEN
                RAISE EXCEPTION
                    'lightweight fold did not report preserved native semantic state: %',
                    maintain_result;
            END IF;
            IF maintain_result NOT LIKE
                    '%native_semantic_debt_log_present_before=true%'
                OR maintain_result NOT LIKE
                    '%native_semantic_debt_log_present_after=true%'
                OR maintain_result NOT LIKE
                    '%native_semantic_debt_log_pages_after=3%'
                OR maintain_result NOT LIKE
                    '%native_semantic_debt_log_start_blkno_after=%'
                OR maintain_result NOT LIKE
                    '%native_semantic_debt_log_generation_after=%'
                OR maintain_result NOT LIKE
                    '%native_semantic_debt_log_records_after=21%'
                OR maintain_result NOT LIKE
                    '%native_semantic_debt_log_bytes_after=21000%'
                OR maintain_result NOT LIKE
                    '%native_semantic_debt_log_preserved=true%' THEN
                RAISE EXCEPTION
                    'lightweight fold did not report preserved native debt log: %',
                    maintain_result;
            END IF;
            IF maintain_result NOT LIKE
                    '%native_semantic_tombstone_present_before=true%'
                OR maintain_result NOT LIKE
                    '%native_semantic_tombstone_present_after=true%'
                OR maintain_result NOT LIKE
                    '%native_semantic_tombstone_pages_after=2%'
                OR maintain_result NOT LIKE
                    '%native_semantic_tombstone_start_blkno_after=%'
                OR maintain_result NOT LIKE
                    '%native_semantic_tombstone_generation_after=%'
                OR maintain_result NOT LIKE
                    '%native_semantic_tombstone_records_after=17%'
                OR maintain_result NOT LIKE
                    '%native_semantic_tombstone_bytes_after=13000%'
                OR maintain_result NOT LIKE
                    '%native_semantic_tombstone_preserved=true%' THEN
                RAISE EXCEPTION
                    'lightweight fold did not report preserved native tombstone: %',
                    maintain_result;
            END IF;

            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%bytes=9000%' THEN
                RAISE EXCEPTION
                    'native semantic payload invalid after fold: %',
                    status;
            END IF;
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION
                    'native semantic payload changed after lightweight fold';
            END IF;
            status := ii42_index_native_semantic_debt_log_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%bytes=21000%' THEN
                RAISE EXCEPTION
                    'native semantic debt log invalid after fold: %',
                    status;
            END IF;
            IF encode(
                ii42_index_native_semantic_debt_log_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> debt_log_hex THEN
                RAISE EXCEPTION
                    'native semantic debt log changed after lightweight fold';
            END IF;
            status := ii42_index_native_semantic_tombstone_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%bytes=13000%' THEN
                RAISE EXCEPTION
                    'native semantic tombstone invalid after fold: %',
                    status;
            END IF;
            IF encode(
                ii42_index_native_semantic_tombstone_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> tombstone_hex THEN
                RAISE EXCEPTION
                    'native semantic tombstone changed after lightweight fold';
            END IF;

            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF (cache_state #>> '{index,pending_writes}')::int8 <> 0
                OR (cache_state #>> '{index,delta_records}')::int8 <> 0
                OR cache_state #>> '{native_semantic_delta,present}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 9000
                OR cache_state #>> '{native_semantic_debt,log_present}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_debt,log_valid}'
                    <> 'true'
                OR (cache_state #>> '{native_semantic_debt,log_bytes}')::int8
                    <> 21000
                OR cache_state #>> '{native_semantic_tombstone,present}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_tombstone,valid}'
                    <> 'true'
                OR (
                    cache_state #>> '{native_semantic_tombstone,bytes}'
                )::int8 <> 13000 THEN
                RAISE EXCEPTION
                    'fold did not preserve clean lexical/native state: %',
                    cache_state;
            END IF;

            IF NOT EXISTS (
                SELECT 1
                FROM ii42_query_tokens(
                    'docs_ii42_idx'::regclass,
                    ARRAY['preserve'],
                    5,
                    NULL
                ) h
                JOIN docs d ON d.ctid = h.ctid
                WHERE d.id = 10001
            ) THEN
                RAISE EXCEPTION
                    'lightweight fold lost appended lexical document';
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_delta_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_delta_relocation_after_native_tail(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        ALTER INDEX docs_ii42_idx SET (auto_rebuild_threshold = 12);

        DO $$
        DECLARE
            before_state jsonb;
            after_insert_state jsonb;
            after_fold_state jsonb;
            status text;
            payload_hex text := repeat('56', 9000);
            debt_log_hex text := repeat('ef', 25000);
            maintain_result text;
            semantic_start int8;
            semantic_pages int8;
            delta_start int8;
            delta_pages int8;
            inserted int;
            found int;
        BEGIN
            PERFORM ii42_index_native_semantic_delta_store(
                'docs_ii42_idx'::regclass,
                decode(payload_hex, 'hex'),
                9
            );
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO before_state;
            IF before_state #>> '{native_semantic_delta,present}' <> 'true'
                OR before_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR (before_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 9000 THEN
                RAISE EXCEPTION
                    'native semantic payload was not restored before relocation: %',
                    before_state;
            END IF;

            INSERT INTO docs (id, tokens)
            SELECT
                11000 + gs,
                ARRAY[
                    'native',
                    'relocate',
                    'multi',
                    'delta',
                    gs::text,
                    repeat('x', 512)
                ]
            FROM generate_series(1, 12) gs;
            GET DIAGNOSTICS inserted = ROW_COUNT;
            IF inserted <> 12 THEN
                RAISE EXCEPTION
                    'unexpected relocation insert count: %',
                    inserted;
            END IF;

            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO after_insert_state;
            semantic_start := (
                after_insert_state
                #>> '{native_semantic_delta,start_blkno}'
            )::int8;
            semantic_pages := (
                after_insert_state
                #>> '{native_semantic_delta,data_pages}'
            )::int8;
            delta_start := (after_insert_state #>> '{index,delta_start_blkno}')::int8;
            delta_pages := (after_insert_state #>> '{index,delta_data_pages}')::int8;

            IF (after_insert_state #>> '{index,pending_writes}')::int8 <> 12
                OR (after_insert_state #>> '{index,delta_records}')::int8 <> 12
                OR delta_pages < 2 THEN
                RAISE EXCEPTION
                    'relocation did not create multi-page lexical delta: %',
                    after_insert_state;
            END IF;
            IF after_insert_state #>> '{native_semantic_delta,present}' <> 'true'
                OR after_insert_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR (after_insert_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 9000 THEN
                RAISE EXCEPTION
                    'native semantic payload invalid after relocation insert: %',
                    after_insert_state;
            END IF;
            IF delta_start <= semantic_start + semantic_pages - 1 THEN
                RAISE EXCEPTION
                    'lexical delta did not relocate after native semantic tail: %',
                    after_insert_state;
            END IF;

            payload_hex := repeat('78', 9000);
            PERFORM ii42_index_native_semantic_delta_store(
                'docs_ii42_idx'::regclass,
                decode(payload_hex, 'hex'),
                10
            );
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO after_insert_state;
            IF (after_insert_state #>> '{index,pending_writes}')::int8 <> 12
                OR (after_insert_state #>> '{index,delta_records}')::int8 <> 12
                OR (after_insert_state #>> '{index,delta_data_pages}')::int8
                    < 2
                OR after_insert_state #>> '{native_semantic_delta,present}'
                    <> 'true'
                OR after_insert_state #>> '{native_semantic_delta,valid}'
                    <> 'true'
                OR (after_insert_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 9000
                OR (
                    after_insert_state
                    #>> '{native_semantic_delta,record_count}'
                )::int8 <> 10 THEN
                RAISE EXCEPTION
                    'native semantic republish disturbed pending lexical delta: %',
                    after_insert_state;
            END IF;
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION
                    'native semantic republish payload changed before fold';
            END IF;

            PERFORM ii42_index_native_semantic_debt_log_store(
                'docs_ii42_idx'::regclass,
                decode(debt_log_hex, 'hex'),
                25
            );
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO after_insert_state;
            IF (after_insert_state #>> '{index,pending_writes}')::int8 <> 12
                OR (after_insert_state #>> '{index,delta_records}')::int8 <> 12
                OR after_insert_state #>> '{native_semantic_debt,log_present}'
                    <> 'true'
                OR after_insert_state #>> '{native_semantic_debt,log_valid}'
                    <> 'true'
                OR (after_insert_state #>> '{native_semantic_debt,log_bytes}')::int8
                    <> 25000 THEN
                RAISE EXCEPTION
                    'native debt log republish disturbed pending lexical delta: %',
                    after_insert_state;
            END IF;
            IF encode(
                ii42_index_native_semantic_debt_log_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> debt_log_hex THEN
                RAISE EXCEPTION
                    'native semantic debt log changed before relocation fold';
            END IF;

            status := ii42_index_native_semantic_delta_validate(
                'docs_ii42_idx'::regclass
            );
            IF status NOT LIKE '%present=true%'
                OR status NOT LIKE '%valid=true%'
                OR status NOT LIKE '%bytes=9000%' THEN
                RAISE EXCEPTION
                    'native semantic payload invalid before relocation fold: %',
                    status;
            END IF;

            SELECT ii42_index_try_maintain('docs_ii42_idx'::regclass)
            INTO maintain_result;
            IF maintain_result NOT LIKE '%reason=lightweight_delta_fold%' THEN
                RAISE EXCEPTION
                    'expected relocation lightweight fold: %',
                    maintain_result;
            END IF;
            IF maintain_result
                    NOT LIKE '%native_semantic_present_before=true%'
                OR maintain_result
                    NOT LIKE '%native_semantic_present_after=true%'
                OR maintain_result
                    NOT LIKE '%native_semantic_preserved=true%'
                OR maintain_result NOT LIKE
                    '%native_semantic_debt_log_prewarmed_pages=4%' THEN
                RAISE EXCEPTION
                    'relocation fold did not preserve native semantic state: %',
                    maintain_result;
            END IF;

            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO after_fold_state;
            IF (after_fold_state #>> '{index,pending_writes}')::int8 <> 0
                OR (after_fold_state #>> '{index,delta_records}')::int8 <> 0
                OR after_fold_state #>> '{native_semantic_delta,present}' <> 'true'
                OR after_fold_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR (after_fold_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 9000 THEN
                RAISE EXCEPTION
                    'relocation fold did not leave clean native state: %',
                    after_fold_state;
            END IF;
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION
                    'native semantic payload changed after relocation fold';
            END IF;
            IF encode(
                ii42_index_native_semantic_debt_log_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> debt_log_hex THEN
                RAISE EXCEPTION
                    'native semantic debt log changed after relocation fold';
            END IF;

            SELECT count(*)
            INTO found
            FROM ii42_query_tokens(
                'docs_ii42_idx'::regclass,
                ARRAY['relocate'],
                20,
                NULL
            ) h
            JOIN docs d ON d.ctid = h.ctid
            WHERE d.id BETWEEN 11001 AND 11012;
            IF found <> 12 THEN
                RAISE EXCEPTION
                    'relocation fold lost appended lexical docs: found %',
                    found;
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_delta_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_repeated_native_tail_lifecycle(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    psql(
        args,
        pgdata,
        port,
        '''
        ALTER INDEX docs_ii42_idx SET (auto_rebuild_threshold = 4);

        DO $$
        DECLARE
            cache_state jsonb;
            payload_hex text := repeat('91', 17000);
            debt_log_hex text := repeat('92', 19000);
            tombstone_hex text := repeat('93', 15000);
        BEGIN
            PERFORM ii42_index_native_semantic_delta_store(
                'docs_ii42_idx'::regclass,
                decode(payload_hex, 'hex'),
                19
            );
            PERFORM ii42_index_native_semantic_debt_log_store(
                'docs_ii42_idx'::regclass,
                decode(debt_log_hex, 'hex'),
                23
            );
            PERFORM ii42_index_native_semantic_tombstone_store(
                'docs_ii42_idx'::regclass,
                decode(tombstone_hex, 'hex'),
                29
            );
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_delta,present}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 17000
                OR cache_state #>> '{native_semantic_debt,log_present}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_debt,log_valid}'
                    <> 'true'
                OR (cache_state #>> '{native_semantic_debt,log_bytes}')::int8
                    <> 19000
                OR cache_state #>> '{native_semantic_tombstone,present}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_tombstone,valid}'
                    <> 'true'
                OR (
                    cache_state #>> '{native_semantic_tombstone,bytes}'
                )::int8 <> 15000 THEN
                RAISE EXCEPTION
                    'repeated lifecycle native side-page setup mismatch: %',
                    cache_state;
            END IF;
        END;
        $$;
        ''',
    )
    crash_restart_cluster(args, pgdata)
    return psql(
        args,
        pgdata,
        port,
        '''
        VACUUM docs;
        ALTER INDEX docs_ii42_idx SET (auto_rebuild_threshold = 1);

        INSERT INTO docs (id, tokens)
        SELECT
            12000 + gs,
            ARRAY['native', 'repeat', 'fold', gs::text, repeat('r', 256)]
        FROM generate_series(1, 4) gs;

        DO $$
        DECLARE
            cache_state jsonb;
            maintain_result text;
            found int;
            payload_hex text := repeat('91', 17000);
            debt_log_hex text := repeat('92', 19000);
            tombstone_hex text := repeat('93', 15000);
        BEGIN
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF (cache_state #>> '{index,pending_writes}')::int8 <> 4
                OR (cache_state #>> '{index,delta_records}')::int8 <> 4
                OR cache_state #>> '{native_semantic_delta,present}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 17000
                OR cache_state #>> '{native_semantic_debt,log_present}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_debt,log_valid}'
                    <> 'true'
                OR (cache_state #>> '{native_semantic_debt,log_bytes}')::int8
                    <> 19000
                OR cache_state #>> '{native_semantic_tombstone,present}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_tombstone,valid}'
                    <> 'true'
                OR (
                    cache_state #>> '{native_semantic_tombstone,bytes}'
                )::int8 <> 15000 THEN
                RAISE EXCEPTION
                    'repeated lifecycle restart/VACUUM state mismatch: %',
                    cache_state;
            END IF;

            SELECT ii42_index_try_maintain('docs_ii42_idx'::regclass)
            INTO maintain_result;
            IF maintain_result NOT LIKE '%reason=lightweight_delta_fold%'
                AND maintain_result
                    NOT LIKE '%reason=no_lexical_rebuild_due%' THEN
                RAISE EXCEPTION
                    'repeated lifecycle lightweight fold mismatch: %',
                    maintain_result;
            END IF;
            IF maintain_result LIKE '%reason=lightweight_delta_fold%'
                AND (
                    maintain_result
                        NOT LIKE '%native_semantic_preserved=true%'
                    OR maintain_result
                        NOT LIKE '%native_semantic_debt_log_preserved=true%'
                    OR maintain_result
                        NOT LIKE '%native_semantic_tombstone_preserved=true%'
                    OR maintain_result
                        NOT LIKE '%native_semantic_bytes_after=17000%'
                    OR maintain_result
                        NOT LIKE '%native_semantic_debt_log_bytes_after=19000%'
                    OR maintain_result
                        NOT LIKE '%native_semantic_tombstone_bytes_after=15000%'
                    OR maintain_result NOT LIKE
                        '%native_side_pages_valid_after_truncate=true%'
                    OR maintain_result NOT LIKE
                        '%native_side_page_validation_blocker_after_truncate=none%'
                    OR maintain_result NOT LIKE
                        '%native_semantic_validation_reason_after_truncate=ok%'
                    OR maintain_result NOT LIKE
                        '%native_semantic_debt_log_validation_reason_after_truncate=ok%'
                    OR maintain_result NOT LIKE
                        '%native_semantic_tombstone_validation_reason_after_truncate=ok%'
                ) THEN
                RAISE EXCEPTION
                    'repeated lifecycle lightweight fold details mismatch: %',
                    maintain_result;
            END IF;

            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF (cache_state #>> '{index,pending_writes}')::int8 <> 0
                OR (cache_state #>> '{index,delta_records}')::int8 <> 0
                OR cache_state #>> '{native_semantic_delta,present}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 17000
                OR cache_state #>> '{native_semantic_debt,log_present}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_debt,log_valid}'
                    <> 'true'
                OR (cache_state #>> '{native_semantic_debt,log_bytes}')::int8
                    <> 19000
                OR cache_state #>> '{native_semantic_tombstone,present}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_tombstone,valid}'
                    <> 'true'
                OR (
                    cache_state #>> '{native_semantic_tombstone,bytes}'
                )::int8 <> 15000 THEN
                RAISE EXCEPTION
                    'repeated lifecycle fold left invalid state: %',
                    cache_state;
            END IF;
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION
                    'repeated lifecycle semantic payload changed after fold';
            END IF;
            IF encode(
                ii42_index_native_semantic_debt_log_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> debt_log_hex THEN
                RAISE EXCEPTION
                    'repeated lifecycle debt log changed after fold';
            END IF;
            IF encode(
                ii42_index_native_semantic_tombstone_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> tombstone_hex THEN
                RAISE EXCEPTION
                    'repeated lifecycle tombstone changed after fold';
            END IF;

            SELECT count(*)
            INTO found
            FROM ii42_query_tokens(
                'docs_ii42_idx'::regclass,
                ARRAY['repeat'],
                10,
                NULL
            ) h
            JOIN docs d ON d.ctid = h.ctid
            WHERE d.id BETWEEN 12001 AND 12004;
            IF found <> 4 THEN
                RAISE EXCEPTION
                    'repeated lifecycle fold lost appended docs: found %',
                    found;
            END IF;

            PERFORM ii42_index_native_semantic_delta_store(
                'docs_ii42_idx'::regclass,
                decode(repeat('78', 9000), 'hex'),
                10
            );
            PERFORM ii42_index_native_semantic_debt_log_store(
                'docs_ii42_idx'::regclass,
                decode(repeat('ef', 25000), 'hex'),
                25
            );
            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF cache_state #>> '{native_semantic_delta,present}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 9000
                OR cache_state #>> '{native_semantic_debt,log_present}'
                    <> 'true'
                OR cache_state #>> '{native_semantic_debt,log_valid}'
                    <> 'true'
                OR (cache_state #>> '{native_semantic_debt,log_bytes}')::int8
                    <> 25000 THEN
                RAISE EXCEPTION
                    'repeated lifecycle restore state mismatch: %',
                    cache_state;
            END IF;
        END;
        $$;
        SELECT ii42_index_native_semantic_delta_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def verify_online_rebuild_validates_native_tail(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        ALTER INDEX docs_ii42_idx
            SET (
                auto_rebuild_threshold = 1,
                auto_rebuild_delta_bytes = 0
            );

        DO $$
        DECLARE
            cache_state jsonb;
            maintain_result text;
            found int;
            payload_hex text := repeat('a5', 9000);
        BEGIN
            PERFORM ii42_index_native_semantic_debt_log_clear(
                'docs_ii42_idx'::regclass
            );
            PERFORM ii42_index_native_semantic_tombstone_clear(
                'docs_ii42_idx'::regclass
            );
            PERFORM ii42_index_native_semantic_delta_store(
                'docs_ii42_idx'::regclass,
                decode(payload_hex, 'hex'),
                11
            );

            INSERT INTO docs
            SELECT
                13001,
                array_agg(
                    'online_rebuild_counter_only_' ||
                    gs::text || '_' || md5(gs::text)
                )
            FROM generate_series(1, 5000) AS gs;

            SELECT ii42_index_try_maintain('docs_ii42_idx'::regclass)
            INTO maintain_result;
            IF maintain_result NOT LIKE '%reason=rebuilt%'
                OR maintain_result NOT LIKE '%mode=online%'
                OR maintain_result NOT LIKE
                    '%native_side_pages_valid_after_truncate=true%'
                OR maintain_result NOT LIKE
                    '%native_side_page_validation_blocker_after_truncate=none%'
                OR maintain_result NOT LIKE
                    '%native_semantic_validation_reason_after_truncate=ok%'
                OR maintain_result NOT LIKE
                    '%native_semantic_debt_log_validation_reason_after_truncate=not_present%'
                OR maintain_result NOT LIKE
                    '%native_semantic_tombstone_validation_reason_after_truncate=not_present%'
                    THEN
                RAISE EXCEPTION
                    'online rebuild did not prove native pages after truncate: %',
                    maintain_result;
            END IF;

            SELECT ii42_generation_cache_state_json(
                'docs_ii42_idx'::regclass
            ) INTO cache_state;
            IF (cache_state #>> '{index,pending_writes}')::int8 <> 0
                OR (cache_state #>> '{index,delta_records}')::int8 <> 0
                OR cache_state #>> '{native_semantic_delta,present}' <> 'true'
                OR cache_state #>> '{native_semantic_delta,valid}' <> 'true'
                OR (cache_state #>> '{native_semantic_delta,bytes}')::int8
                    <> 9000
                OR cache_state #>> '{native_semantic_debt,log_present}'
                    <> 'false'
                OR cache_state #>> '{native_semantic_tombstone,present}'
                    <> 'false' THEN
                RAISE EXCEPTION
                    'online rebuild left invalid native state: %',
                    cache_state;
            END IF;
            IF encode(
                ii42_index_native_semantic_delta_load(
                    'docs_ii42_idx'::regclass
                ),
                'hex'
            ) <> payload_hex THEN
                RAISE EXCEPTION
                    'native semantic payload changed after online rebuild';
            END IF;

            SELECT count(*)
            INTO found
            FROM ii42_query_tokens(
                'docs_ii42_idx'::regclass,
                ARRAY['online_rebuild_counter_only_1_c4ca4238a0b923820dcc509a6f75849b'],
                10,
                NULL
            ) h
            JOIN docs d ON d.ctid = h.ctid
            WHERE d.id = 13001;
            IF found <> 1 THEN
                RAISE EXCEPTION
                    'online rebuild lost oversized inserted doc: found %',
                    found;
            END IF;

            PERFORM ii42_index_native_semantic_delta_store(
                'docs_ii42_idx'::regclass,
                decode(repeat('78', 9000), 'hex'),
                10
            );
        END;
        $$;
        SELECT ii42_index_native_semantic_delta_status(
            'docs_ii42_idx'::regclass
        );
        ''',
    )


def main() -> int:
    args = parse_args()
    tempdir = Path(tempfile.mkdtemp(prefix='ii42_native_semantic_'))
    pgdata = tempdir / 'pgdata'
    port = free_port()

    try:
        init_cluster(args, pgdata, port)
        setup_index(args, pgdata, port)
        dml_lifecycle_status = verify_mutable_dml_lifecycle_matrix(
            args,
            pgdata,
            port,
        )
        stored_status = verify_store_and_load(args, pgdata, port)
        debt_log_status = verify_native_debt_log_pages(args, pgdata, port)
        tombstone_status = verify_native_tombstone_pages(args, pgdata, port)
        crash_restart_cluster(args, pgdata)
        crash_status = verify_crash_recovery(args, pgdata, port)
        debt_log_crash_status = verify_native_debt_log_crash_recovery(
            args,
            pgdata,
            port,
        )
        tombstone_crash_status = verify_native_tombstone_crash_recovery(
            args,
            pgdata,
            port,
        )
        shrink_crash_status = verify_shrink_crash_recovery(
            args,
            pgdata,
            port,
        )
        shrink_restore_status = restore_large_native_payload(
            args,
            pgdata,
            port,
        )
        vacuum_status = verify_vacuum_preserves_native_payload(
            args,
            pgdata,
            port,
        )
        preload_status = verify_preload_warms_native_payload(
            args,
            pgdata,
            port,
        )
        clear_crash_status = verify_clear_crash_recovery(
            args,
            pgdata,
            port,
        )
        restore_status = restore_large_native_payload(
            args,
            pgdata,
            port,
        )
        fold_status = verify_lightweight_fold_preserves_native_payload(
            args,
            pgdata,
            port,
        )
        relocation_fold_status = verify_delta_relocation_after_native_tail(
            args,
            pgdata,
            port,
        )
        repeated_lifecycle_status = verify_repeated_native_tail_lifecycle(
            args,
            pgdata,
            port,
        )
        online_rebuild_status = verify_online_rebuild_validates_native_tail(
            args,
            pgdata,
            port,
        )
        stop_cluster(args, pgdata)
        start_cluster(args, pgdata)
        final_status = verify_restart_and_refresh(args, pgdata, port)
        reindex_status = verify_reindex_clears_native_payload(
            args,
            pgdata,
            port,
        )
        raw_lock_status = verify_raw_page_primitives_respect_maintenance_lock(
            args,
            pgdata,
            port,
        )
        print('stored_status=' + stored_status)
        print('dml_lifecycle_status=' + dml_lifecycle_status)
        print('debt_log_status=' + debt_log_status)
        print('tombstone_status=' + tombstone_status)
        print('crash_status=' + crash_status)
        print('debt_log_crash_status=' + debt_log_crash_status)
        print('tombstone_crash_status=' + tombstone_crash_status)
        print('shrink_crash_status=' + shrink_crash_status)
        print('shrink_restore_status=' + shrink_restore_status)
        print('vacuum_status=' + vacuum_status)
        print('preload_status=' + preload_status)
        print('clear_crash_status=' + clear_crash_status)
        print('restore_status=' + restore_status)
        print('fold_status=' + fold_status)
        print('relocation_fold_status=' + relocation_fold_status)
        print('repeated_lifecycle_status=' + repeated_lifecycle_status)
        print('online_rebuild_status=' + online_rebuild_status)
        print('final_status=' + final_status)
        print('reindex_status=' + reindex_status)
        print('raw_lock_status=' + raw_lock_status)
        return 0
    finally:
        stop_cluster(args, pgdata)
        if args.keep:
            print(f'kept {tempdir}')
        else:
            shutil.rmtree(tempdir, ignore_errors=True)


if __name__ == '__main__':
    raise SystemExit(main())

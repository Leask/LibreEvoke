#!/usr/bin/env python3

from __future__ import annotations

import argparse
import socket
import subprocess
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Test the ii42 0.1.0 to 0.1.1 extension upgrade.',
    )
    parser.add_argument(
        '--pg-bin',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='Directory containing initdb, pg_ctl, and psql.',
    )
    return parser.parse_args()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])


def run(
    command: list[str],
    *,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        input=input_text,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr)
        result.check_returncode()
    return result


def upgrade_sql() -> str:
    return r'''
        CREATE SCHEMA ext;
        CREATE EXTENSION ii42
            WITH SCHEMA ext
            VERSION '0.1.0';

        DO $$
        BEGIN
            IF (
                SELECT extversion <> '0.1.0'
                FROM pg_extension
                WHERE extname = 'ii42'
            ) THEN
                RAISE EXCEPTION 'unexpected initial extension version';
            END IF;
            IF to_regprocedure(
                'ext.ii42_index_model_delta_status(regclass)'
            ) IS NOT NULL THEN
                RAISE EXCEPTION '0.1.1 API exists before upgrade';
            END IF;
        END;
        $$;

        ALTER EXTENSION ii42 UPDATE TO '0.1.1';
        SET search_path = ext, public, pg_catalog;

        DO $$
        DECLARE
            extension_oid oid;
            function_oid oid;
            required_signature text;
        BEGIN
            SELECT oid
            INTO extension_oid
            FROM pg_extension
            WHERE extname = 'ii42'
              AND extversion = '0.1.1';
            IF extension_oid IS NULL THEN
                RAISE EXCEPTION 'extension did not reach 0.1.1';
            END IF;

            FOREACH required_signature IN ARRAY ARRAY[
                'ext.ii42_index_model_delta_status(regclass)',
                'ext.ii42_model_mutable_identity_create_table(text,text)',
                'ext.ii42_evidence_atom_query_relation_delta('
                    || 'regclass,text,bigint,integer[],real[],integer)',
                'ext.ii42_model_search(regclass,text,integer,tid[])',
                'ext.ii42_model_mutable_contract_status(regclass)',
                'ext.ii42_model_drop_index(regclass)'
            ]
            LOOP
                function_oid := to_regprocedure(required_signature);
                IF function_oid IS NULL THEN
                    RAISE EXCEPTION
                        'required API was not installed: %',
                        required_signature;
                END IF;
                IF NOT EXISTS (
                    SELECT 1
                    FROM pg_depend
                    WHERE classid = 'pg_proc'::regclass
                      AND objid = function_oid
                      AND refclassid = 'pg_extension'::regclass
                      AND refobjid = extension_oid
                      AND deptype = 'e'
                ) THEN
                    RAISE EXCEPTION
                        'required API is not an extension member: %',
                        required_signature;
                END IF;
            END LOOP;
        END;
        $$;

        CREATE TABLE docs (
            id text PRIMARY KEY,
            body text NOT NULL
        );
        INSERT INTO docs VALUES ('one', 'upgrade lifecycle sentinel');
        CREATE INDEX docs_idx ON docs USING ii42 (body);

        DO $$
        DECLARE
            status jsonb;
        BEGIN
            status := ii42_index_model_delta_status(
                'docs_idx'::regclass
            );
            IF status->>'reason' <> 'absent' THEN
                RAISE EXCEPTION 'unexpected model delta status: %', status;
            END IF;
        END;
        $$;
    '''


def main() -> None:
    args = parse_args()
    pg_bin = Path(args.pg_bin)
    port = free_port()
    with tempfile.TemporaryDirectory(prefix='ii42_upgrade_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        run([
            str(pg_bin / 'initdb'),
            '-D',
            str(data_dir),
            '-A',
            'trust',
        ])
        with (data_dir / 'postgresql.conf').open(
            'a',
            encoding='utf-8',
        ) as handle:
            handle.write("\nshared_preload_libraries = 'ii42'\n")
            handle.write("listen_addresses = ''\n")

        started = False
        try:
            run([
                str(pg_bin / 'pg_ctl'),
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
            run(
                [
                    str(pg_bin / 'psql'),
                    '-X',
                    '-v',
                    'ON_ERROR_STOP=1',
                    '-h',
                    str(socket_dir),
                    '-p',
                    str(port),
                    '-d',
                    'postgres',
                ],
                input_text=upgrade_sql(),
            )
        finally:
            if started:
                run([
                    str(pg_bin / 'pg_ctl'),
                    '-D',
                    str(data_dir),
                    'stop',
                    '-m',
                    'fast',
                    '-w',
                ])
    print('extension 0.1.0 to 0.1.1 upgrade smoke passed')


if __name__ == '__main__':
    main()

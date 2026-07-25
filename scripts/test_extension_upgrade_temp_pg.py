#!/usr/bin/env python3
"""Test the released 0.1.2 catalog upgrade to the unified 0.2.0 surface."""

from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--pg-bin',
        default=Path('/opt/homebrew/opt/postgresql@18/bin'),
        type=Path,
    )
    return parser.parse_args()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(('127.0.0.1', 0))
        return int(listener.getsockname()[1])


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
        SELECT current_setting('extension_control_path');
        SELECT default_version, comment
        FROM pg_available_extensions
        WHERE name = 'ii42';

        CREATE SCHEMA ext;
        CREATE EXTENSION ii42
            WITH SCHEMA ext
            VERSION '0.1.2';
        SET search_path = ext, public, pg_catalog;

        SELECT
            n.nspname,
            p.proname,
            pg_get_function_identity_arguments(p.oid)
        FROM pg_proc AS p
        JOIN pg_namespace AS n ON n.oid = p.pronamespace
        WHERE n.nspname = 'ext'
          AND p.proname LIKE '%batch%'
        ORDER BY p.proname;

        DO $$
        BEGIN
            IF (
                SELECT extversion <> '0.1.2'
                FROM pg_extension
                WHERE extname = 'ii42'
            ) THEN
                RAISE EXCEPTION 'unexpected initial extension version';
            END IF;
            IF to_regprocedure(
                'ext.ii42_encode_document_batch_internal(regclass,text[])'
            ) IS NOT NULL THEN
                RAISE EXCEPTION '0.2.0 batch API exists before upgrade';
            END IF;
        END;
        $$;

        CREATE TABLE docs (
            id integer PRIMARY KEY,
            body text NOT NULL
        );
        INSERT INTO docs VALUES
            (1, 'semantic retrieval lifecycle'),
            (2, 'lexical posting lifecycle'),
            (3, 'unrelated document');
        CREATE INDEX docs_idx ON docs USING ii42 (body);

        CREATE TEMP TABLE before_upgrade AS
        SELECT
            c.oid AS index_oid,
            pg_relation_filenode(c.oid) AS relfilenode,
            (
                SELECT jsonb_agg(
                    jsonb_build_array(hit.ctid::text, hit.score)
                    ORDER BY hit.score DESC, hit.ctid
                )
                FROM ext.ii42_search(
                    'docs_idx'::regclass,
                    'retrieval lifecycle',
                    3
                ) AS hit
            ) AS results
        FROM pg_class AS c
        WHERE c.oid = 'docs_idx'::regclass;

        ALTER EXTENSION ii42 UPDATE TO '0.2.0';
        SET search_path = ext, public, pg_catalog;

        DO $$
        DECLARE
            extension_oid oid;
            function_oid oid;
            required_signature text;
            restricted_signature text;
            public_can_execute boolean;
            before_row before_upgrade%ROWTYPE;
            after_oid oid;
            after_relfilenode oid;
            after_results jsonb;
        BEGIN
            SELECT oid
            INTO extension_oid
            FROM pg_extension
            WHERE extname = 'ii42'
              AND extversion = '0.2.0';
            IF extension_oid IS NULL THEN
                RAISE EXCEPTION 'extension did not reach 0.2.0';
            END IF;

            FOREACH required_signature IN ARRAY ARRAY[
                'ext.ii42_runtime_service_document_atoms_batch(text,text[])',
                'ext.ii42_encode_document_batch_internal(regclass,text[])'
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

            function_oid := to_regprocedure(
                'ext.ii42_search('
                || 'regclass,text,integer,real[],boolean,text[],boolean,boolean'
                || ')'
            );
            IF function_oid IS NULL OR NOT (
                SELECT prosecdef
                FROM pg_proc
                WHERE oid = function_oid
            ) THEN
                RAISE EXCEPTION
                    'upgraded ii42_search is not SECURITY DEFINER';
            END IF;

            FOREACH restricted_signature IN ARRAY ARRAY[
                'ext.ii42_encode_text_internal(regclass,text)',
                'ext.ii42_encode_document_batch_internal(regclass,text[])',
                'ext.ii42_index_semantic_query_internal('
                    || 'regclass,integer[],real[],integer)',
                'ext.ii42_search_semantic_internal(regclass,text,integer)'
            ]
            LOOP
                function_oid := to_regprocedure(restricted_signature);
                IF function_oid IS NULL THEN
                    RAISE EXCEPTION
                        'upgraded internal function is missing: %',
                        restricted_signature;
                END IF;
                SELECT EXISTS (
                    SELECT 1
                    FROM aclexplode(
                        COALESCE(
                            procedure.proacl,
                            acldefault('f', procedure.proowner)
                        )
                    ) AS privilege
                    WHERE privilege.grantee = 0
                      AND privilege.privilege_type = 'EXECUTE'
                )
                INTO public_can_execute
                FROM pg_proc AS procedure
                WHERE procedure.oid = function_oid;
                IF public_can_execute THEN
                    RAISE EXCEPTION
                        'PUBLIC can execute upgraded internal function %',
                        restricted_signature;
                END IF;
            END LOOP;

            SELECT *
            INTO STRICT before_row
            FROM before_upgrade;
            SELECT
                c.oid,
                pg_relation_filenode(c.oid)
            INTO STRICT after_oid, after_relfilenode
            FROM pg_class AS c
            WHERE c.oid = 'docs_idx'::regclass;
            SELECT jsonb_agg(
                jsonb_build_array(hit.ctid::text, hit.score)
                ORDER BY hit.score DESC, hit.ctid
            )
            INTO after_results
            FROM ext.ii42_search(
                'docs_idx'::regclass,
                'retrieval lifecycle',
                3
            ) AS hit;
            IF before_row.index_oid <> after_oid
                OR before_row.relfilenode <> after_relfilenode
                OR before_row.results IS DISTINCT FROM after_results
            THEN
                RAISE EXCEPTION
                    'upgrade changed the physical index or ranked results';
            END IF;
        END;
        $$;
    '''


def catalog_fingerprint_sql() -> str:
    return r'''
        WITH extension AS (
            SELECT oid
            FROM pg_extension
            WHERE extname = 'ii42'
              AND extversion = '0.2.0'
        ),
        members AS (
            SELECT jsonb_build_object(
                'type', identified.type,
                'schema', identified.schema,
                'name', identified.name,
                'identity', identified.identity
            ) AS value
            FROM pg_depend AS dependency
            CROSS JOIN LATERAL pg_identify_object(
                dependency.classid,
                dependency.objid,
                dependency.objsubid
            ) AS identified
            WHERE dependency.refclassid = 'pg_extension'::regclass
              AND dependency.refobjid = (SELECT oid FROM extension)
              AND dependency.deptype = 'e'
        ),
        functions AS (
            SELECT jsonb_build_object(
                'identity',
                    format(
                        '%I.%I(%s)',
                        namespace.nspname,
                        procedure.proname,
                        pg_get_function_identity_arguments(procedure.oid)
                    ),
                'result', pg_get_function_result(procedure.oid),
                'language', language.lanname,
                'kind', procedure.prokind,
                'volatility', procedure.provolatile,
                'strict', procedure.proisstrict,
                'security_definer', procedure.prosecdef,
                'parallel', procedure.proparallel,
                'config', procedure.proconfig,
                'acl', procedure.proacl::text,
                'definition', pg_get_functiondef(procedure.oid),
                'comment',
                    obj_description(procedure.oid, 'pg_proc')
            ) AS value
            FROM pg_proc AS procedure
            JOIN pg_namespace AS namespace
              ON namespace.oid = procedure.pronamespace
            JOIN pg_language AS language
              ON language.oid = procedure.prolang
            JOIN pg_depend AS dependency
              ON dependency.classid = 'pg_proc'::regclass
             AND dependency.objid = procedure.oid
             AND dependency.refclassid = 'pg_extension'::regclass
             AND dependency.refobjid = (SELECT oid FROM extension)
             AND dependency.deptype = 'e'
        )
        SELECT jsonb_build_object(
            'members',
                (
                    SELECT jsonb_agg(value ORDER BY value::text)
                    FROM members
                ),
            'functions',
                (
                    SELECT jsonb_agg(value ORDER BY value::text)
                    FROM functions
                )
        )::text;
    '''


def stage_extension_scripts(extension_dir: Path) -> None:
    extension_dir.mkdir()
    for name in (
        'ii42.control',
        'sql/ii42--0.1.2.sql',
        'sql/ii42--0.2.0.sql',
        'sql/ii42--0.1.2--0.2.0.sql',
    ):
        source = REPO_ROOT / name
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, extension_dir / source.name)
    control_path = extension_dir / 'ii42.control'
    control = control_path.read_text(encoding='utf-8')
    control = control.replace(
        "comment = 'ii42 unified sparse search extension for PostgreSQL'",
        "comment = 'ii42 upgrade fixture'",
    )
    control_path.write_text(control, encoding='utf-8')


def main() -> int:
    args = parse_args()
    port = free_port()
    with tempfile.TemporaryDirectory(prefix='ii42-upgrade-') as temp_dir:
        root = Path(temp_dir)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        extension_dir = root / 'extension'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        stage_extension_scripts(extension_dir)
        run([
            str(args.pg_bin / 'initdb'),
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
            handle.write(
                "extension_control_path = "
                f"'{extension_dir.parent}'\n"
            )

        started = False
        try:
            run([
                str(args.pg_bin / 'pg_ctl'),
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
                    str(args.pg_bin / 'psql'),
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
            run(
                [
                    str(args.pg_bin / 'psql'),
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
                input_text='CREATE DATABASE ii42_fresh;\n',
            )
            run(
                [
                    str(args.pg_bin / 'psql'),
                    '-X',
                    '-v',
                    'ON_ERROR_STOP=1',
                    '-h',
                    str(socket_dir),
                    '-p',
                    str(port),
                    '-d',
                    'ii42_fresh',
                ],
                input_text=(
                    'CREATE SCHEMA ext;\n'
                    'CREATE EXTENSION ii42 WITH SCHEMA ext '
                    "VERSION '0.2.0';\n"
                ),
            )
            fingerprints = []
            for database in ('postgres', 'ii42_fresh'):
                result = run(
                    [
                        str(args.pg_bin / 'psql'),
                        '-X',
                        '-A',
                        '-t',
                        '-v',
                        'ON_ERROR_STOP=1',
                        '-h',
                        str(socket_dir),
                        '-p',
                        str(port),
                        '-d',
                        database,
                    ],
                    input_text=catalog_fingerprint_sql(),
                )
                fingerprints.append(result.stdout.strip())
            if fingerprints[0] != fingerprints[1]:
                raise RuntimeError(
                    'upgraded and fresh 0.2.0 catalogs differ'
                )
        finally:
            if started:
                run([
                    str(args.pg_bin / 'pg_ctl'),
                    '-D',
                    str(data_dir),
                    'stop',
                    '-m',
                    'fast',
                    '-w',
                ])
    print('extension 0.1.2 to 0.2.0 upgrade smoke passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

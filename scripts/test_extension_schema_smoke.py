from __future__ import annotations

import argparse
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
DB_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
VERSION_RE = re.compile(r"^default_version = '([^']+)'$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run non-public extension schema wrapper smoke tests.'
    )
    parser.add_argument('--psql', default='psql')
    parser.add_argument('--admin-db', default='postgres')
    parser.add_argument('--host')
    parser.add_argument('--port', type=int)
    parser.add_argument('--user')
    parser.add_argument(
        '--pg-bin',
        type=Path,
        help=(
            'Start an isolated PostgreSQL cluster with binaries from this '
            'directory instead of using an existing server.'
        ),
    )
    parser.add_argument('--fresh-db', default='ii42_schema_fresh_smoke')
    parser.add_argument(
        '--relocate-db',
        default='ii42_schema_relocate_smoke',
    )
    parser.add_argument(
        '--pinned-version-db',
        default='ii42_schema_pinned_version_smoke',
    )
    return parser.parse_args()


def psql_cmd(args: argparse.Namespace, dbname: str) -> list[str]:
    command = [
        args.psql,
        '-X',
        '-d',
        dbname,
        '-v',
        'ON_ERROR_STOP=1',
    ]
    if args.host is not None:
        command.extend(['-h', args.host])
    if args.port is not None:
        command.extend(['-p', str(args.port)])
    if args.user is not None:
        command.extend(['-U', args.user])
    return command


def run_psql(args: argparse.Namespace, dbname: str, sql: str) -> str:
    result = subprocess.run(
        psql_cmd(args, dbname),
        input=sql,
        text=True,
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        result.check_returncode()
    return result.stdout.strip()


def read_extension_version() -> str:
    for line in (REPO_ROOT / 'ii42.control').read_text().splitlines():
        match = VERSION_RE.match(line)
        if match is not None:
            return match.group(1)
    raise RuntimeError('could not read default_version from ii42.control')


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])


def run_command(command: list[str | Path]) -> None:
    result = subprocess.run(
        [str(item) for item in command],
        cwd=REPO_ROOT,
        text=True,
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        result.check_returncode()


def validate_database_name(dbname: str) -> None:
    if DB_NAME_RE.fullmatch(dbname) is None:
        raise ValueError(f'unsafe database name for smoke test: {dbname}')


def reset_database(args: argparse.Namespace, dbname: str) -> None:
    validate_database_name(dbname)
    run_psql(
        args,
        args.admin_db,
        f'''
        SELECT pg_terminate_backend(pid)
        FROM pg_stat_activity
        WHERE datname = '{dbname}'
          AND pid <> pg_backend_pid();
        DROP DATABASE IF EXISTS {dbname};
        CREATE DATABASE {dbname} TEMPLATE template0;
        ''',
    )


def drop_database(args: argparse.Namespace, dbname: str) -> None:
    validate_database_name(dbname)
    run_psql(
        args,
        args.admin_db,
        f'''
        SELECT pg_terminate_backend(pid)
        FROM pg_stat_activity
        WHERE datname = '{dbname}'
          AND pid <> pg_backend_pid();
        DROP DATABASE IF EXISTS {dbname};
        ''',
    )


def wrapper_smoke_sql(version_sql: str, upgrade_sql: str = '') -> str:
    return f'''
    CREATE SCHEMA ext;
    CREATE EXTENSION ii42 WITH SCHEMA ext {version_sql};
    {upgrade_sql}

    DO $$
    DECLARE
        removed_function_count integer;
        removed_type_count integer;
    BEGIN
        SELECT count(*)
        INTO removed_function_count
        FROM pg_proc p
        JOIN pg_namespace n
            ON n.oid = p.pronamespace
        WHERE n.nspname = 'ext'
          AND p.proname IN (
            'ii42_build_ids',
            'ii42_build_tokens',
            'ii42_describe',
            'ii42_from_bytea',
            'ii42_field_queries',
            'ii42_field_query',
            'ii42_fuse',
            'ii42_fuse_results',
            'ii42_hybrid_check_direction',
            'ii42_hybrid_check_fusion',
            'ii42_hybrid_check_normalizer',
            'ii42_hybrid_fuse_candidates_sql_reference',
            'ii42_bytea_sha256',
            'ii42_evidence_atom_build_compact_generation',
            'ii42_evidence_atom_build_compact_generation_from_table',
            'ii42_evidence_atom_build_generation',
            'ii42_evidence_atom_build_generation_from_table',
            'ii42_evidence_atom_dump_docs',
            'ii42_evidence_atom_dump_docs_with_ids',
            'ii42_evidence_atom_profile',
            'ii42_evidence_atom_query',
            'ii42_evidence_atom_query_by_id',
            'ii42_evidence_atom_query_by_id_with_ids',
            'ii42_evidence_atom_query_relation_delta',
            'ii42_evidence_atom_table_status',
            'ii42_evidence_atom_validate',
            'ii42_index_describe',
            'ii42_index_maintenance_policy',
            'ii42_index_maintenance_policy_details',
            'ii42_index_maintenance_policy_recommend',
            'ii42_index_maintenance_state',
            'ii42_index_value',
            'ii42_match_query_tokens',
            'ii42_num_docs',
            'ii42_recommend_maintenance_policy',
            'ii42_hits',
            'ii42_query_hits',
            'ii42_search_field_queries',
            'ii42_search_ids',
            'ii42_search_ids_result',
            'ii42_search_indexes',
            'ii42_search_prepared_query',
            'ii42_search_prepared_query_result',
            'ii42_search_query',
            'ii42_search_query_result',
            'ii42_search_query_result_cfg',
            'ii42_search_result',
            'ii42_search_tokens',
            'ii42_search_tokens_result',
            'ii42_search_weighted_queries',
            'ii42_score_query_tokens',
            'ii42_to_bytea',
            'ii42_topk_ids',
            'ii42_topk_tokens',
            'ii42_unified_payload_query',
            'ii42_unified_payload_query_by_id',
            'ii42_vocab_size',
            'ii42_weighted_queries',
            'ii42_weighted_query'
          );

        IF removed_function_count <> 0 THEN
            RAISE EXCEPTION
                'removed API functions are still visible: %',
                removed_function_count;
        END IF;

        SELECT count(*)
        INTO removed_type_count
        FROM pg_type t
        JOIN pg_namespace n
            ON n.oid = t.typnamespace
        WHERE n.nspname = 'ext'
          AND t.typname IN (
            'ii42_field_query',
            'ii42_result',
            'ii42_result_field_query',
            'ii42_result_weighted_query',
            'ii42_weighted_query'
          );

        IF removed_type_count <> 0 THEN
            RAISE EXCEPTION 'removed result type is still visible';
        END IF;

        SELECT count(*)
        INTO removed_function_count
        FROM pg_proc p
        JOIN pg_namespace n
            ON n.oid = p.pronamespace
        WHERE n.nspname = 'ext'
          AND p.proname = 'ii42_query'
          AND pg_get_function_identity_arguments(p.oid)
              = 'regclass, text, boolean, text[], boolean, boolean';

        IF removed_function_count <> 0 THEN
            RAISE EXCEPTION 'old prepared-query builder is still visible';
        END IF;
    END;
    $$;

    CREATE TABLE public.docs (
        id serial PRIMARY KEY,
        body text,
        title varchar,
        tokens text[]
    );

    INSERT INTO public.docs (body, title, tokens) VALUES
        ('alpha beta gamma', 'alpha title', ARRAY['alpha', 'beta']),
        ('beta gamma delta', 'beta title', ARRAY['beta', 'gamma']),
        ('theta lambda', 'theta title', ARRAY['theta']);

    SET search_path = ext, public;
    CREATE INDEX docs_body_idx ON public.docs USING ii42 (body);
    CREATE INDEX docs_title_idx ON public.docs USING ii42 (title);
    CREATE INDEX docs_tokens_idx ON public.docs USING ii42 (tokens);

    DO $$
    DECLARE
        exposed_diagnostics text[];
        exposed_result_routes text[];
        function_oid oid;
        function_signature text;
        public_can_execute boolean;
    BEGIN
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
                'ii42_search must be the SECURITY DEFINER product boundary';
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
        IF NOT public_can_execute THEN
            RAISE EXCEPTION 'PUBLIC cannot execute ii42_search';
        END IF;

        FOREACH function_signature IN ARRAY ARRAY[
            'ext.ii42_encode_text_internal(regclass,text)',
            'ext.ii42_encode_document_batch_internal(regclass,text[])',
            'ext.ii42_index_semantic_query_internal('
                || 'regclass,integer[],real[],integer)',
            'ext.ii42_search_semantic_internal(regclass,text,integer)'
        ]
        LOOP
            function_oid := to_regprocedure(function_signature);
            IF function_oid IS NULL THEN
                RAISE EXCEPTION
                    'required internal function is missing: %',
                    function_signature;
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
                    'PUBLIC can execute internal function %',
                    function_signature;
            END IF;
        END LOOP;

        SELECT array_agg(
            procedure.oid::regprocedure::text
            ORDER BY procedure.oid::regprocedure::text
        )
        INTO exposed_diagnostics
        FROM pg_proc AS procedure
        JOIN pg_namespace AS namespace
          ON namespace.oid = procedure.pronamespace
        WHERE namespace.nspname = 'ext'
          AND procedure.proname = ANY (ARRAY[
              'ii42_query_ids',
              'ii42_query_tokens',
              'ii42_field_aware_query_tokens',
              'ii42_field_aware_query',
              'ii42_query',
              'ii42_prepared_query',
              'ii42_ranked_query',
              'ii42_fusion_weighted_query',
              'ii42_fusion_weighted_queries',
              'ii42_fusion_field_query',
              'ii42_fusion_field_queries',
              'ii42_query_prepared',
              'ii42_filter_query',
              'ii42_order_tokens',
              'ii42_op_match_prepared_query',
              'ii42_op_match_prepared_query_scalar',
              'ii42_match_prepared_query',
              'ii42_match_query',
              'ii42_score_prepared_query',
              'ii42_score_query',
              'ii42_fusion',
              'ii42_fusion_query',
              'ii42_fusion_query_fields',
              'ii42_fusion_query_weighted',
              'ii42_hybrid_candidate',
              'ii42_hybrid_bm25_candidate',
              'ii42_hybrid_vector_candidate',
              'ii42_hybrid_bm25_candidates',
              'ii42_hybrid_fuse_candidates'
          ])
          AND EXISTS (
              SELECT 1
              FROM aclexplode(
                  COALESCE(
                      procedure.proacl,
                      acldefault('f', procedure.proowner)
                  )
              ) AS privilege
              WHERE privilege.grantee = 0
                AND privilege.privilege_type = 'EXECUTE'
          );
        IF exposed_diagnostics IS NOT NULL THEN
            RAISE EXCEPTION
                'PUBLIC can execute diagnostic query functions: %',
                exposed_diagnostics;
        END IF;

        SELECT array_agg(
            procedure.oid::regprocedure::text
            ORDER BY procedure.oid::regprocedure::text
        )
        INTO exposed_result_routes
        FROM pg_proc AS procedure
        JOIN pg_namespace AS namespace
          ON namespace.oid = procedure.pronamespace
        JOIN pg_type AS result_type
          ON result_type.oid = procedure.prorettype
        WHERE namespace.nspname = 'ext'
          AND procedure.proretset
          AND result_type.typnamespace = namespace.oid
          AND result_type.typname = ANY (ARRAY[
              'ii42_result_hit',
              'ii42_result_hybrid_candidate',
              'ii42_result_hybrid_hit'
          ])
          AND procedure.proname <> 'ii42_search'
          AND EXISTS (
              SELECT 1
              FROM aclexplode(
                  COALESCE(
                      procedure.proacl,
                      acldefault('f', procedure.proowner)
                  )
              ) AS privilege
              WHERE privilege.grantee = 0
                AND privilege.privilege_type = 'EXECUTE'
          );
        IF exposed_result_routes IS NOT NULL THEN
            RAISE EXCEPTION
                'PUBLIC can execute alternate top-k result routes: %',
                exposed_result_routes;
        END IF;
    END;
    $$;

    CREATE ROLE ii42_schema_app;
    GRANT USAGE ON SCHEMA ext TO ii42_schema_app;
    GRANT SELECT ON public.docs TO ii42_schema_app;
    SET ROLE ii42_schema_app;
    SELECT count(*)
    FROM ext.ii42_search(
        'public.docs_body_idx'::regclass,
        'alpha',
        2
    );
    SELECT count(*)
    FROM public.docs
    WHERE body OPERATOR(ext.@@) 'alpha';
    RESET ROLE;
    DROP OWNED BY ii42_schema_app;
    DROP ROLE ii42_schema_app;

    SET search_path = pg_catalog;

    SELECT count(*)
    FROM ext.ii42_ranked_query(
        'public.docs_body_idx'::regclass,
        'alpha',
        2
    ) q;

    SELECT count(*)
    FROM ext.ii42_fusion_query_weighted(
        ARRAY[
            ext.ii42_fusion_weighted_query(
                'public.docs_body_idx'::regclass,
                'alpha',
                2.0
            ),
            ext.ii42_fusion_weighted_query(
                'public.docs_title_idx'::regclass,
                'alpha',
                1.0
            )
        ]::ext.ii42_result_fusion_weighted_query[],
        2,
        10,
        NULL
    ) r;

    SELECT count(*)
    FROM ext.ii42_search(
        'public.docs_body_idx'::regclass,
        'alpha',
        2
    ) r;

    SELECT ext.ii42_runtime_contract();

    SELECT count(*)
    FROM ext.ii42_hybrid_fuse_candidates(
        ARRAY[
            ext.ii42_hybrid_bm25_candidate(
                'body',
                '(0,1)'::tid,
                1.0,
                1,
                2.0
            ),
            ext.ii42_hybrid_vector_candidate(
                'embedding',
                '(0,1)'::tid,
                0.2,
                1,
                1.0,
                'minmax'
            ),
            ext.ii42_hybrid_vector_candidate(
                'embedding',
                '(0,2)'::tid,
                0.4,
                2,
                1.0,
                'minmax'
            )
        ]::ext.ii42_result_hybrid_candidate[],
        2,
        'score'
    ) h;

    SELECT count(*)
    FROM public.docs
    WHERE body OPERATOR(ext.@@) 'alpha';

    SET search_path = public, pg_catalog;

    DO $$
    DECLARE
        explain_result jsonb;
    BEGIN
        explain_result := ext.ii42_fast_path_explain(
            'public.docs_body_idx'::regclass,
            $q$SELECT *
              FROM docs
              WHERE body OPERATOR(ext.@@) 'alpha'$q$
        );
        IF NOT explain_result ? 'used_ii42_index' THEN
            RAISE EXCEPTION
                'ii42_fast_path_explain returned unexpected JSON: %',
                explain_result;
        END IF;
    END;
    $$;

    DO $$
    DECLARE
        drop_result jsonb;
    BEGIN
        drop_result := ext.ii42_index_drop(
            'public.docs_tokens_idx'::regclass
        );
        IF drop_result->'payloads_dropped' IS DISTINCT FROM
                '["bm25s", "mutable_delta", "tombstones"]'::jsonb
            OR to_regclass('public.docs_tokens_idx') IS NOT NULL THEN
            RAISE EXCEPTION
                'ii42_index_drop returned incomplete payload metadata: %',
                drop_result;
        END IF;
    END;
    $$;
    '''


def run_case(
    args: argparse.Namespace,
    dbname: str,
    version_sql: str,
    upgrade_sql: str = '',
) -> None:
    reset_database(args, dbname)
    try:
        run_psql(args, dbname, wrapper_smoke_sql(version_sql, upgrade_sql))
    finally:
        drop_database(args, dbname)


def run_relocation_guard(args: argparse.Namespace) -> None:
    reset_database(args, args.relocate_db)
    try:
        run_psql(
            args,
            args.relocate_db,
            '''
            CREATE SCHEMA ext;
            CREATE SCHEMA ext2;
            CREATE EXTENSION ii42 WITH SCHEMA ext;
            ''',
        )
        result = subprocess.run(
            psql_cmd(args, args.relocate_db),
            input='ALTER EXTENSION ii42 SET SCHEMA ext2;',
            text=True,
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
        )
        if result.returncode == 0:
            raise AssertionError(
                'ii42 unexpectedly allowed ALTER EXTENSION SET SCHEMA'
            )
        expected = 'extension "ii42" does not support SET SCHEMA'
        if expected not in result.stderr:
            raise AssertionError(
                'unexpected relocation error: '
                f'{result.stderr.strip()}'
            )
    finally:
        drop_database(args, args.relocate_db)


def run_all_cases(args: argparse.Namespace) -> None:
    current_version = read_extension_version()
    run_case(args, args.fresh_db, '')
    run_case(
        args,
        args.pinned_version_db,
        f"VERSION '{current_version}'",
    )
    run_relocation_guard(args)


def run_isolated(args: argparse.Namespace) -> None:
    if args.pg_bin is None:
        raise AssertionError('isolated schema smoke requires --pg-bin')

    initdb = args.pg_bin / 'initdb'
    pg_ctl = args.pg_bin / 'pg_ctl'
    psql = args.pg_bin / 'psql'
    for binary in (initdb, pg_ctl, psql):
        if not binary.is_file():
            raise FileNotFoundError(f'PostgreSQL binary is missing: {binary}')

    with tempfile.TemporaryDirectory(prefix='ii42_schema_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        port = free_port()
        started = False
        try:
            run_command(
                [
                    initdb,
                    '-D',
                    data_dir,
                    '-A',
                    'trust',
                    '-U',
                    'postgres',
                ]
            )
            with (data_dir / 'postgresql.conf').open(
                'a',
                encoding='utf-8',
            ) as handle:
                handle.write("\nlisten_addresses = ''\n")
                handle.write(
                    f"unix_socket_directories = '{socket_dir}'\n"
                )
                handle.write(f'port = {port}\n')
            run_command(
                [pg_ctl, '-D', data_dir, '-l', log_path, 'start', '-w']
            )
            started = True
            args.psql = str(psql)
            args.host = str(socket_dir)
            args.port = port
            args.user = 'postgres'
            run_all_cases(args)
        except Exception:
            if log_path.exists():
                print(log_path.read_text(encoding='utf-8'), file=sys.stderr)
            raise
        finally:
            if started:
                run_command([pg_ctl, '-D', data_dir, 'stop', '-m', 'fast'])


def main() -> None:
    args = parse_args()
    if args.pg_bin is None:
        run_all_cases(args)
    else:
        run_isolated(args)
    print('extension schema smoke passed')


if __name__ == '__main__':
    main()

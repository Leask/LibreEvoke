#!/usr/bin/env python3
"""Validate the direct ii42 catalog upgrade in an isolated PostgreSQL."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def version_key(version: str) -> tuple[int, int, int]:
    parts = version.split('.')
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise RuntimeError(f'invalid extension version: {version}')
    return tuple(int(part) for part in parts)


def extension_versions() -> tuple[str, str]:
    control = (REPO_ROOT / 'ii42.control').read_text(encoding='utf-8')
    match = re.search(
        r"^default_version\s*=\s*'([^']+)'\s*$",
        control,
        re.MULTILINE,
    )
    if match is None:
        raise RuntimeError('ii42.control lacks default_version')
    current = match.group(1)
    upgrades = sorted((REPO_ROOT / 'sql').glob(f'ii42--*--{current}.sql'))
    if not upgrades:
        raise RuntimeError(
            'expected at least one direct upgrade into the current version'
        )
    predecessors = []
    for upgrade in upgrades:
        upgrade_match = re.fullmatch(
            rf'ii42--(.+)--{re.escape(current)}\.sql',
            upgrade.name,
        )
        if upgrade_match is None:
            raise RuntimeError(f'invalid direct upgrade name: {upgrade.name}')
        predecessor = upgrade_match.group(1)
        predecessors.append((version_key(predecessor), predecessor))
    return current, max(predecessors)[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--pg-bin',
        default=Path('/opt/homebrew/opt/postgresql@18/bin'),
        type=Path,
    )
    parser.add_argument('--extension-libdir', type=Path)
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


def psql(
    pg_bin: Path,
    port: int,
    database: str,
    sql: str,
) -> str:
    result = run(
        [
            str(pg_bin / 'psql'),
            '-X',
            '-Atq',
            '-v',
            'ON_ERROR_STOP=1',
            '-p',
            str(port),
            '-d',
            database,
        ],
        input_text=sql,
    )
    return result.stdout.strip()


def catalog_rows_sql() -> str:
    return r'''
SELECT pg_catalog.json_agg(
    pg_catalog.json_build_array(
        procedure.proname,
        pg_catalog.pg_get_function_identity_arguments(procedure.oid),
        procedure.prosecdef,
        coalesce(procedure.proacl::text, '')
    )
    ORDER BY procedure.proname,
        pg_catalog.pg_get_function_identity_arguments(procedure.oid)
)::text
FROM pg_catalog.pg_proc AS procedure
JOIN pg_catalog.pg_depend AS dependency
  ON dependency.classid = 'pg_catalog.pg_proc'::regclass
 AND dependency.objid = procedure.oid
 AND dependency.refclassid = 'pg_catalog.pg_extension'::regclass
 AND dependency.deptype = 'e'
JOIN pg_catalog.pg_extension AS extension_object
  ON extension_object.oid = dependency.refobjid
WHERE extension_object.extname = 'ii42';
'''


def main() -> int:
    args = parse_args()
    current_version, previous_version = extension_versions()
    pg_bin = args.pg_bin.resolve()
    extension_libdir = (
        args.extension_libdir.resolve()
        if args.extension_libdir is not None
        else None
    )
    for command in ('initdb', 'pg_ctl', 'createdb', 'psql'):
        if not (pg_bin / command).is_file():
            raise RuntimeError(f'missing PostgreSQL command: {pg_bin / command}')
    if extension_libdir is not None and not extension_libdir.is_dir():
        raise RuntimeError(
            f'extension library directory is missing: {extension_libdir}'
        )

    current_sql = REPO_ROOT / f'sql/ii42--{current_version}.sql'
    upgrade_sql = REPO_ROOT / (
        f'sql/ii42--{previous_version}--{current_version}.sql'
    )
    if not current_sql.is_file() or not upgrade_sql.is_file():
        raise RuntimeError('current install or direct upgrade SQL is missing')

    with tempfile.TemporaryDirectory(prefix='ii42-catalog-upgrade-') as raw:
        root = Path(raw)
        data = root / 'data'
        extension_root = root / 'share'
        extension_dir = extension_root / 'extension'
        extension_dir.mkdir(parents=True)
        control = (REPO_ROOT / 'ii42.control').read_text(encoding='utf-8')
        (extension_dir / 'ii42.control').write_text(
            control,
            encoding='utf-8',
        )
        shutil.copy2(current_sql, extension_dir / current_sql.name)
        shutil.copy2(
            current_sql,
            extension_dir / f'ii42--{previous_version}.sql',
        )
        shutil.copy2(upgrade_sql, extension_dir / upgrade_sql.name)

        run(
            [
                str(pg_bin / 'initdb'),
                '-D',
                str(data),
                '--no-locale',
                '--encoding=UTF8',
                '--auth=trust',
            ]
        )
        port = free_port()
        log_path = root / 'postgres.log'
        with (data / 'postgresql.conf').open('a', encoding='utf-8') as handle:
            handle.write(f'port = {port}\n')
            handle.write("listen_addresses = '127.0.0.1'\n")
            handle.write(
                f"extension_control_path = '{extension_root}'\n"
            )
            if extension_libdir is not None:
                handle.write(
                    "dynamic_library_path = '"
                    f"{extension_libdir}:$libdir'\n"
                )
        run(
            [
                str(pg_bin / 'pg_ctl'),
                '-D',
                str(data),
                '-l',
                str(log_path),
                '-w',
                'start',
            ]
        )
        try:
            run([str(pg_bin / 'createdb'), '-p', str(port), 'upgraded'])
            run([str(pg_bin / 'createdb'), '-p', str(port), 'fresh'])
            available_versions = psql(
                pg_bin,
                port,
                'upgraded',
                """
SELECT version
FROM pg_catalog.pg_available_extension_versions
WHERE name = 'ii42'
ORDER BY version;
""",
            ).splitlines()
            for required_version in (previous_version, current_version):
                if required_version not in available_versions:
                    raise RuntimeError(
                        'staged ii42 version is unavailable: '
                        f'{required_version}; available={available_versions}'
                    )
            upgraded = psql(
                pg_bin,
                port,
                'upgraded',
                f'''
CREATE SCHEMA ext;
CREATE EXTENSION ii42 WITH SCHEMA ext VERSION '{previous_version}';
SET search_path = ext, public, pg_catalog;
ALTER EXTENSION ii42 DROP FUNCTION ext.ii42_search(
    regclass, text, tid[], int4
);
DROP FUNCTION ext.ii42_search(regclass, text, tid[], int4);
ALTER EXTENSION ii42 DROP FUNCTION ext.ii42_search(
    regclass, text, text[], real[], tid[], int4
);
DROP FUNCTION ext.ii42_search(
    regclass, text, text[], real[], tid[], int4
);
ALTER EXTENSION ii42 DROP FUNCTION ext.ii42_search(
    regclass, text, jsonb, int4
);
DROP FUNCTION ext.ii42_search(regclass, text, jsonb, int4);
ALTER EXTENSION ii42 DROP FUNCTION ext.ii42_search(
    regclass, text, text[], real[], jsonb, int4
);
DROP FUNCTION ext.ii42_search(
    regclass, text, text[], real[], jsonb, int4
);
CREATE TABLE docs(id integer PRIMARY KEY, body text NOT NULL);
INSERT INTO docs VALUES
    (1, 'semantic retrieval lifecycle'),
    (2, 'lexical posting lifecycle'),
    (3, 'unrelated document');
CREATE INDEX docs_idx ON docs USING ii42 (body);
CREATE TEMP TABLE before_upgrade AS
SELECT
    pg_catalog.pg_relation_filenode('docs_idx'::regclass) AS filenode,
    pg_catalog.jsonb_agg(
        pg_catalog.jsonb_build_array(hit.ctid::text, hit.score)
        ORDER BY hit.score DESC, hit.ctid
    ) AS results
FROM ext.ii42_search(
    'docs_idx'::regclass,
    'retrieval lifecycle',
    3
) AS hit;
ALTER EXTENSION ii42 UPDATE TO '{current_version}';
DO $$
DECLARE
    before_filenode oid;
    before_results jsonb;
    after_filenode oid;
    after_results jsonb;
    product_status jsonb;
    generation_audit jsonb;
BEGIN
    SELECT filenode, results
    INTO before_filenode, before_results
    FROM before_upgrade;
    SELECT
        pg_catalog.pg_relation_filenode('docs_idx'::regclass),
        pg_catalog.jsonb_agg(
            pg_catalog.jsonb_build_array(hit.ctid::text, hit.score)
            ORDER BY hit.score DESC, hit.ctid
        )
    INTO after_filenode, after_results
    FROM ext.ii42_search(
        'docs_idx'::regclass,
        'retrieval lifecycle',
        3
    ) AS hit;
    IF before_filenode IS DISTINCT FROM after_filenode THEN
        RAISE EXCEPTION 'catalog upgrade rebuilt the index';
    END IF;
    IF before_results IS DISTINCT FROM after_results THEN
        RAISE EXCEPTION 'catalog upgrade changed BM25 results';
    END IF;
    product_status := ext.ii42_index_status('docs_idx'::regclass);
    IF NOT COALESCE((product_status->>'query_ready')::boolean, false)
        OR COALESCE(
            (
                product_status#>>
                    '{{generation,diagnostics_complete}}'
            )::boolean,
            true
        )
        OR product_status#>>'{{generation,diagnostics_scope}}'
            IS DISTINCT FROM 'readiness'
        OR product_status#>'{{generation,primary,reachable_blocks}}'
            IS DISTINCT FROM 'null'::jsonb
    THEN
        RAISE EXCEPTION
            'catalog upgrade did not install bounded product status: %',
            product_status;
    END IF;
    generation_audit :=
        ext.ii42_index_generation_audit_internal('docs_idx'::regclass);
    IF NOT COALESCE((generation_audit->>'valid')::boolean, false)
        OR generation_audit#>'{{primary,reachable_blocks}}' IS NULL
        OR generation_audit#>'{{primary,reachable_blocks}}' = 'null'::jsonb
    THEN
        RAISE EXCEPTION
            'catalog upgrade lost explicit deep generation audit: %',
            generation_audit;
    END IF;
END;
$$;
SELECT pg_catalog.json_build_object(
    'version', (
        SELECT extversion FROM pg_catalog.pg_extension
        WHERE extname = 'ii42'
    )
)::text;
''',
            )
            fresh = psql(
                pg_bin,
                port,
                'fresh',
                f'''
CREATE SCHEMA ext;
CREATE EXTENSION ii42 WITH SCHEMA ext VERSION '{current_version}';
SELECT pg_catalog.json_build_object(
    'version', (
        SELECT extversion FROM pg_catalog.pg_extension
        WHERE extname = 'ii42'
    )
)::text;
''',
            )
            upgraded_state = json.loads(upgraded.splitlines()[-1])
            fresh_state = json.loads(fresh.splitlines()[-1])
            upgraded_catalog = json.loads(
                psql(pg_bin, port, 'upgraded', catalog_rows_sql())
            )
            fresh_catalog = json.loads(
                psql(pg_bin, port, 'fresh', catalog_rows_sql())
            )
            if (
                upgraded_state != fresh_state or
                upgraded_catalog != fresh_catalog
            ):
                upgraded_only = [
                    row for row in upgraded_catalog
                    if row not in fresh_catalog
                ]
                fresh_only = [
                    row for row in fresh_catalog
                    if row not in upgraded_catalog
                ]
                raise RuntimeError(
                    'fresh and upgraded catalogs differ: '
                    f'{upgraded_state} != {fresh_state}; '
                    f'upgraded_only={upgraded_only}; '
                    f'fresh_only={fresh_only}'
                )
        finally:
            run(
                [
                    str(pg_bin / 'pg_ctl'),
                    '-D',
                    str(data),
                    '-m',
                    'fast',
                    '-w',
                    'stop',
                ]
            )

    print(
        f'extension {previous_version} to {current_version} '
        'catalog upgrade smoke passed'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

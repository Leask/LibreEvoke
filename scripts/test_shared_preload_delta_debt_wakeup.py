#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
STATE_RE = re.compile(
    r'rebuilds=(\d+), pending_writes=(\d+), pending_deletes=(\d+), '
    r'delta_records=(\d+).*stale=([tf])'
)
TEXT_DELTA_ENTRIES_RE = re.compile(
    r'shared_preload_text_delta_entries=(\d+)'
)
TOMBSTONE_ENTRIES_RE = re.compile(
    r'shared_preload_tombstone_entries=(\d+)'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Verify shared-preload eventual debt wakes maintenance.'
    )
    parser.add_argument(
        '--bindir',
        default='/opt/homebrew/opt/postgresql@18/bin',
        help='PostgreSQL bin directory containing initdb, pg_ctl, and psql.',
    )
    parser.add_argument('--cache-mb', type=int, default=64)
    parser.add_argument('--timeout', type=int, default=60)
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8192), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_scoring_profile(path: Path) -> str:
    payload = {
        'profile': 'bm25sae_v1',
        'version': 1,
        'score_inputs': ['bm25', 'sae'],
        'dense_runtime_dependency': False,
        'normalization': {
            'bm25': {'method': 'max_in_candidate_pool', 'epsilon': 1e-6},
            'sae': {'method': 'impact_dot', 'clamp_min': 0.0},
        },
        'weights': {'bm25': 0.35, 'sae': 0.65},
        'query_scale': {
            'default': 1.0,
            'min': 0.0,
            'max': 4.0,
            'source': 'model_or_profile',
        },
        'admission_policy': {
            'bm25_candidates': 100,
            'sae_candidates': 100,
            'candidate_union': True,
        },
        'fanout_policy': {'max_atom_df': 0.05, 'high_df_action': 'downweight'},
        'tie_break': ['score desc', 'doc id asc'],
        'diagnostics': {'source_contribution': True, 'candidate_docs': True},
    }
    path.write_text(json.dumps(payload, sort_keys=True) + '\n')
    return sha256_file(path)


def write_model_checkout(root: Path) -> Path:
    model_path = root / 'ii42_shared_preload_model_smoke'
    (model_path / 'encoder').mkdir(parents=True)
    (model_path / 'sae').mkdir()
    calibration_dir = model_path / 'calibration'
    calibration_dir.mkdir()
    scoring_path = calibration_dir / 'scoring_profile.json'
    scoring_sha = write_scoring_profile(scoring_path)
    manifest = {
        'schema_version': 1,
        'model_id': 'ii42_shared_preload_model_smoke',
        'api_version': 'A150',
        'encoder_type': 'text_to_sae_atoms',
        'runtime': 'mock',
        'runtime_parameters': {
            'max_batch_size': 1,
            'runtime_note': 'shared-preload-smoke',
        },
        'latent_dims': 128,
        'query_active': 16,
        'doc_active': 32,
        'index_compatibility': {
            'atom_space': 'shared_preload_smoke',
            'scoring': 'bm25sae_v1',
        },
        'runtime_test_queries': {
            'semantic sparse atoms': {
                'atoms': [0, 1, 2],
                'weights': [2.0, 1.0, 0.5],
            },
            'default': {
                'atoms': [0, 1, 2],
                'weights': [2.0, 1.0, 0.5],
            },
        },
        'artifacts': {
            'scoring_profile': {
                'path': 'calibration/scoring_profile.json',
                'sha256': scoring_sha,
            },
        },
    }
    (model_path / 'manifest.json').write_text(
        json.dumps(manifest, sort_keys=True),
        encoding='utf-8',
    )
    return model_path


def psql(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    sql: str,
) -> str:
    result = run(psql_cmd(args, pgdata, port), input_sql=sql)
    return result.stdout.strip()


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
        conf.write(f"ii42.shared_generation_cache_size = '{args.cache_mb}MB'\n")
        conf.write("ii42.maintenance_timer_interval_ms = 60000\n")
        conf.write("ii42.preload_timer_interval_ms = 60000\n")
        conf.write("ii42.maintenance_worker_limit = 1\n")

    run([
        str(bindir / 'pg_ctl'),
        '-D',
        str(pgdata),
        '-l',
        str(pgdata / 'postgres.log'),
        '-w',
        'start',
    ])


def start_cluster(args: argparse.Namespace, pgdata: Path) -> None:
    bindir = Path(args.bindir)
    run([
        str(bindir / 'pg_ctl'),
        '-D',
        str(pgdata),
        '-l',
        str(pgdata / 'postgres.log'),
        '-w',
        'start',
    ])


def stop_cluster(args: argparse.Namespace, pgdata: Path) -> None:
    bindir = Path(args.bindir)
    run(
        [
            str(bindir / 'pg_ctl'),
            '-D',
            str(pgdata),
            '-m',
            'fast',
            '-w',
            'stop',
        ],
        check=False,
    )


def parse_state(state: str) -> tuple[int, int, int, int, str]:
    match = STATE_RE.search(state)
    if match is None:
        raise AssertionError(f'could not parse maintenance state: {state}')
    rebuilds, pending_writes, pending_deletes, delta_records, stale = (
        match.groups()
    )
    return (
        int(rebuilds),
        int(pending_writes),
        int(pending_deletes),
        int(delta_records),
        stale,
    )


def state_is_clean(state: str) -> bool:
    _, pending_writes, pending_deletes, delta_records, stale = parse_state(
        state
    )
    return (
        pending_writes == 0
        and pending_deletes == 0
        and delta_records == 0
        and stale == 'f'
    )


def maintenance_state(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        SELECT format(
            'ii42_maintenance_state(rebuilds=%s, pending_writes=%s, '
            || 'pending_deletes=%s, delta_records=%s, delta_bytes=%s, '
            || 'stale=%s)',
            rebuilds,
            pending_writes,
            pending_deletes,
            delta_records,
            delta_bytes,
            stale
        )
        FROM public.ii42_index_details('docs_bm25_idx'::regclass);
        ''',
    )


def generation_cache_state(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        "SELECT public.ii42_generation_cache_state('docs_bm25_idx');",
    )


def shared_preload_resident(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> bool:
    return psql(
        args,
        pgdata,
        port,
        "SELECT public.ii42_index_shared_preload_resident('docs_bm25_idx');",
    ) == 't'


def text_delta_entries(cache_state: str) -> int:
    match = TEXT_DELTA_ENTRIES_RE.search(cache_state)
    if match is None:
        raise AssertionError(
            'could not parse shared text delta entry count: '
            f'{cache_state}'
        )
    return int(match.group(1))


def tombstone_entries(cache_state: str) -> int:
    match = TOMBSTONE_ENTRIES_RE.search(cache_state)
    if match is None:
        raise AssertionError(
            'could not parse shared tombstone entry count: '
            f'{cache_state}'
        )
    return int(match.group(1))


def wait_until_clean(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    deadline = time.monotonic() + args.timeout
    last_state = maintenance_state(args, pgdata, port)

    while time.monotonic() < deadline:
        if state_is_clean(last_state):
            return last_state
        time.sleep(0.5)
        last_state = maintenance_state(args, pgdata, port)

    raise AssertionError(
        'shared-preload debt did not converge before timeout: '
        f'{last_state}'
    )


def wait_until_clean_or_shared_delta(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> tuple[str, str, str]:
    deadline = time.monotonic() + args.timeout
    last_state = maintenance_state(args, pgdata, port)
    last_cache_state = generation_cache_state(args, pgdata, port)

    while time.monotonic() < deadline:
        if state_is_clean(last_state):
            return ('clean', last_state, last_cache_state)
        if text_delta_entries(last_cache_state) > 0:
            return ('shared_delta', last_state, last_cache_state)
        time.sleep(0.5)
        last_state = maintenance_state(args, pgdata, port)
        last_cache_state = generation_cache_state(args, pgdata, port)

    raise AssertionError(
        'shared-preload debt did not converge or publish shared delta before '
        f'timeout: state={last_state}; cache_state={last_cache_state}'
    )


def token_result_id(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    token: str,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        f'''
        SELECT d.id::text
        FROM public.ii42_query_tokens(
            'docs_bm25_idx'::regclass,
            ARRAY['{token}'],
            10,
            NULL
        ) AS h
        JOIN docs AS d ON d.ctid = h.ctid
        ORDER BY h.score DESC, d.id
        LIMIT 1;
        ''',
    )


def token_result_ids(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    token: str,
    limit: int = 20,
) -> list[str]:
    output = psql(
        args,
        pgdata,
        port,
        f'''
        SELECT d.id::text
        FROM public.ii42_query_tokens(
            'docs_bm25_idx'::regclass,
            ARRAY['{token}'],
            {limit},
            NULL
        ) AS h
        JOIN docs AS d ON d.ctid = h.ctid
        ORDER BY h.score DESC, d.id
        LIMIT {limit};
        ''',
    )
    if not output:
        return []
    return output.splitlines()


def wait_until_token_result(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    token: str,
    expected_id: str,
) -> tuple[str, str]:
    deadline = time.monotonic() + args.timeout
    last_state = maintenance_state(args, pgdata, port)
    last_cache_state = generation_cache_state(args, pgdata, port)
    last_result = token_result_id(args, pgdata, port, token)

    while time.monotonic() < deadline:
        if last_result == expected_id:
            return (last_state, last_cache_state)
        time.sleep(0.5)
        last_state = maintenance_state(args, pgdata, port)
        last_cache_state = generation_cache_state(args, pgdata, port)
        last_result = token_result_id(args, pgdata, port, token)

    raise AssertionError(
        'token did not become visible before timeout: '
        f'token={token!r}; expected_id={expected_id}; '
        f'last_result={last_result!r}; state={last_state}; '
        f'cache_state={last_cache_state}'
    )


def wait_until_shared_tombstone(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> tuple[str, str]:
    deadline = time.monotonic() + args.timeout
    last_state = maintenance_state(args, pgdata, port)
    last_cache_state = generation_cache_state(args, pgdata, port)

    while time.monotonic() < deadline:
        if tombstone_entries(last_cache_state) > 0:
            return (last_state, last_cache_state)
        time.sleep(0.5)
        last_state = maintenance_state(args, pgdata, port)
        last_cache_state = generation_cache_state(args, pgdata, port)

    raise AssertionError(
        'shared tombstone generation did not become resident before timeout: '
        f'state={last_state}; cache_state={last_cache_state}'
    )


def wait_until_folded_clean_without_deltas(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> tuple[str, str]:
    deadline = time.monotonic() + args.timeout
    last_state = maintenance_state(args, pgdata, port)
    last_cache_state = generation_cache_state(args, pgdata, port)

    while time.monotonic() < deadline:
        if (
            state_is_clean(last_state)
            and text_delta_entries(last_cache_state) == 0
            and tombstone_entries(last_cache_state) == 0
        ):
            return (last_state, last_cache_state)
        time.sleep(0.5)
        last_state = maintenance_state(args, pgdata, port)
        last_cache_state = generation_cache_state(args, pgdata, port)

    raise AssertionError(
        'full rebuild did not fold and retire shared deltas before timeout: '
        f'state={last_state}; cache_state={last_cache_state}'
    )


def run_shared_evidence_resident_smoke(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        SELECT public.ii42_sae_generation_create_table(
            'public',
            'sae_generations'
        );
        SELECT public.ii42_sae_generation_create_table(
            'public',
            'other_sae_generations'
        );
        SELECT public.ii42_sae_generation_upsert(
            'public.sae_generations'::regclass,
            'compact_generation',
            public.ii42_evidence_atom_build_compact_generation(
                3,
                3,
                3,
                ARRAY[0, 2, 4, 6]::int4[],
                ARRAY[0, 1, 0, 1, 0, 2]::int4[],
                ARRAY[0.35, 1.00, 0.90, 0.20, 0.40, 0.95]::real[],
                ARRAY[0, 3, 5, 6]::int4[],
                ARRAY[1, 2, 0, 0, 1, 2]::int4[],
                ARRAY[0.90, 0.40, 0.35, 1.00, 0.20, 0.95]::real[]
            ),
            '{"purpose": "shared-resident-smoke"}'::jsonb
        );

        DO $$
        DECLARE
            expected int[] := ARRAY[1, 0, 2]::int[];
            first_actual int[];
            second_actual int[];
            published boolean;
            serialized bigint;
            first_memory_bytes bigint;
            second_memory_bytes bigint;
            cache_rows int;
            holder_available boolean;
            resident_current boolean;
            shared_state text;
            eviction_actual int[];
            eviction_published boolean;
        BEGIN
            PERFORM public.ii42_sae_generation_cache_clear();
            SELECT octet_length(generation)
            INTO serialized
            FROM public.sae_generations
            WHERE generation_id = 'compact_generation';

            SELECT public.ii42_sae_shared_resident_available()
            INTO holder_available;
            IF holder_available IS DISTINCT FROM true THEN
                RAISE EXCEPTION 'shared resident holder is not available';
            END IF;

            SELECT public.ii42_sae_generation_shared_resident(
                'public.sae_generations'::regclass,
                'compact_generation',
                'evidence_atom'
            )
            INTO resident_current;
            IF resident_current IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'compact generation was resident before explicit publish';
            END IF;

            SELECT public.ii42_sae_generation_publish_shared(
                'public.sae_generations'::regclass,
                'compact_generation',
                'evidence_atom'
            )
            INTO published;
            IF published IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'compact generation was not published to shared resident';
            END IF;
            SELECT public.ii42_sae_generation_shared_resident(
                'public.sae_generations'::regclass,
                'compact_generation',
                'evidence_atom'
            )
            INTO resident_current;
            IF resident_current IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'compact generation is not visible as shared resident';
            END IF;

            SELECT array_agg(doc_ord ORDER BY rank), max(memory_bytes)
            INTO first_actual, first_memory_bytes
            FROM public.ii42_evidence_atom_query_by_id(
                'public.sae_generations'::regclass,
                'compact_generation',
                ARRAY[0, 1, 2]::int4[],
                ARRAY[2.0, 1.0, 0.5]::real[],
                3
            );
            IF first_actual IS DISTINCT FROM expected THEN
                RAISE EXCEPTION
                    'first shared resident compact query mismatch: %',
                    first_actual;
            END IF;
            IF first_memory_bytes IS DISTINCT FROM serialized THEN
                RAISE EXCEPTION
                    'first direct shared resident bytes mismatch: expected=% actual=%',
                    serialized,
                    first_memory_bytes;
            END IF;

            SELECT count(*)
            INTO cache_rows
            FROM public.ii42_sae_generation_cache_state()
            WHERE generation_id = 'compact_generation'
                AND payload_kind = 'evidence_atom';
            IF cache_rows IS DISTINCT FROM 0 THEN
                RAISE EXCEPTION
                    'first direct shared resident query rebuilt parsed cache rows=%',
                    cache_rows;
            END IF;

            PERFORM public.ii42_sae_generation_cache_clear();
            SELECT array_agg(doc_ord ORDER BY rank), max(memory_bytes)
            INTO second_actual, second_memory_bytes
            FROM public.ii42_evidence_atom_query_by_id(
                'public.sae_generations'::regclass,
                'compact_generation',
                ARRAY[0, 1, 2]::int4[],
                ARRAY[2.0, 1.0, 0.5]::real[],
                3
            );
            IF second_actual IS DISTINCT FROM expected THEN
                RAISE EXCEPTION
                    'second shared resident compact query mismatch: %',
                    second_actual;
            END IF;
            IF second_memory_bytes IS DISTINCT FROM serialized THEN
                RAISE EXCEPTION
                    'direct shared resident bytes mismatch: expected=% actual=%',
                    serialized,
                    second_memory_bytes;
            END IF;

            SELECT count(*)
            INTO cache_rows
            FROM public.ii42_sae_generation_cache_state()
            WHERE generation_id = 'compact_generation'
                AND payload_kind = 'evidence_atom';
            IF cache_rows IS DISTINCT FROM 0 THEN
                RAISE EXCEPTION
                    'direct shared resident query rebuilt parsed cache rows=%',
                    cache_rows;
            END IF;

            PERFORM public.ii42_sae_generation_upsert(
                'public.sae_generations'::regclass,
                'compact_generation',
                generation,
                metadata || '{"purpose": "shared-resident-upsert-retire"}'::jsonb
            )
            FROM public.sae_generations
            WHERE generation_id = 'compact_generation';

            SELECT public.ii42_sae_generation_shared_resident(
                'public.sae_generations'::regclass,
                'compact_generation',
                'evidence_atom'
            )
            INTO resident_current;
            IF resident_current IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'compact generation stayed resident after upsert';
            END IF;
            SELECT public.ii42_generation_cache_state('docs_bm25_idx')
            INTO shared_state;
            IF shared_state NOT LIKE '%shared_preload_semantic_delta_entries=0%'
            THEN
                RAISE EXCEPTION
                    'compact generation shared entry was not retired after upsert: %',
                    shared_state;
            END IF;

            SELECT public.ii42_sae_generation_publish_shared(
                'public.sae_generations'::regclass,
                'compact_generation',
                'evidence_atom'
            )
            INTO published;
            IF published IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'compact generation was not republished after upsert';
            END IF;
            SELECT public.ii42_generation_cache_state('docs_bm25_idx')
            INTO shared_state;
            IF shared_state NOT LIKE '%shared_preload_semantic_delta_entries=1%'
            THEN
                RAISE EXCEPTION
                    'compact generation shared entry was not republished: %',
                    shared_state;
            END IF;

            PERFORM public.ii42_sae_generation_delete(
                'public.sae_generations'::regclass,
                'compact_generation'
            );

            SELECT public.ii42_generation_cache_state('docs_bm25_idx')
            INTO shared_state;
            IF shared_state NOT LIKE '%shared_preload_semantic_delta_entries=0%'
            THEN
                RAISE EXCEPTION
                    'compact generation shared entry was not retired after delete: %',
                    shared_state;
            END IF;

            SELECT public.ii42_generation_cache_state('docs_bm25_idx')
            INTO shared_state;
            IF shared_state LIKE '%shared_preload_configured_mb=1,%' THEN
                PERFORM public.ii42_sae_generation_upsert(
                    'public.other_sae_generations'::regclass,
                    'eviction_generation_a',
                    payload.generation,
                    '{"purpose": "shared-resident-eviction-a"}'::jsonb
                )
                FROM (
                    SELECT public.ii42_evidence_atom_build_compact_generation(
                        3,
                        45000,
                        4,
                        ARRAY(
                            SELECT i::int4
                            FROM generate_series(0, 45000) AS g(i)
                            ORDER BY i
                        ),
                        ARRAY(
                            SELECT 0::int4
                            FROM generate_series(1, 45000)
                        ),
                        ARRAY(
                            SELECT 1.0::real
                            FROM generate_series(1, 45000)
                        ),
                        ARRAY[0, 3, 3, 3, 3]::int4[],
                        ARRAY[0, 1, 2]::int4[],
                        ARRAY[1.0, 1.0, 1.0]::real[]
                    ) AS generation
                ) AS payload;

                SELECT public.ii42_sae_generation_publish_shared(
                    'public.other_sae_generations'::regclass,
                    'eviction_generation_a',
                    'evidence_atom'
                )
                INTO eviction_published;
                IF eviction_published IS DISTINCT FROM true THEN
                    RAISE EXCEPTION
                        'first eviction generation was not published';
                END IF;

                PERFORM public.ii42_sae_generation_upsert(
                    'public.sae_generations'::regclass,
                    'eviction_generation_b',
                    payload.generation,
                    '{"purpose": "shared-resident-eviction-b"}'::jsonb
                )
                FROM (
                    SELECT public.ii42_evidence_atom_build_compact_generation(
                        3,
                        45000,
                        4,
                        ARRAY(
                            SELECT i::int4
                            FROM generate_series(0, 45000) AS g(i)
                            ORDER BY i
                        ),
                        ARRAY(
                            SELECT 0::int4
                            FROM generate_series(1, 45000)
                        ),
                        ARRAY(
                            SELECT 1.0::real
                            FROM generate_series(1, 45000)
                        ),
                        ARRAY[0, 3, 3, 3, 3]::int4[],
                        ARRAY[0, 1, 2]::int4[],
                        ARRAY[1.0, 1.0, 1.0]::real[]
                    ) AS generation
                ) AS payload;

                SELECT public.ii42_sae_generation_publish_shared(
                    'public.sae_generations'::regclass,
                    'eviction_generation_b',
                    'evidence_atom'
                )
                INTO eviction_published;
                IF eviction_published IS DISTINCT FROM true THEN
                    RAISE EXCEPTION
                        'second eviction generation did not evict old generic blob';
                END IF;

                IF public.ii42_sae_generation_shared_resident(
                    'public.other_sae_generations'::regclass,
                    'eviction_generation_a',
                    'evidence_atom'
                ) IS DISTINCT FROM false THEN
                    RAISE EXCEPTION
                        'old cross-table eviction generation stayed resident after pressure';
                END IF;
                IF public.ii42_sae_generation_shared_resident(
                    'public.sae_generations'::regclass,
                    'eviction_generation_b',
                    'evidence_atom'
                ) IS DISTINCT FROM true THEN
                    RAISE EXCEPTION
                        'new eviction generation is not resident after pressure';
                END IF;

                SELECT array_agg(doc_ord ORDER BY rank)
                INTO eviction_actual
                FROM public.ii42_evidence_atom_query_by_id(
                    'public.sae_generations'::regclass,
                    'eviction_generation_b',
                    ARRAY[0]::int4[],
                    ARRAY[1.0]::real[],
                    3
                );
                IF eviction_actual IS DISTINCT FROM ARRAY[0, 1, 2]::int[] THEN
                    RAISE EXCEPTION
                        'evicted-generation resident query mismatch: %',
                        eviction_actual;
                END IF;
            END IF;
        END;
        $$;

        SELECT 'direct_shared_evidence_query(serialized_bytes='
            || serialized.serialized_bytes
            || ',retire_on_upsert_delete=true)'
        FROM (SELECT 160 AS serialized_bytes) serialized;
        ''',
    )


def run_shared_generic_pressure_bm25_smoke(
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
            state jsonb;
            shared_state text;
            preload_result text;
        BEGIN
            SELECT public.ii42_generation_cache_state('docs_bm25_idx')
            INTO shared_state;
            IF shared_state NOT LIKE '%shared_preload_configured_mb=1,%' THEN
                RETURN;
            END IF;

            IF public.ii42_sae_generation_shared_resident(
                'public.sae_generations'::regclass,
                'eviction_generation_b',
                'evidence_atom'
            ) IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'generic pressure setup missing resident evidence blob';
            END IF;
            SELECT public.ii42_generation_cache_state_json(
                'docs_bm25_idx'::regclass
            )
            INTO state;
            IF (state#>>'{shared_preload,generic_blob_entries}')::int4 < 1
                OR (
                    state#>>'{shared_preload,generic_blob_unref_bytes}'
                )::int8 <= 0 THEN
                RAISE EXCEPTION
                    'generic pressure setup did not expose generic blob stats: %',
                    state;
            END IF;

            CREATE TABLE pressure_docs (
                id int primary key,
                tokens text[] not null
            );
            INSERT INTO pressure_docs
            SELECT
                gs,
                ARRAY[
                    'pressure',
                    'bm25',
                    'shared',
                    'token' || (gs % 503)::text
                ]
            FROM generate_series(1, 8000) AS gs;

            CREATE INDEX pressure_docs_bm25_idx
                ON pressure_docs USING ii42 (tokens)
                WITH (
                    consistency = 'eventual',
                    auto_preload = 1,
                    auto_rebuild_threshold = 1000000
                );
            SELECT public.ii42_generation_cache_preload(
                'pressure_docs_bm25_idx'::regclass
            )
            INTO preload_result;

            IF public.ii42_index_shared_preload_resident(
                'pressure_docs_bm25_idx'::regclass
            ) IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'BM25 preload did not evict generic blob: %',
                    preload_result;
            END IF;
            IF public.ii42_sae_generation_shared_resident(
                'public.sae_generations'::regclass,
                'eviction_generation_b',
                'evidence_atom'
            ) IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'generic evidence blob still resident after BM25 pressure';
            END IF;
            SELECT public.ii42_generation_cache_state_json(
                'docs_bm25_idx'::regclass
            )
            INTO state;
            IF (state#>>'{shared_preload,generic_blob_entries}')::int4
                IS DISTINCT FROM 0 THEN
                RAISE EXCEPTION
                    'generic blob stats did not clear after BM25 pressure: %',
                    state;
            END IF;
        END;
        $$;

        SELECT CASE
            WHEN public.ii42_generation_cache_state('docs_bm25_idx')
                LIKE '%shared_preload_configured_mb=1,%'
            THEN 'generic_pressure_bm25_evicted_generic=true'
            ELSE 'generic_pressure_bm25_skipped=true'
        END;
        ''',
    )


def run_shared_semantic_delta_resident_miss_smoke(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    model_path: Path,
) -> str:
    escaped_path = str(model_path).replace("'", "''")
    return psql(
        args,
        pgdata,
        port,
        f'''
        CREATE SCHEMA a210;
        SELECT public.ii42_model_create_table('a210', 'models');
        SELECT public.ii42_model_register(
            'a210.models'::regclass,
            'ii42_shared_preload_model_smoke',
            '{escaped_path}',
            '{{"purpose": "shared-preload-semantic-smoke"}}'::jsonb
        );
        SELECT public.ii42_sae_generation_create_table(
            'a210',
            'generations'
        );
        SELECT public.ii42_model_mutable_overlay_create_table(
            'a210',
            'mutable_overlay'
        );
        SELECT public.ii42_model_semantic_debt_create_table(
            'a210',
            'semantic_debt'
        );

        CREATE TABLE model_docs (
            id serial PRIMARY KEY,
            body text
        );
        INSERT INTO model_docs(body) VALUES
            ('alpha beta'),
            ('semantic sparse atoms');

        CREATE INDEX model_docs_idx
        ON model_docs
        USING ii42 (body)
        WITH (
            model = 'ii42_shared_preload_model_smoke',
            model_path = '{escaped_path}',
            generation_table = 'a210.generations',
            generation_id = 'model_smoke_generation',
            atom_space = 'shared_preload_smoke',
            scoring_profile = 'bm25sae_v1',
            semantic_overlay_table = 'a210.mutable_overlay',
            semantic_debt_table = 'a210.semantic_debt',
            semantic_maintenance_max_rows = 2,
            auto_rebuild_semantic_pending_docs = 2,
            auto_rebuild_semantic_delta_bytes = 128,
            consistency = 'eventual'
        );

        SELECT public.ii42_generation_cache_preload('model_docs_idx');
        SELECT public.ii42_model_generation_upsert(
            'model_docs_idx'::regclass,
            public.ii42_evidence_atom_build_compact_generation(
                3,
                2,
                3,
                ARRAY[0, 1, 4]::int4[],
                ARRAY[0, 0, 1, 2]::int4[],
                ARRAY[0.20, 1.00, 0.50, 0.25]::real[],
                ARRAY[0, 2, 3, 4]::int4[],
                ARRAY[0, 1, 1, 1]::int4[],
                ARRAY[0.20, 1.00, 0.50, 0.25]::real[]
            ),
            '{{"purpose": "shared-preload-base-generation-smoke"}}'::jsonb
        );

        CREATE TABLE cold_model_docs (
            id serial PRIMARY KEY,
            body text
        );
        INSERT INTO cold_model_docs(body) VALUES
            ('cold semantic sparse atoms'),
            ('cold base document');

        CREATE INDEX cold_model_docs_idx
        ON cold_model_docs
        USING ii42 (body)
        WITH (
            model = 'ii42_shared_preload_model_smoke',
            model_path = '{escaped_path}',
            generation_table = 'a210.generations',
            generation_id = 'cold_model_generation',
            atom_space = 'shared_preload_smoke',
            scoring_profile = 'bm25sae_v1',
            semantic_overlay_table = 'a210.mutable_overlay',
            semantic_debt_table = 'a210.semantic_debt',
            semantic_maintenance_max_rows = 2,
            auto_rebuild_semantic_pending_docs = 1000000,
            auto_rebuild_semantic_delta_bytes = 0,
            auto_preload = 0,
            consistency = 'eventual'
        );
        SELECT public.ii42_model_generation_upsert(
            'cold_model_docs_idx'::regclass,
            public.ii42_evidence_atom_build_compact_generation(
                3,
                2,
                3,
                ARRAY[0, 1, 3]::int4[],
                ARRAY[0, 1, 2]::int4[],
                ARRAY[0.40, 0.90, 0.25]::real[],
                ARRAY[0, 1, 2, 3]::int4[],
                ARRAY[0, 1, 1]::int4[],
                ARRAY[0.40, 0.90, 0.25]::real[]
            ),
            '{{"purpose": "cold-semantic-base-generation-smoke"}}'::jsonb
        );
        SELECT public.ii42_model_mutable_delta_upsert(
            'a210.mutable_overlay'::regclass,
            'cold_model_docs_idx'::regclass,
            'cold-semantic-doc',
            ARRAY[0, 1, 2]::int4[],
            ARRAY[0.8, 0.4, 0.2]::real[],
            NULL::tid,
            ARRAY[1, 1, 1]::int2[],
            '{{"purpose": "cold-semantic-smoke"}}'::jsonb
        );
        SELECT public.ii42_model_mutable_semantic_delta_publish(
            'cold_model_docs_idx'::regclass
        );

        DO $$
        DECLARE
            status jsonb;
            plan jsonb;
            explicit_publish jsonb;
            native_status text;
            due_count int;
        BEGIN
            IF public.ii42_index_shared_preload_resident(
                'cold_model_docs_idx'::regclass
            ) IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'cold model index unexpectedly became shared resident: %',
                    public.ii42_generation_cache_state(
                        'cold_model_docs_idx'::regclass
                    );
            END IF;
            SELECT public.ii42_model_mutable_semantic_delta_status(
                'cold_model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'materialized_generation_current'
            )::boolean IS DISTINCT FROM true
                OR (
                    status->>'shared_resident_current'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'shared_resident_publish_due'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'cold semantic delta should not be shared-publish due: %',
                    status;
            END IF;
            IF status->>'foreground_semantic_delta_query_source'
                    <> 'native_semantic_delta_pages'
                OR (
                    status->>'foreground_uses_native_semantic_delta'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'cold semantic delta should prefer native pages: %',
                    status;
            END IF;
            IF (status->>'native_semantic_delta_valid')::boolean
                    IS DISTINCT FROM true
                OR status->>'native_semantic_validation'
                    NOT LIKE '%valid=true%' THEN
                RAISE EXCEPTION
                    'cold semantic native pages should validate: %',
                    status;
            END IF;
            SELECT public.ii42_index_native_semantic_delta_status(
                'cold_model_docs_idx'::regclass
            )
            INTO native_status;
            IF native_status NOT LIKE '%present=true%'
                OR native_status NOT LIKE '%record_count=1%' THEN
                RAISE EXCEPTION
                    'cold semantic publish did not write native pages: %',
                    native_status;
            END IF;
            SELECT public.ii42_model_semantic_maintenance_plan(
                'cold_model_docs_idx'::regclass
            )
            INTO plan;
            IF (
                plan
                #>>'{{maintenance_priority,shared_resident_repair}}'
            )::boolean IS DISTINCT FROM false
                OR (
                    plan
                    #>>'{{maintenance_priority,hot_shared_preload_candidate}}'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'cold semantic plan claimed hot shared repair: %',
                    plan;
            END IF;
            SELECT count(*)
            INTO due_count
            FROM public.ii42_index_maintain_due(10)
            WHERE index_oid = 'cold_model_docs_idx'::regclass;
            IF due_count IS DISTINCT FROM 0 THEN
                RAISE EXCEPTION
                    'cold semantic delta was selected by maintain_due: %',
                    plan;
            END IF;
            SELECT public.ii42_model_mutable_semantic_delta_publish_shared(
                'cold_model_docs_idx'::regclass
            )
            INTO explicit_publish;
            IF (
                explicit_publish->>'published'
            )::boolean IS DISTINCT FROM false
                OR explicit_publish->>'reason'
                    <> 'base_generation_not_shared_resident' THEN
                RAISE EXCEPTION
                    'cold semantic shared publish bypassed hot-holder gate: %',
                    explicit_publish;
            END IF;
        END;
        $$;

        SELECT public.ii42_model_mutable_delta_upsert(
            'a210.mutable_overlay'::regclass,
            'model_docs_idx'::regclass,
            'semantic-doc',
            ARRAY[0, 1, 2]::int4[],
            ARRAY[1.0, 0.5, 0.25]::real[],
            NULL::tid,
            ARRAY[1, 1, 1]::int2[],
            '{{"purpose": "resident-miss-smoke"}}'::jsonb
        );

        DO $$
        DECLARE
            before_state text;
            after_state text;
            before_wakeups int8;
            after_wakeups int8;
            default_query_keys text[];
            default_query_sources text[];
            delta_generation_id text;
            delta_cache_rows int;
            tombstone_temp_rows int;
            status jsonb;
        BEGIN
            IF public.ii42_index_shared_preload_resident(
                'model_docs_idx'::regclass
            ) IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'model index is not shared-preload resident before fallback test: %',
                    public.ii42_generation_cache_state(
                        'model_docs_idx'::regclass
                    );
            END IF;

            SELECT public.ii42_model_mutable_semantic_delta_generation_id(
                'model_docs_idx'::regclass
            )
            INTO delta_generation_id;
            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'materialized_generation_exists'
            )::boolean IS DISTINCT FROM false
                OR (
                    status->>'needs_publish'
                )::boolean IS DISTINCT FROM true
                OR (
                    status->>'overlay_signature_complete'
                )::boolean IS DISTINCT FROM false
                OR status#>>'{{overlay_signature,signature_skipped_reason}}'
                    <> 'no_materialized_generation' THEN
                RAISE EXCEPTION
                    'unpublished semantic delta status should skip full overlay signature: %',
                    status;
            END IF;
            IF status->>'foreground_semantic_delta_query_source'
                    <> 'base_eventual_worker_wakeup' THEN
                RAISE EXCEPTION
                    'unpublished hot semantic delta should be offloaded: %',
                    status;
            END IF;

            SELECT public.ii42_generation_cache_state(
                'model_docs_idx'::regclass
            )
            INTO before_state;
            before_wakeups := COALESCE(
                substring(
                    before_state FROM
                    'foreground_delta_offload_wakeups=([0-9]+)'
                )::int8,
                0
            );

            PERFORM public.ii42_sae_generation_cache_clear();
            SELECT
                array_agg(doc_key ORDER BY rank),
                array_agg(source_kind ORDER BY rank)
            INTO default_query_keys, default_query_sources
            FROM public.ii42_model_mutable_query_atoms(
                'model_docs_idx'::regclass,
                'a210.mutable_overlay'::regclass,
                ARRAY[0, 1, 2]::int4[],
                ARRAY[1.0, 0.5, 0.25]::real[],
                5
            );

            IF default_query_keys @> ARRAY['semantic-doc']::text[] THEN
                RAISE EXCEPTION
                    'default shared-holder query used unpublished semantic delta: keys=% sources=%',
                    default_query_keys,
                    default_query_sources;
            END IF;
            IF EXISTS (
                SELECT 1
                FROM unnest(COALESCE(default_query_sources, ARRAY[]::text[]))
                    AS source(source_kind)
                WHERE source.source_kind <> 'base'
            ) THEN
                RAISE EXCEPTION
                    'default shared-holder query returned non-base source before publish: %',
                    default_query_sources;
            END IF;

            SELECT count(*)
            INTO delta_cache_rows
            FROM public.ii42_sae_generation_cache_state()
            WHERE relation_oid = 'a210.generations'::regclass::oid
              AND generation_id = delta_generation_id
              AND payload_kind = 'evidence_atom';
            IF delta_cache_rows IS DISTINCT FROM 0 THEN
                RAISE EXCEPTION
                    'default shared-holder query rebuilt local semantic delta cache rows=%',
                    delta_cache_rows;
            END IF;
            IF to_regclass('pg_temp.ii42_mutable_delta_docs')
                    IS NOT NULL THEN
                RAISE EXCEPTION
                    'default shared-holder query copied semantic delta docs locally';
            END IF;
            SELECT count(*)
            INTO tombstone_temp_rows
            FROM pg_temp.ii42_mutable_tombstones;
            IF tombstone_temp_rows IS DISTINCT FROM 0 THEN
                RAISE EXCEPTION
                    'default shared-holder query copied unexpected tombstones locally: %',
                    tombstone_temp_rows;
            END IF;

            SELECT public.ii42_generation_cache_state(
                'model_docs_idx'::regclass
            )
            INTO after_state;
            after_wakeups := COALESCE(
                substring(
                    after_state FROM
                    'foreground_delta_offload_wakeups=([0-9]+)'
                )::int8,
                0
            );
            IF after_wakeups <= before_wakeups THEN
                RAISE EXCEPTION
                    'default shared-holder query did not wake maintenance: before=% after=%',
                    before_state,
                    after_state;
            END IF;
        END;
        $$;

        SELECT public.ii42_model_mutable_semantic_delta_publish(
            'model_docs_idx'::regclass
        );

        DO $$
        DECLARE
            delta_generation_id text;
            status jsonb;
            hot_status jsonb;
            maintenance_status jsonb;
            plan jsonb;
            default_hot_query_keys text[];
            default_hot_query_sources text[];
            native_status text;
            native_query_keys text[];
            native_query_sources text[];
            published_query_keys text[];
            published_query_sources text[];
        BEGIN
            SELECT public.ii42_model_mutable_semantic_delta_generation_id(
                'model_docs_idx'::regclass
            )
            INTO delta_generation_id;

            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'materialized_generation_current'
            )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic delta should be current before restart: %',
                    status;
            END IF;
            IF (
                status->>'overlay_signature_complete'
            )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'current semantic delta status should use full overlay signature: %',
                    status;
            END IF;
            IF status->>'foreground_semantic_delta_query_source'
                    <> 'shared_resident_semantic_delta'
                OR (
                    status->>'foreground_uses_native_semantic_delta'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'hot published semantic delta should prefer shared resident: %',
                    status;
            END IF;
            IF (status->>'native_semantic_delta_valid')::boolean
                    IS DISTINCT FROM true
                OR status->>'native_semantic_validation'
                    NOT LIKE '%valid=true%' THEN
                RAISE EXCEPTION
                    'hot semantic native pages should validate: %',
                    status;
            END IF;
            IF COALESCE((status->>'generation_bytes')::int8, 0) <= 0
                OR status#>>'{{generation_metadata,generation_bytes}}'
                    IS DISTINCT FROM status->>'generation_bytes' THEN
                RAISE EXCEPTION
                    'semantic delta status should use upserted generation_bytes metadata: %',
                    status;
            END IF;
            SELECT public.ii42_index_native_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO native_status;
            IF native_status NOT LIKE '%present=true%'
                OR native_status NOT LIKE '%record_count=1%' THEN
                RAISE EXCEPTION
                    'semantic publish did not write native pages: %',
                    native_status;
            END IF;
            PERFORM public.ii42_sae_generation_upsert(
                'a210.generations'::regclass,
                delta_generation_id,
                decode('00', 'hex'),
                metadata || '{{"purpose": "native-query-fallback-smoke"}}'::jsonb
            )
            FROM a210.generations
            WHERE generation_id = delta_generation_id;
            PERFORM public.ii42_sae_generation_cache_clear();

            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO hot_status;
            IF (hot_status->>'allow_native_semantic_hot_fallback')::boolean
                    IS DISTINCT FROM false
                OR hot_status->>'foreground_semantic_delta_query_source'
                    <> 'native_semantic_delta_pages'
                OR (
                    hot_status->>'foreground_uses_native_semantic_delta'
                )::boolean IS DISTINCT FROM true
                OR (
                    hot_status->>'generation_table_materialized_current'
                )::boolean IS DISTINCT FROM false
                OR (
                    hot_status->>'generation_table_payload_valid'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'invalid generation payload should default to native pages: %',
                    hot_status;
            END IF;
            IF (hot_status->>'native_semantic_delta_valid')::boolean
                    IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'hot default should still validate native pages: %',
                    hot_status;
            END IF;
            SELECT
                array_agg(doc_key ORDER BY rank),
                array_agg(source_kind ORDER BY rank)
            INTO default_hot_query_keys, default_hot_query_sources
            FROM public.ii42_model_mutable_query_atoms(
                'model_docs_idx'::regclass,
                'a210.mutable_overlay'::regclass,
                ARRAY[0, 1, 2]::int4[],
                ARRAY[1.0, 0.5, 0.25]::real[],
                5
            );
            IF COALESCE(
                default_hot_query_keys @> ARRAY['semantic-doc']::text[],
                false
            ) IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'hot default missed native semantic pages after invalid generation payload: keys=% sources=%',
                    default_hot_query_keys,
                    default_hot_query_sources;
            END IF;
            IF to_regclass('pg_temp.ii42_mutable_delta_docs') IS NOT NULL THEN
                RAISE EXCEPTION
                    'hot default copied semantic atom rows locally';
            END IF;

            EXECUTE 'ALTER INDEX model_docs_idx SET '
                || '(allow_native_semantic_hot_fallback = true)';
            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO hot_status;
            IF (hot_status->>'allow_native_semantic_hot_fallback')::boolean
                    IS DISTINCT FROM true
                OR hot_status->>'foreground_semantic_delta_query_source'
                    <> 'native_semantic_delta_pages'
                OR (
                    hot_status->>'foreground_uses_native_semantic_delta'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'hot native fallback opt-in should use native pages: %',
                    hot_status;
            END IF;
            IF (hot_status->>'native_semantic_delta_valid')::boolean
                    IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'hot native fallback opt-in should validate native pages: %',
                    hot_status;
            END IF;
            SELECT
                array_agg(doc_key ORDER BY rank),
                array_agg(source_kind ORDER BY rank)
            INTO default_hot_query_keys, default_hot_query_sources
            FROM public.ii42_model_mutable_query_atoms(
                'model_docs_idx'::regclass,
                'a210.mutable_overlay'::regclass,
                ARRAY[0, 1, 2]::int4[],
                ARRAY[1.0, 0.5, 0.25]::real[],
                5
            );
            IF NOT COALESCE(
                default_hot_query_keys @> ARRAY['semantic-doc']::text[],
                false
            ) THEN
                RAISE EXCEPTION
                    'hot native fallback opt-in missed delta doc: keys=% sources=%',
                    default_hot_query_keys,
                    default_hot_query_sources;
            END IF;
            IF to_regclass('pg_temp.ii42_mutable_delta_docs') IS NOT NULL THEN
                RAISE EXCEPTION
                    'hot native fallback opt-in copied atom rows locally';
            END IF;
            EXECUTE 'ALTER INDEX model_docs_idx SET '
                || '(allow_native_semantic_hot_fallback = false)';

            SELECT
                array_agg(doc_key ORDER BY rank),
                array_agg(source_kind ORDER BY rank)
            INTO native_query_keys, native_query_sources
            FROM public.ii42_model_mutable_query_atoms(
                'model_docs_idx'::regclass,
                'a210.mutable_overlay'::regclass,
                ARRAY[0, 1, 2]::int4[],
                ARRAY[1.0, 0.5, 0.25]::real[],
                5,
                NULL::tid[],
                true
            );
            IF NOT native_query_keys @> ARRAY['semantic-doc']::text[] THEN
                RAISE EXCEPTION
                    'native semantic page query missed delta doc: keys=% sources=%',
                    native_query_keys,
                    native_query_sources;
            END IF;
            PERFORM public.ii42_sae_generation_delete(
                'a210.generations'::regclass,
                delta_generation_id
            );
            PERFORM public.ii42_sae_generation_cache_clear();
            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO hot_status;
            IF (
                hot_status->>'materialized_generation_current'
            )::boolean IS DISTINCT FROM true
                OR (
                    hot_status->>'generation_table_materialized_current'
                )::boolean IS DISTINCT FROM false
                OR (
                    hot_status->>'native_materialized_current'
                )::boolean IS DISTINCT FROM true
                OR hot_status#>>'{{native_semantic_metadata,role}}'
                    <> 'semantic_delta' THEN
                RAISE EXCEPTION
                    'native bundle should prove currentness without generation row: %',
                    hot_status;
            END IF;
            IF (
                hot_status->>'shared_resident_publish_due'
            )::boolean IS DISTINCT FROM false
                OR (
                    hot_status
                    ->>'foreground_query_offloads_until_shared_resident'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'native-only current pages should not request shared publish: %',
                    hot_status;
            END IF;
            IF hot_status->>'foreground_semantic_delta_query_source'
                    <> 'native_semantic_delta_pages'
                OR (
                    hot_status->>'native_semantic_delta_query_eligible'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'native-only current pages should be default semantic source: %',
                    hot_status;
            END IF;
            SELECT public.ii42_model_mutable_maintenance_status(
                'model_docs_idx'::regclass
            )
            INTO maintenance_status;
            IF maintenance_status
                    #>>'{{native_semantic_lifecycle,query_source}}'
                    <> 'native_semantic_delta_pages'
                OR (
                    maintenance_status
                    #>>'{{native_semantic_lifecycle,uses_native_query}}'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintenance_status
                    #>>'{{native_semantic_lifecycle,generation_table_current}}'
                )::boolean IS DISTINCT FROM false
                OR (
                    maintenance_status
                    #>>'{{native_semantic_lifecycle,native_current}}'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintenance_status
                    #>>'{{native_semantic_lifecycle,query_complete}}'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintenance_status
                    #>>'{{native_semantic_lifecycle,shared_resident_publish_due}}'
                )::boolean IS DISTINCT FROM false
                OR (
                    maintenance_status
                    #>>'{{native_semantic_lifecycle,foreground_offload_active}}'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'native-only current lifecycle status mismatch: %',
                    maintenance_status;
            END IF;
            SELECT
                array_agg(doc_key ORDER BY rank),
                array_agg(source_kind ORDER BY rank)
            INTO native_query_keys, native_query_sources
            FROM public.ii42_model_mutable_query_atoms(
                'model_docs_idx'::regclass,
                'a210.mutable_overlay'::regclass,
                ARRAY[0, 1, 2]::int4[],
                ARRAY[1.0, 0.5, 0.25]::real[],
                5
            );
            IF NOT native_query_keys @> ARRAY['semantic-doc']::text[] THEN
                RAISE EXCEPTION
                    'default native-only semantic page query missed delta doc: keys=% sources=% status=%',
                    native_query_keys,
                    native_query_sources,
                    hot_status;
            END IF;
            IF to_regclass('pg_temp.ii42_mutable_delta_docs') IS NOT NULL THEN
                RAISE EXCEPTION
                    'default native-only semantic page query copied atom rows locally';
            END IF;
            SELECT public.ii42_model_semantic_maintenance_plan(
                'model_docs_idx'::regclass
            )
            INTO plan;
            IF (
                plan #>>'{{maintenance_priority,shared_resident_repair}}'
            )::boolean IS DISTINCT FROM false
                OR (
                    plan->>'maintenance_due'
                )::boolean IS DISTINCT FROM false
                OR plan->>'reason' <> 'no_pending' THEN
                RAISE EXCEPTION
                    'native-only current pages should not be shared-repair due: %',
                    plan;
            END IF;
            SELECT
                array_agg(doc_key ORDER BY rank),
                array_agg(source_kind ORDER BY rank)
            INTO native_query_keys, native_query_sources
            FROM public.ii42_model_mutable_query_atoms(
                'model_docs_idx'::regclass,
                'a210.mutable_overlay'::regclass,
                ARRAY[0, 1, 2]::int4[],
                ARRAY[1.0, 0.5, 0.25]::real[],
                5,
                NULL::tid[],
                true
            );
            IF NOT native_query_keys @> ARRAY['semantic-doc']::text[] THEN
                RAISE EXCEPTION
                    'native-only semantic page query missed delta doc: keys=% sources=% status=%',
                    native_query_keys,
                    native_query_sources,
                    hot_status;
            END IF;
            IF to_regclass('pg_temp.ii42_mutable_delta_docs') IS NOT NULL THEN
                RAISE EXCEPTION
                    'native-only semantic page query copied atom rows locally';
            END IF;
            PERFORM public.ii42_model_mutable_semantic_delta_publish(
                'model_docs_idx'::regclass
            );
            IF (
                status->>'shared_resident_current'
            )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic delta should be resident before restart: %',
                    status;
            END IF;

            SELECT
                array_agg(doc_key ORDER BY rank),
                array_agg(source_kind ORDER BY rank)
            INTO published_query_keys, published_query_sources
            FROM public.ii42_model_mutable_query_atoms(
                'model_docs_idx'::regclass,
                'a210.mutable_overlay'::regclass,
                ARRAY[0, 1, 2]::int4[],
                ARRAY[1.0, 0.5, 0.25]::real[],
                5
            );
            IF NOT published_query_keys @> ARRAY['semantic-doc']::text[] THEN
                RAISE EXCEPTION
                    'resident shared semantic delta query missed delta doc: keys=% sources=%',
                    published_query_keys,
                    published_query_sources;
            END IF;
            IF to_regclass('pg_temp.ii42_mutable_delta_docs')
                    IS NOT NULL THEN
                RAISE EXCEPTION
                    'resident shared semantic delta query copied atom rows locally';
            END IF;
        END;
        $$;

        DO $$
        DECLARE
            before_state text;
            after_state text;
            before_wakeups int8;
            after_wakeups int8;
            default_query_keys text[];
            default_query_sources text[];
            delta_generation_id text;
            delta_cache_rows int;
            status jsonb;
            republished boolean;
            tombstone_temp_rows int;
        BEGIN
            SELECT public.ii42_model_mutable_semantic_delta_generation_id(
                'model_docs_idx'::regclass
            )
            INTO delta_generation_id;

            PERFORM public.ii42_sae_generation_upsert(
                'a210.generations'::regclass,
                delta_generation_id,
                generation,
                metadata
                    || '{{"purpose": "resident-miss-query-smoke"}}'::jsonb
            )
            FROM a210.generations
            WHERE generation_id = delta_generation_id;

            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'materialized_generation_current'
            )::boolean IS DISTINCT FROM true
                OR (
                    status->>'shared_resident_current'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'shared_resident_publish_due'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic delta resident-miss query setup mismatch: %',
                    status;
            END IF;
            IF (
                status->>'query_prefers_materialized_semantic_delta'
            )::boolean IS DISTINCT FROM false
                OR (
                    status->>'foreground_query_offloads_until_shared_resident'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic delta resident-miss query preference mismatch: %',
                    status;
            END IF;
            IF (status->'generation_metadata')
                    ? 'query_prefers_materialized_semantic_delta' THEN
                RAISE EXCEPTION
                    'semantic delta generation metadata should not persist runtime query preference: %',
                    status;
            END IF;

            SELECT public.ii42_model_mutable_maintenance_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status
                #>>'{{shared_holder_readiness,semantic_delta_query_complete}}'
            )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'resident-miss maintenance readiness should not claim semantic query completeness: %',
                    status;
            END IF;
            IF (
                status
                #>>'{{shared_holder_readiness,semantic_delta_foreground_offload_active}}'
            )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'resident-miss maintenance readiness should show foreground semantic offload: %',
                    status;
            END IF;
            IF (
                status
                #>>'{{shared_holder_readiness,avoids_backend_local_semantic_delta_rebuild}}'
            )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'resident-miss maintenance readiness should avoid backend-local semantic rebuild: %',
                    status;
            END IF;

            SELECT public.ii42_generation_cache_state(
                'model_docs_idx'::regclass
            )
            INTO before_state;
            before_wakeups := COALESCE(
                substring(
                    before_state FROM
                    'foreground_delta_offload_wakeups=([0-9]+)'
                )::int8,
                0
            );

            PERFORM public.ii42_sae_generation_cache_clear();
            SELECT
                array_agg(doc_key ORDER BY rank),
                array_agg(source_kind ORDER BY rank)
            INTO default_query_keys, default_query_sources
            FROM public.ii42_model_mutable_query_atoms(
                'model_docs_idx'::regclass,
                'a210.mutable_overlay'::regclass,
                ARRAY[0, 1, 2]::int4[],
                ARRAY[1.0, 0.5, 0.25]::real[],
                5
            );

            IF default_query_keys @> ARRAY['semantic-doc']::text[] THEN
                RAISE EXCEPTION
                    'resident-miss query used backend-local semantic delta: keys=% sources=%',
                    default_query_keys,
                    default_query_sources;
            END IF;
            IF EXISTS (
                SELECT 1
                FROM unnest(COALESCE(default_query_sources, ARRAY[]::text[]))
                    AS source(source_kind)
                WHERE source.source_kind <> 'base'
            ) THEN
                RAISE EXCEPTION
                    'resident-miss query returned non-base source: %',
                    default_query_sources;
            END IF;

            SELECT count(*)
            INTO delta_cache_rows
            FROM public.ii42_sae_generation_cache_state()
            WHERE relation_oid = 'a210.generations'::regclass::oid
              AND generation_id = delta_generation_id
              AND payload_kind = 'evidence_atom';
            IF delta_cache_rows IS DISTINCT FROM 0 THEN
                RAISE EXCEPTION
                    'resident-miss query rebuilt local semantic delta cache rows=%',
                    delta_cache_rows;
            END IF;
            IF to_regclass('pg_temp.ii42_mutable_delta_docs')
                    IS NOT NULL THEN
                RAISE EXCEPTION
                    'resident-miss query copied semantic delta docs locally';
            END IF;
            SELECT count(*)
            INTO tombstone_temp_rows
            FROM pg_temp.ii42_mutable_tombstones;
            IF tombstone_temp_rows IS DISTINCT FROM 0 THEN
                RAISE EXCEPTION
                    'resident-miss query copied unexpected tombstones locally: %',
                    tombstone_temp_rows;
            END IF;

            SELECT public.ii42_generation_cache_state(
                'model_docs_idx'::regclass
            )
            INTO after_state;
            after_wakeups := COALESCE(
                substring(
                    after_state FROM
                    'foreground_delta_offload_wakeups=([0-9]+)'
                )::int8,
                0
            );
            IF after_wakeups <= before_wakeups THEN
                RAISE EXCEPTION
                    'resident-miss query did not wake maintenance: before=% after=%',
                    before_state,
                    after_state;
            END IF;

            SELECT public.ii42_sae_generation_publish_shared(
                'a210.generations'::regclass,
                delta_generation_id,
                'evidence_atom'
            )
            INTO republished;
            IF republished IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic delta was not republished after resident-miss query';
            END IF;
        END;
        $$;
        ''',
    )


def run_shared_semantic_delta_delete_due_smoke(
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
            status jsonb;
            native_status text;
            plan jsonb;
            maintain_result text;
            delta_generation_id text;
            native_validation text;
            picked_index regclass;
        BEGIN
            PERFORM public.ii42_model_mutable_delta_upsert(
                'a210.mutable_overlay'::regclass,
                'model_docs_idx'::regclass,
                'semantic-delete-due-doc',
                ARRAY[0, 1, 2]::int4[],
                ARRAY[1.0, 0.5, 0.25]::real[],
                NULL::tid,
                ARRAY[1, 1, 1]::int2[],
                '{"purpose": "delete-due-smoke"}'::jsonb
            );
            PERFORM public.ii42_model_mutable_semantic_delta_publish(
                'model_docs_idx'::regclass
            );

            SELECT public.ii42_model_mutable_semantic_delta_generation_id(
                'model_docs_idx'::regclass
            )
            INTO delta_generation_id;

            DELETE FROM a210.mutable_overlay
            WHERE index_oid = 'model_docs_idx'::regclass::oid
              AND generation_id = 'model_smoke_generation'
              AND operation = 'delta';

            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            SELECT public.ii42_index_native_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO native_status;
            IF native_status NOT LIKE '%present=true%' THEN
                RAISE EXCEPTION
                    'semantic delete-due setup has no native payload: %',
                    native_status;
            END IF;
            IF (
                status->>'materialized_generation_exists'
            )::boolean IS DISTINCT FROM true
                OR (
                    status->>'safe_to_delete_materialized_delta'
                )::boolean IS DISTINCT FROM true
                OR (
                    status->>'materialized_generation_current'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'native_semantic_delta_clear_due'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic delta delete-due setup mismatch: %',
                    status;
            END IF;

            SELECT public.ii42_model_semantic_maintenance_plan(
                'model_docs_idx'::regclass
            )
            INTO plan;
            IF (plan->>'maintenance_due')::boolean IS DISTINCT FROM true
                OR plan->>'reason'
                    <> 'semantic_delta_generation_delete_due' THEN
                RAISE EXCEPTION
                    'semantic delta delete-due plan mismatch: %',
                    plan;
            END IF;

            SELECT index_oid, result
            FROM public.ii42_index_maintain_due(1)
            INTO picked_index, maintain_result;
            IF picked_index IS DISTINCT FROM 'model_docs_idx'::regclass THEN
                RAISE EXCEPTION
                    'semantic delete-due index was not picked: picked=% result=%',
                    picked_index,
                    maintain_result;
            END IF;
            IF maintain_result IS NULL
                OR maintain_result NOT LIKE '%reason=semantic_delta%' THEN
                RAISE EXCEPTION
                    'semantic delete-due maintain result mismatch: %',
                    maintain_result;
            END IF;

            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'materialized_generation_exists'
            )::boolean IS DISTINCT FROM false
                OR (
                    status->>'safe_to_delete_materialized_delta'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'shared_resident_current'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'semantic delta delete-due maintenance did not clear generation: %',
                    status;
            END IF;

            IF public.ii42_sae_generation_shared_resident(
                'a210.generations'::regclass,
                delta_generation_id,
                'evidence_atom'
            ) IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'semantic delete-due generation remained shared resident';
            END IF;
            SELECT public.ii42_index_native_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO native_status;
            IF native_status NOT LIKE '%present=false%' THEN
                RAISE EXCEPTION
                    'semantic delete-due native payload remained: %',
                    native_status;
            END IF;

            PERFORM public.ii42_index_native_semantic_delta_store(
                'model_docs_idx'::regclass,
                decode('aa', 'hex'),
                1
            );
            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'materialized_generation_exists'
            )::boolean IS DISTINCT FROM false
                OR (
                    status->>'native_semantic_delta_clear_due'
                )::boolean IS DISTINCT FROM true
                OR (
                    status->>'safe_to_delete_materialized_delta'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic native orphan clear due status mismatch: %',
                    status;
            END IF;
            SELECT public.ii42_model_semantic_maintenance_plan(
                'model_docs_idx'::regclass
            )
            INTO plan;
            IF (plan->>'maintenance_due')::boolean IS DISTINCT FROM true
                OR plan->>'reason'
                    <> 'semantic_delta_generation_delete_due' THEN
                RAISE EXCEPTION
                    'semantic native orphan clear plan mismatch: %',
                    plan;
            END IF;
            IF (
                plan
                #>>'{{maintenance_priority,native_semantic_repair_or_clear}}'
            )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic native orphan clear priority mismatch: %',
                    plan;
            END IF;
            SELECT public.ii42_index_try_maintain(
                'model_docs_idx'::regclass
            )
            INTO maintain_result;
            IF maintain_result IS NULL
                OR maintain_result NOT LIKE '%reason=semantic_delta%' THEN
                RAISE EXCEPTION
                    'semantic native orphan clear maintain result mismatch: %',
                    maintain_result;
            END IF;
            SELECT public.ii42_index_native_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO native_status;
            IF native_status NOT LIKE '%present=false%' THEN
                RAISE EXCEPTION
                    'semantic native orphan payload remained: %',
                    native_status;
            END IF;

            PERFORM public.ii42_model_mutable_delta_upsert(
                'a210.mutable_overlay'::regclass,
                'model_docs_idx'::regclass,
                'semantic-repair-due-doc',
                ARRAY[0, 1, 2]::int4[],
                ARRAY[1.0, 0.5, 0.25]::real[],
                NULL::tid,
                ARRAY[1, 1, 1]::int2[],
                '{"purpose": "native-repair-due-smoke"}'::jsonb
            );
            PERFORM public.ii42_model_mutable_semantic_delta_publish(
                'model_docs_idx'::regclass
            );
            PERFORM public.ii42_index_native_semantic_delta_clear(
                'model_docs_idx'::regclass
            );
            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'materialized_generation_current'
            )::boolean IS DISTINCT FROM true
                OR (
                    status->>'native_semantic_delta_repair_due'
                )::boolean IS DISTINCT FROM true
                OR (
                    status->>'needs_publish'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic native repair due status mismatch: %',
                    status;
            END IF;
            SELECT public.ii42_model_semantic_maintenance_plan(
                'model_docs_idx'::regclass
            )
            INTO plan;
            IF (plan->>'maintenance_due')::boolean IS DISTINCT FROM true
                OR plan->>'reason'
                    <> 'semantic_delta_generation_publish_due' THEN
                RAISE EXCEPTION
                    'semantic native repair plan mismatch: %',
                    plan;
            END IF;
            IF (
                plan
                #>>'{{maintenance_priority,native_semantic_repair_or_clear}}'
            )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic native repair priority mismatch: %',
                    plan;
            END IF;
            SELECT public.ii42_index_try_maintain(
                'model_docs_idx'::regclass
            )
            INTO maintain_result;
            IF maintain_result IS NULL
                OR maintain_result NOT LIKE '%reason=semantic_delta%' THEN
                RAISE EXCEPTION
                    'semantic native repair maintain result mismatch: %',
                    maintain_result;
            END IF;
            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            SELECT public.ii42_index_native_semantic_delta_validate(
                'model_docs_idx'::regclass
            )
            INTO native_validation;
            IF (
                status->>'native_semantic_delta_repair_due'
            )::boolean IS DISTINCT FROM false
                OR (
                    status->>'native_semantic_delta_valid'
                )::boolean IS DISTINCT FROM true
                OR native_validation NOT LIKE '%valid=true%' THEN
                RAISE EXCEPTION
                    'semantic native repair did not republish valid pages: status=% validation=%',
                    status,
                    native_validation;
            END IF;

            PERFORM public.ii42_index_native_semantic_delta_store(
                'model_docs_idx'::regclass,
                decode('baadf00d', 'hex'),
                1
            );
            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'generation_table_materialized_current'
            )::boolean IS DISTINCT FROM true
                OR (
                    status->>'native_semantic_delta_present'
                )::boolean IS DISTINCT FROM true
                OR (
                    status->>'native_semantic_delta_valid'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'native_semantic_payload_valid'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'native_semantic_payload_checksum_valid'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'native_semantic_delta_repair_due'
                )::boolean IS DISTINCT FROM true
                OR (
                    status->>'needs_publish'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic invalid native mirror repair status mismatch: %',
                    status;
            END IF;
            SELECT public.ii42_model_semantic_maintenance_plan(
                'model_docs_idx'::regclass
            )
            INTO plan;
            IF (plan->>'maintenance_due')::boolean IS DISTINCT FROM true
                OR plan->>'reason'
                    <> 'semantic_delta_generation_publish_due'
                OR (
                    plan
                    #>>'{{maintenance_priority,native_semantic_repair_or_clear}}'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic invalid native mirror repair plan mismatch: %',
                    plan;
            END IF;
            SELECT public.ii42_index_try_maintain(
                'model_docs_idx'::regclass
            )
            INTO maintain_result;
            IF maintain_result IS NULL
                OR maintain_result NOT LIKE '%reason=semantic_delta%' THEN
                RAISE EXCEPTION
                    'semantic invalid native mirror repair result mismatch: %',
                    maintain_result;
            END IF;
            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            SELECT public.ii42_index_native_semantic_delta_validate(
                'model_docs_idx'::regclass
            )
            INTO native_validation;
            IF (
                status->>'native_semantic_delta_repair_due'
            )::boolean IS DISTINCT FROM false
                OR (
                    status->>'native_semantic_delta_valid'
                )::boolean IS DISTINCT FROM true
                OR (
                    status->>'native_semantic_payload_checksum_valid'
                )::boolean IS DISTINCT FROM true
                OR native_validation NOT LIKE '%valid=true%' THEN
                RAISE EXCEPTION
                    'semantic invalid native mirror was not repaired: status=% validation=%',
                    status,
                    native_validation;
            END IF;

            PERFORM public.ii42_index_native_semantic_delta_store(
                'model_docs_idx'::regclass,
                convert_to('II42NSB1not_numeric_header_value', 'UTF8'),
                1
            );
            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'generation_table_materialized_current'
            )::boolean IS DISTINCT FROM true
                OR (
                    status->>'native_semantic_bundle_valid'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'native_semantic_delta_repair_due'
                )::boolean IS DISTINCT FROM true
                OR (
                    status->>'needs_publish'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic malformed native bundle repair status mismatch: %',
                    status;
            END IF;
            SELECT public.ii42_index_try_maintain(
                'model_docs_idx'::regclass
            )
            INTO maintain_result;
            IF maintain_result IS NULL
                OR maintain_result NOT LIKE '%reason=semantic_delta%' THEN
                RAISE EXCEPTION
                    'semantic malformed native bundle repair result mismatch: %',
                    maintain_result;
            END IF;
            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            SELECT public.ii42_index_native_semantic_delta_validate(
                'model_docs_idx'::regclass
            )
            INTO native_validation;
            IF (
                status->>'native_semantic_delta_repair_due'
            )::boolean IS DISTINCT FROM false
                OR (
                    status->>'native_semantic_delta_valid'
                )::boolean IS DISTINCT FROM true
                OR (
                    status->>'native_semantic_bundle_valid'
                )::boolean IS DISTINCT FROM true
                OR native_validation NOT LIKE '%valid=true%' THEN
                RAISE EXCEPTION
                    'semantic malformed native bundle was not repaired: status=% validation=%',
                    status,
                    native_validation;
            END IF;
        END;
        $$;

        SELECT 'semantic_delta_delete_due_cleared=true';
        ''',
    )


def run_shared_semantic_delta_failed_publish_smoke(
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
            status jsonb;
            delta_generation_id text;
            old_generation_rows int;
            picked_index regclass;
            maintain_result text;
        BEGIN
            SELECT public.ii42_model_mutable_semantic_delta_generation_id(
                'model_docs_idx'::regclass
            )
            INTO delta_generation_id;

            IF public.ii42_sae_generation_shared_resident(
                'a210.generations'::regclass,
                delta_generation_id,
                'evidence_atom'
            ) IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'failed-publish smoke requires current shared semantic delta';
            END IF;

            INSERT INTO a210.mutable_overlay (
                index_oid,
                index_name,
                generation_id,
                doc_key,
                operation,
                atom_ids,
                atom_weights,
                atom_sources,
                metadata
            ) VALUES (
                'model_docs_idx'::regclass::oid,
                'model_docs_idx',
                'model_smoke_generation',
                'semantic-corrupt-doc',
                'delta',
                ARRAY[-1]::int4[],
                ARRAY[1.0]::real[],
                ARRAY[1]::int2[],
                '{"purpose": "failed-publish-smoke"}'::jsonb
            );

            SELECT index_oid, result
            FROM public.ii42_index_maintain_due(1)
            INTO picked_index, maintain_result;
            IF picked_index IS DISTINCT FROM 'model_docs_idx'::regclass THEN
                RAISE EXCEPTION
                    'semantic corrupt index was not picked: picked=% result=%',
                    picked_index,
                    maintain_result;
            END IF;
            IF maintain_result IS NULL
                OR maintain_result NOT LIKE '%reason=semantic_delta_error%'
                OR maintain_result LIKE '%mode=online%' THEN
                RAISE EXCEPTION
                    'semantic corrupt maintain result mismatch: %',
                    maintain_result;
            END IF;

            SELECT count(*)
            INTO old_generation_rows
            FROM a210.generations
            WHERE generation_id = delta_generation_id;
            IF old_generation_rows IS DISTINCT FROM 1 THEN
                RAISE EXCEPTION
                    'failed publish removed previous semantic generation: rows=%',
                    old_generation_rows;
            END IF;
            IF public.ii42_sae_generation_shared_resident(
                'a210.generations'::regclass,
                delta_generation_id,
                'evidence_atom'
            ) IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'failed publish retired previous shared semantic generation';
            END IF;

            DELETE FROM a210.mutable_overlay
            WHERE index_oid = 'model_docs_idx'::regclass::oid
              AND generation_id = 'model_smoke_generation'
              AND doc_key = 'semantic-corrupt-doc';
            PERFORM public.ii42_model_mutable_semantic_delta_publish(
                'model_docs_idx'::regclass
            );

            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'materialized_generation_current'
            )::boolean IS DISTINCT FROM true
                OR (
                    status->>'shared_resident_current'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'failed-publish smoke did not restore current resident delta: %',
                    status;
            END IF;
        END;
        $$;

        SELECT 'semantic_delta_failed_publish_preserved_previous=true';
        ''',
    )


def run_shared_semantic_delta_connection_pool_smoke(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    attempts: int = 3,
) -> str:
    psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            delta_generation_id text;
            status jsonb;
        BEGIN
            SELECT public.ii42_model_mutable_semantic_delta_generation_id(
                'model_docs_idx'::regclass
            )
            INTO delta_generation_id;

            PERFORM public.ii42_sae_generation_upsert(
                'a210.generations'::regclass,
                delta_generation_id,
                generation,
                metadata
                    || '{"purpose": "connection-pool-resident-miss"}'::jsonb
            )
            FROM a210.generations
            WHERE generation_id = delta_generation_id;

            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'materialized_generation_current'
            )::boolean IS DISTINCT FROM true
                OR (
                    status->>'shared_resident_current'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'foreground_query_offloads_semantic_delta'
                )::boolean IS DISTINCT FROM true
                OR (
                    status->>'foreground_avoids_backend_local_semantic_delta_rebuild'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'connection-pool resident-miss setup mismatch: %',
                    status;
            END IF;
        END;
        $$;
        ''',
    )

    for attempt in range(attempts):
        psql(
            args,
            pgdata,
            port,
            f'''
            DO $$
            DECLARE
                before_state text;
                after_state text;
                before_wakeups int8;
                after_wakeups int8;
                delta_generation_id text;
                result_keys text[];
                result_sources text[];
                delta_cache_rows int;
            BEGIN
                SELECT public.ii42_model_mutable_semantic_delta_generation_id(
                    'model_docs_idx'::regclass
                )
                INTO delta_generation_id;
                SELECT public.ii42_generation_cache_state(
                    'model_docs_idx'::regclass
                )
                INTO before_state;
                before_wakeups := COALESCE(
                    substring(
                        before_state FROM
                        'foreground_delta_offload_wakeups=([0-9]+)'
                    )::int8,
                    0
                );

                PERFORM public.ii42_sae_generation_cache_clear();
                SELECT
                    array_agg(doc_key ORDER BY rank),
                    array_agg(source_kind ORDER BY rank)
                INTO result_keys, result_sources
                FROM public.ii42_model_mutable_query_atoms(
                    'model_docs_idx'::regclass,
                    'a210.mutable_overlay'::regclass,
                    ARRAY[0, 1, 2]::int4[],
                    ARRAY[1.0, 0.5, 0.25]::real[],
                    5
                );

                IF result_keys @> ARRAY['semantic-doc']::text[] THEN
                    RAISE EXCEPTION
                        'pooled backend {attempt} used resident-miss semantic delta: keys=% sources=%',
                        result_keys,
                        result_sources;
                END IF;
                IF EXISTS (
                    SELECT 1
                    FROM unnest(COALESCE(result_sources, ARRAY[]::text[]))
                        AS source(source_kind)
                    WHERE source.source_kind <> 'base'
                ) THEN
                    RAISE EXCEPTION
                        'pooled backend {attempt} returned non-base source: %',
                        result_sources;
                END IF;

                SELECT count(*)
                INTO delta_cache_rows
                FROM public.ii42_sae_generation_cache_state()
                WHERE relation_oid = 'a210.generations'::regclass::oid
                  AND generation_id = delta_generation_id
                  AND payload_kind = 'evidence_atom';
                IF delta_cache_rows IS DISTINCT FROM 0 THEN
                    RAISE EXCEPTION
                        'pooled backend {attempt} rebuilt local semantic delta cache rows=%',
                        delta_cache_rows;
                END IF;
                IF to_regclass('pg_temp.ii42_mutable_delta_docs')
                        IS NOT NULL THEN
                    RAISE EXCEPTION
                        'pooled backend {attempt} copied semantic delta docs locally';
                END IF;

                SELECT public.ii42_generation_cache_state(
                    'model_docs_idx'::regclass
                )
                INTO after_state;
                after_wakeups := COALESCE(
                    substring(
                        after_state FROM
                        'foreground_delta_offload_wakeups=([0-9]+)'
                    )::int8,
                    0
                );
                IF after_wakeups <= before_wakeups THEN
                    RAISE EXCEPTION
                        'pooled backend {attempt} did not wake maintenance: before=% after=%',
                        before_state,
                        after_state;
                END IF;
            END;
            $$;
            ''',
        )

    return psql(
        args,
        pgdata,
        port,
        f'''
        DO $$
        DECLARE
            delta_generation_id text;
            republished boolean;
            status jsonb;
        BEGIN
            SELECT public.ii42_model_mutable_semantic_delta_generation_id(
                'model_docs_idx'::regclass
            )
            INTO delta_generation_id;
            SELECT public.ii42_sae_generation_publish_shared(
                'a210.generations'::regclass,
                delta_generation_id,
                'evidence_atom'
            )
            INTO republished;
            IF republished IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'connection-pool smoke did not republish semantic delta';
            END IF;
            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'shared_resident_current'
            )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'connection-pool smoke did not restore shared resident: %',
                    status;
            END IF;
        END;
        $$;

        SELECT 'semantic_delta_connection_pool_offload_attempts={attempts}';
        ''',
    )


def run_shared_semantic_delta_republish_after_restart_smoke(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        DROP TABLE IF EXISTS competing_docs;
        CREATE TABLE competing_docs (
            id int PRIMARY KEY,
            tokens text[] NOT NULL
        );
        INSERT INTO competing_docs
        SELECT gs, ARRAY['competing', 'base', 'term' || (gs % 13)::text]
        FROM generate_series(1, 128) gs;
        CREATE INDEX competing_docs_idx
            ON competing_docs USING ii42 (tokens)
            WITH (
                consistency = 'eventual',
                auto_preload = 1,
                auto_rebuild_threshold = 1000000
            );
        SELECT public.ii42_generation_cache_preload('competing_docs_idx');
        INSERT INTO competing_docs
        VALUES (1000, ARRAY['competing', 'stale', 'lexical']);

        DO $$
        DECLARE
            status jsonb;
            maintenance_status jsonb;
            plan jsonb;
            maintain_result text;
            delta_generation_id text;
            preload_result text;
            picked_index regclass;
            competing_details record;
        BEGIN
            SELECT *
            INTO competing_details
            FROM public.ii42_index_details('competing_docs_idx'::regclass);
            IF COALESCE(competing_details.stale, false) IS DISTINCT FROM true
                AND COALESCE(competing_details.pending_writes, 0) = 0
                AND COALESCE(competing_details.delta_records, 0) = 0 THEN
                RAISE EXCEPTION
                    'competing stale index was not prepared: %',
                    to_jsonb(competing_details);
            END IF;

            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'shared_resident_available'
            )::boolean IS DISTINCT FROM true
                OR (
                    status->>'materialized_generation_current'
                )::boolean IS DISTINCT FROM true
                OR (
                    status->>'shared_resident_current'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'shared_resident_publish_due'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'shared_preload_resident'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'semantic delta restart resident-miss status mismatch: %',
                    status;
            END IF;

            SELECT public.ii42_model_mutable_semantic_delta_generation_id(
                'model_docs_idx'::regclass
            )
            INTO delta_generation_id;
            SELECT public.ii42_generation_cache_preload(
                'model_docs_idx'::regclass
            )
            INTO preload_result;
            IF preload_result NOT LIKE '%semantic_delta_published=true%' THEN
                RAISE EXCEPTION
                    'semantic preload did not restore hot base/delta: %',
                    preload_result;
            END IF;
            PERFORM public.ii42_sae_generation_upsert(
                'a210.generations'::regclass,
                delta_generation_id,
                generation,
                metadata
                    || '{"purpose": "restart-hot-resident-miss"}'::jsonb
            )
            FROM a210.generations
            WHERE generation_id = delta_generation_id;

            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'shared_preload_resident'
            )::boolean IS DISTINCT FROM true
                OR (
                    status->>'shared_resident_current'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'shared_resident_publish_due'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic delta hot resident-miss status mismatch: %',
                    status;
            END IF;

            SELECT public.ii42_model_semantic_maintenance_plan(
                'model_docs_idx'::regclass
            )
            INTO plan;
            IF (plan->>'maintenance_due')::boolean IS DISTINCT FROM true
                OR plan->>'reason'
                    <> 'semantic_delta_shared_resident_publish_due' THEN
                RAISE EXCEPTION
                    'semantic delta resident-miss plan mismatch: %',
                    plan;
            END IF;
            IF (
                plan
                #>>'{{maintenance_priority,shared_resident_repair}}'
            )::boolean IS DISTINCT FROM true
                OR (
                    plan
                    #>>'{{maintenance_priority,matches_c_worker_comparator}}'
                )::boolean IS DISTINCT FROM true
                OR (
                    plan
                    #>>'{{maintenance_priority,matches_sql_due_helper}}'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic delta resident-miss priority mismatch: %',
                    plan;
            END IF;
            IF NOT (
                plan #> '{{maintenance_priority,ordering}}'
            ) ? 'auto_preload_active' THEN
                RAISE EXCEPTION
                    'semantic maintenance priority lost auto_preload_active ordering: %',
                    plan;
            END IF;
            IF NOT (
                plan #> '{{maintenance_priority,ordering}}'
            ) ? 'native_semantic_repair_or_clear' THEN
                RAISE EXCEPTION
                    'semantic maintenance priority lost native semantic repair ordering: %',
                    plan;
            END IF;
            IF NOT (
                plan #> '{{maintenance_priority,ordering}}'
            ) ? 'semantic_delta_publish_or_delete' THEN
                RAISE EXCEPTION
                    'semantic maintenance priority lost semantic_delta_publish_or_delete ordering: %',
                    plan;
            END IF;
            SELECT public.ii42_model_mutable_maintenance_status(
                'model_docs_idx'::regclass
            )
            INTO maintenance_status;
            IF (
                maintenance_status
                #>>'{{shared_holder_readiness,shared_resident_repair_priority}}'
            )::boolean IS DISTINCT FROM true
                OR (
                    maintenance_status
                    #>>'{{shared_holder_readiness,priority_matches_c_worker_comparator}}'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintenance_status
                    #>>'{{shared_holder_readiness,priority_matches_sql_due_helper}}'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'aggregate maintenance status lost shared-holder priority: %',
                    maintenance_status;
            END IF;

            SELECT index_oid, result
            FROM public.ii42_index_maintain_due(1)
            INTO picked_index, maintain_result;
            IF picked_index IS DISTINCT FROM 'model_docs_idx'::regclass THEN
                RAISE EXCEPTION
                    'semantic resident-miss should outrank competing stale index: picked=% result=% competing=%',
                    picked_index,
                    maintain_result,
                    to_jsonb(competing_details);
            END IF;
            IF maintain_result IS NULL
                OR (
                    maintain_result
                        NOT LIKE '%reason=semantic_delta%'
                    AND maintain_result
                        NOT LIKE '%semantic_delta_shared_resident_converged%'
                    AND maintain_result
                        NOT LIKE '%semantic_delta_publish_shared%'
                ) THEN
                RAISE EXCEPTION
                    'semantic delta resident-miss maintain mismatch: %',
                    maintain_result;
            END IF;

            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'shared_resident_current'
            )::boolean IS DISTINCT FROM true
                OR (
                    status->>'shared_resident_publish_due'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'semantic delta resident was not restored: %',
                    status;
            END IF;

            PERFORM public.ii42_sae_generation_cache_clear();
            IF public.ii42_sae_generation_shared_resident(
                'a210.generations'::regclass,
                delta_generation_id,
                'evidence_atom'
            ) IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'semantic delta generation is not attachable after maintain';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM public.ii42_sae_generation_cache_state()
                WHERE relation_oid = 'a210.generations'::regclass::oid
                  AND generation_id = delta_generation_id
                  AND payload_kind = 'evidence_atom'
            ) THEN
                RAISE EXCEPTION
                    'shared resident probe unexpectedly rebuilt parsed cache';
            END IF;
        END;
        $$;

        SELECT format(
            'semantic_delta_shared_republish(reason=%s,current=%s)',
            plan.reason,
            status.shared_current
        )
        FROM (
            SELECT public.ii42_model_semantic_maintenance_plan(
                'model_docs_idx'::regclass
            )->>'reason' AS reason
        ) plan
        CROSS JOIN (
            SELECT (
                public.ii42_model_mutable_semantic_delta_status(
                    'model_docs_idx'::regclass
                )->>'shared_resident_current'
            ) AS shared_current
        ) status;
        ''',
    )


def run_shared_semantic_delta_preload_after_restart_smoke(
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
            status jsonb;
            preload_result text;
        BEGIN
            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'shared_resident_available'
            )::boolean IS DISTINCT FROM true
                OR (
                    status->>'materialized_generation_current'
                )::boolean IS DISTINCT FROM true
                OR (
                    status->>'shared_resident_current'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'shared_resident_publish_due'
                )::boolean IS DISTINCT FROM false
                OR (
                    status->>'shared_preload_resident'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'semantic delta preload resident-miss mismatch: %',
                    status;
            END IF;

            SELECT public.ii42_generation_cache_preload(
                'model_docs_idx'::regclass
            )
            INTO preload_result;
            IF preload_result NOT LIKE '%semantic_delta_attempted=true%'
                OR preload_result
                    NOT LIKE '%semantic_delta_published=true%'
                OR preload_result NOT LIKE '%semantic_delta_error=false%' THEN
                RAISE EXCEPTION
                    'semantic preload did not republish shared delta: %',
                    preload_result;
            END IF;

            SELECT public.ii42_model_mutable_semantic_delta_status(
                'model_docs_idx'::regclass
            )
            INTO status;
            IF (
                status->>'shared_resident_current'
            )::boolean IS DISTINCT FROM true
                OR (
                    status->>'shared_resident_publish_due'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'semantic preload did not restore shared resident: %',
                    status;
            END IF;
        END;
        $$;

        SELECT format(
            'semantic_delta_preload_republish(current=%s)',
            status.shared_current
        )
        FROM (
            SELECT (
                public.ii42_model_mutable_semantic_delta_status(
                    'model_docs_idx'::regclass
                )->>'shared_resident_current'
            ) AS shared_current
        ) status;
        ''',
    )


def run_field_aware_shared_delta_smoke(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        DROP TABLE IF EXISTS field_docs;
        CREATE TABLE field_docs (
            id int PRIMARY KEY,
            title_tokens text[] NOT NULL,
            body_tokens text[] NOT NULL
        );
        INSERT INTO field_docs
        SELECT
            gs,
            ARRAY['title', 'base', 'term' || (gs % 17)::text],
            ARRAY['body', 'base', 'term' || (gs % 19)::text]
        FROM generate_series(1, 256) gs;
        CREATE INDEX field_docs_idx
            ON field_docs USING ii42 (title_tokens, body_tokens)
            WITH (
                consistency = 'eventual',
                field_aware = true,
                auto_preload = 1,
                auto_rebuild_threshold = 1000000
            );
        SELECT public.ii42_generation_cache_preload('field_docs_idx');

        DO $$
        DECLARE
            state jsonb;
            before_wakeups int8;
            after_wakeups int8;
            before_local_builds int8;
            after_local_builds int8;
            visible_ids int[];
            due_count int;
            publish_due_after_scheduler boolean;
            maintain_result text;
            tombstone_result text;
            maintenance_status jsonb;
        BEGIN
            SELECT public.ii42_generation_cache_state_json(
                'field_docs_idx'::regclass
            )
            INTO state;
            IF (state#>>'{shared_preload,resident}')::boolean
                    IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'field-aware index was not shared resident: %',
                    state;
            END IF;

            ALTER INDEX field_docs_idx
                SET (
                    auto_preload = 0,
                    auto_rebuild_threshold = 0,
                    auto_rebuild_delta_bytes = 0
                );
            INSERT INTO field_docs
            VALUES (
                900001,
                ARRAY['counter_only_field_marker'],
                ARRAY['field', 'overlay']
            );
            SELECT public.ii42_generation_cache_state_json(
                'field_docs_idx'::regclass
            )
            INTO state;
            IF (
                state#>>'{debt,counter_only}'
            )::boolean IS DISTINCT FROM true
                OR (
                    state
                    #>>'{shared_holder_effective,lexical_delta_covered}'
                )::boolean IS DISTINCT FROM false
                OR (
                    state
                    #>>'{shared_holder_effective,lexical_delta_publish_due}'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'field-aware counter-only setup mismatch: %',
                    state;
            END IF;
            SELECT public.ii42_model_mutable_maintenance_status(
                'field_docs_idx'::regclass
            )
            INTO maintenance_status;
            IF maintenance_status
                    #>>'{maintenance,lightweight_multi_delta_fold_blocker}'
                    <> 'counter_only_or_unrecorded_payload' THEN
                RAISE EXCEPTION
                    'counter-only debt should not be lightweight-fold ready: %',
                    maintenance_status;
            END IF;
            before_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            PERFORM d.id
            FROM public.ii42_field_aware_query_tokens(
                'field_docs_idx'::regclass,
                ARRAY['term8'],
                ARRAY['title_tokens', 'body_tokens'],
                ARRAY[2.0, 1.0]::real[],
                10
            ) AS h
            JOIN field_docs AS d ON d.ctid = h.ctid
            ORDER BY h.score DESC, d.id
            LIMIT 1;
            SELECT public.ii42_generation_cache_state_json(
                'field_docs_idx'::regclass
            )
            INTO state;
            after_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            IF after_wakeups <= before_wakeups THEN
                RAISE EXCEPTION
                    'field-aware counter-only query did not offload: %',
                    state;
            END IF;
            SELECT count(*)
            INTO due_count
            FROM public.ii42_index_maintain_due(1)
            WHERE index_oid = 'field_docs_idx'::regclass;
            SELECT public.ii42_generation_cache_state_json(
                'field_docs_idx'::regclass
            )
            INTO state;
            publish_due_after_scheduler := COALESCE((
                state#>>'{shared_holder_effective,lexical_delta_publish_due}'
            )::boolean, false);
            IF due_count IS DISTINCT FROM 1
                AND publish_due_after_scheduler IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'auto_preload=0 hot shared debt was neither selected by '
                    'maintain_due nor converged by the worker: %',
                    state;
            END IF;

            ALTER INDEX field_docs_idx
                SET (
                    auto_preload = 1,
                    auto_rebuild_threshold = 1,
                    auto_rebuild_delta_bytes = 0
                );
            INSERT INTO field_docs
            VALUES (
                900010,
                ARRAY['fieldguard', 'titleboost'],
                ARRAY['fieldguard', 'body']
            );
            SELECT result
            INTO maintain_result
            FROM public.ii42_index_maintain_due(10)
            WHERE index_oid = 'field_docs_idx'::regclass
            LIMIT 1;
            IF maintain_result IS NULL
                OR maintain_result NOT LIKE '%maintained=true%' THEN
                RAISE EXCEPTION
                    'field-aware lexical maintain_due did not maintain: %',
                    maintain_result;
            END IF;
            ALTER INDEX field_docs_idx
                SET (auto_rebuild_threshold = 1000000);

            INSERT INTO field_docs
            VALUES (
                900002,
                ARRAY['fieldfresh', 'titleboost'],
                ARRAY['fieldfresh', 'body']
            );
            SELECT public.ii42_generation_cache_state_json(
                'field_docs_idx'::regclass
            )
            INTO state;
            IF (
                state
                #>>'{shared_holder_effective,lexical_delta_publish_due}'
            )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'field-aware real delta should be publish-due: %',
                    state;
            END IF;
            before_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            before_local_builds := (
                state#>>'{maintenance,foreground_delta_local_builds}'
            )::int8;
            PERFORM d.id
            FROM public.ii42_field_aware_query_tokens(
                'field_docs_idx'::regclass,
                ARRAY['fieldfresh'],
                ARRAY['title_tokens', 'body_tokens'],
                ARRAY[3.0, 1.0]::real[],
                10
            ) AS h
            JOIN field_docs AS d ON d.ctid = h.ctid
            ORDER BY h.score DESC, d.id
            LIMIT 1;
            SELECT public.ii42_generation_cache_state_json(
                'field_docs_idx'::regclass
            )
            INTO state;
            after_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            after_local_builds := (
                state#>>'{maintenance,foreground_delta_local_builds}'
            )::int8;
            IF after_wakeups <= before_wakeups THEN
                RAISE EXCEPTION
                    'field-aware real delta query did not offload: %',
                    state;
            END IF;
            IF after_local_builds IS DISTINCT FROM before_local_builds THEN
                RAISE EXCEPTION
                    'field-aware real delta built backend-local state: %',
                    state;
            END IF;

            PERFORM public.ii42_generation_cache_preload(
                'field_docs_idx'::regclass
            );
            SELECT public.ii42_generation_cache_state_json(
                'field_docs_idx'::regclass
            )
            INTO state;
            IF (state#>>'{shared_preload,text_delta_current}')::boolean
                    IS DISTINCT FROM true
                OR (
                    state
                    #>>'{shared_holder_effective,lexical_delta_covered}'
                )::boolean IS DISTINCT FROM true
                OR (
                    state
                    #>>'{shared_holder_effective,lexical_delta_publish_due}'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'field-aware shared text delta was not covered: %',
                    state;
            END IF;
            before_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            SELECT array_agg(d.id ORDER BY h.score DESC, d.id)
            INTO visible_ids
            FROM public.ii42_field_aware_query_tokens(
                'field_docs_idx'::regclass,
                ARRAY['fieldfresh'],
                ARRAY['title_tokens', 'body_tokens'],
                ARRAY[3.0, 1.0]::real[],
                10
            ) AS h
            JOIN field_docs AS d ON d.ctid = h.ctid;
            IF NOT (900002 = ANY(COALESCE(visible_ids, ARRAY[]::int[]))) THEN
                RAISE EXCEPTION
                    'field-aware shared text delta row was not visible: %',
                    visible_ids;
            END IF;
            SELECT public.ii42_generation_cache_state_json(
                'field_docs_idx'::regclass
            )
            INTO state;
            after_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            IF after_wakeups IS DISTINCT FROM before_wakeups THEN
                RAISE EXCEPTION
                    'covered field-aware text delta still woke maintenance: %',
                    state;
            END IF;
            SELECT count(*)
            INTO due_count
            FROM public.ii42_index_maintain_due(10)
            WHERE index_oid = 'field_docs_idx'::regclass;
            IF due_count IS DISTINCT FROM 0 THEN
                RAISE EXCEPTION
                    'covered field-aware text delta stayed maintain-due: %',
                    state;
            END IF;
        END;
        $$;

        INSERT INTO field_docs
        VALUES (
            900003,
            ARRAY['fielddoomed'],
            ARRAY['fielddoomed', 'body']
        );
        DELETE FROM field_docs WHERE id = 900003;
        VACUUM field_docs;

        DO $$
        DECLARE
            state jsonb;
            before_wakeups int8;
            after_wakeups int8;
            visible_ids int[];
            tombstone_result text;
        BEGIN
            SELECT public.ii42_index_try_maintain('field_docs_idx'::regclass)
            INTO tombstone_result;
            IF tombstone_result
                    NOT LIKE '%shared_tombstone_delta_published=true%' THEN
                RAISE EXCEPTION
                    'field-aware tombstone was not published: %',
                    tombstone_result;
            END IF;
            SELECT public.ii42_generation_cache_state_json(
                'field_docs_idx'::regclass
            )
            INTO state;
            IF (state#>>'{shared_preload,tombstone_current}')::boolean
                    IS DISTINCT FROM true
                OR (
                    state
                    #>>'{shared_holder_effective,tombstone_delta_covered}'
                )::boolean IS DISTINCT FROM true
                OR (
                    state
                    #>>'{shared_holder_effective,tombstone_delta_publish_due}'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'field-aware shared tombstone was not covered: %',
                    state;
            END IF;
            before_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            SELECT array_agg(d.id ORDER BY h.score DESC, d.id)
            INTO visible_ids
            FROM public.ii42_field_aware_query_tokens(
                'field_docs_idx'::regclass,
                ARRAY['fielddoomed'],
                ARRAY['title_tokens', 'body_tokens'],
                ARRAY[3.0, 1.0]::real[],
                10
            ) AS h
            JOIN field_docs AS d ON d.ctid = h.ctid;
            IF 900003 = ANY(COALESCE(visible_ids, ARRAY[]::int[])) THEN
                RAISE EXCEPTION
                    'field-aware tombstone returned deleted row: %',
                    visible_ids;
            END IF;
            SELECT public.ii42_generation_cache_state_json(
                'field_docs_idx'::regclass
            )
            INTO state;
            after_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            IF after_wakeups IS DISTINCT FROM before_wakeups THEN
                RAISE EXCEPTION
                    'covered field-aware tombstone still woke maintenance: %',
                    state;
            END IF;
        END;
        $$;

        DROP TABLE IF EXISTS cold_docs;
        CREATE TABLE cold_docs (
            id int PRIMARY KEY,
            tokens text[] NOT NULL
        );
        INSERT INTO cold_docs
        SELECT
            gs,
            ARRAY['coldbase', 'term' || (gs % 13)::text]
        FROM generate_series(1, 128) gs;
        CREATE INDEX cold_docs_idx
            ON cold_docs USING ii42 (tokens)
            WITH (
                consistency = 'eventual',
                auto_preload = 0,
                auto_rebuild_threshold = 1000000,
                auto_rebuild_delta_bytes = 0
            );

        DO $$
        DECLARE
            state jsonb;
            due_count int;
        BEGIN
            INSERT INTO cold_docs
            VALUES (900010, ARRAY['coldfresh', 'term']);
            SELECT public.ii42_generation_cache_state_json(
                'cold_docs_idx'::regclass
            )
            INTO state;
            IF (
                state#>>'{shared_holder_effective,base_resident}'
            )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'cold index unexpectedly became shared resident: %',
                    state;
            END IF;
            IF (
                state
                #>>'{shared_holder_effective,lexical_delta_publish_due}'
            )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'cold nonresident debt became shared-holder publish-due: %',
                    state;
            END IF;
            SELECT count(*)
            INTO due_count
            FROM public.ii42_index_maintain_due(10)
            WHERE index_oid = 'cold_docs_idx'::regclass;
            IF due_count IS DISTINCT FROM 0 THEN
                RAISE EXCEPTION
                    'cold nonresident debt was selected by maintain_due: %',
                    state;
            END IF;
        END;
        $$;

        SELECT public.ii42_generation_cache_state('field_docs_idx'::regclass);
        ''',
    )


def run_id_shared_delta_smoke(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
) -> str:
    return psql(
        args,
        pgdata,
        port,
        '''
        DROP TABLE IF EXISTS id_docs;
        CREATE TABLE id_docs (
            id int PRIMARY KEY,
            token_ids int4[] NOT NULL
        );
        INSERT INTO id_docs
        SELECT
            gs,
            ARRAY[gs % 17, gs % 23, 42]::int4[]
        FROM generate_series(1, 256) gs;
        CREATE INDEX id_docs_idx
            ON id_docs USING ii42 (token_ids)
            WITH (
                consistency = 'eventual',
                auto_preload = 1,
                auto_rebuild_threshold = 1000000
            );
        SELECT public.ii42_generation_cache_preload('id_docs_idx');

        DO $$
        DECLARE
            state jsonb;
            before_wakeups int8;
            after_wakeups int8;
            before_local_builds int8;
            after_local_builds int8;
            visible_ids int[];
        BEGIN
            SELECT public.ii42_generation_cache_state_json(
                'id_docs_idx'::regclass
            )
            INTO state;
            IF (state#>>'{shared_preload,resident}')::boolean
                    IS DISTINCT FROM true THEN
                RAISE EXCEPTION 'id index was not shared resident: %', state;
            END IF;

            INSERT INTO id_docs VALUES (910001, ARRAY[777, 42]::int4[]);
            SELECT public.ii42_generation_cache_state_json(
                'id_docs_idx'::regclass
            )
            INTO state;
            IF (
                state
                #>>'{shared_holder_effective,lexical_delta_publish_due}'
            )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'id delta should be publish-due before preload: %',
                    state;
            END IF;
            before_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            before_local_builds := (
                state#>>'{maintenance,foreground_delta_local_builds}'
            )::int8;
            PERFORM d.id
            FROM public.ii42_query_ids(
                'id_docs_idx'::regclass,
                ARRAY[777]::int4[],
                10,
                NULL
            ) AS h
            JOIN id_docs AS d ON d.ctid = h.ctid
            ORDER BY h.score DESC, d.id
            LIMIT 1;
            SELECT public.ii42_generation_cache_state_json(
                'id_docs_idx'::regclass
            )
            INTO state;
            after_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            after_local_builds := (
                state#>>'{maintenance,foreground_delta_local_builds}'
            )::int8;
            IF after_wakeups <= before_wakeups THEN
                RAISE EXCEPTION 'id delta query did not offload: %', state;
            END IF;
            IF after_local_builds IS DISTINCT FROM before_local_builds THEN
                RAISE EXCEPTION
                    'id delta query built backend-local state: %',
                    state;
            END IF;

            PERFORM public.ii42_generation_cache_preload(
                'id_docs_idx'::regclass
            );
            SELECT public.ii42_generation_cache_state_json(
                'id_docs_idx'::regclass
            )
            INTO state;
            IF (state#>>'{shared_preload,text_delta_current}')::boolean
                    IS DISTINCT FROM true
                OR (
                    state
                    #>>'{shared_holder_effective,lexical_delta_covered}'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION 'id shared lexical delta not covered: %', state;
            END IF;
            before_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            before_local_builds := (
                state#>>'{maintenance,foreground_delta_local_builds}'
            )::int8;
            SELECT array_agg(d.id ORDER BY h.score DESC, d.id)
            INTO visible_ids
            FROM public.ii42_query_ids(
                'id_docs_idx'::regclass,
                ARRAY[777]::int4[],
                10,
                NULL
            ) AS h
            JOIN id_docs AS d ON d.ctid = h.ctid;
            IF NOT (910001 = ANY(COALESCE(visible_ids, ARRAY[]::int[]))) THEN
                RAISE EXCEPTION
                    'id shared lexical delta row was not visible: %',
                    visible_ids;
            END IF;
            SELECT public.ii42_generation_cache_state_json(
                'id_docs_idx'::regclass
            )
            INTO state;
            after_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            after_local_builds := (
                state#>>'{maintenance,foreground_delta_local_builds}'
            )::int8;
            IF after_wakeups IS DISTINCT FROM before_wakeups THEN
                RAISE EXCEPTION
                    'covered id lexical delta still woke maintenance: %',
                    state;
            END IF;
            IF after_local_builds IS DISTINCT FROM before_local_builds THEN
                RAISE EXCEPTION
                    'covered id lexical delta built backend-local state: %',
                    state;
            END IF;
        END;
        $$;

        SELECT public.ii42_generation_cache_state('id_docs_idx'::regclass);
        ''',
    )


def run_smoke(
    args: argparse.Namespace,
    pgdata: Path,
    port: int,
    model_path: Path,
) -> None:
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
        SELECT gs, ARRAY['shared', 'base', 'term' || (gs % 17)::text]
        FROM generate_series(1, 5000) gs;
        CREATE INDEX docs_bm25_idx
            ON docs USING ii42 (tokens)
            WITH (
                consistency = 'eventual',
                auto_preload = 1,
                auto_rebuild_threshold = 1000000
            );
        SELECT public.ii42_generation_cache_preload('docs_bm25_idx');
        ''',
    )
    cache_state = generation_cache_state(args, pgdata, port)
    if 'shared_preload_resident=true' not in cache_state:
        raise AssertionError(
            'index was not shared-preload resident before delta write: '
            f'{cache_state}'
        )
    if not shared_preload_resident(args, pgdata, port):
        raise AssertionError(
            'ii42_index_shared_preload_resident did not observe the resident '
            f'shared holder: {cache_state}'
        )
    if 'foreground_delta_offload_wakeups=' not in cache_state:
        raise AssertionError(
            'shared-preload delta offload counter is missing from state: '
            f'{cache_state}'
        )
    if 'pending_maintenance_worker_launches=' not in cache_state:
        raise AssertionError(
            'maintenance launch reservation counter is missing from state: '
            f'{cache_state}'
        )
    if 'shared_preload_base_entries=' not in cache_state:
        raise AssertionError(
            'shared-preload base generation counter is missing from state: '
            f'{cache_state}'
        )
    if 'shared_preload_text_delta_entries=' not in cache_state:
        raise AssertionError(
            'shared-preload text delta generation counter is missing from state: '
            f'{cache_state}'
        )
    if 'shared_preload_tombstone_entries=' not in cache_state:
        raise AssertionError(
            'shared-preload tombstone generation counter is missing from state: '
            f'{cache_state}'
        )
    psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            state jsonb;
        BEGIN
            SELECT public.ii42_generation_cache_state_json(
                'docs_bm25_idx'::regclass
            )
            INTO state;
            IF (state#>>'{shared_preload,available}')::boolean
                    IS DISTINCT FROM true
                OR (state#>>'{shared_preload,resident}')::boolean
                    IS DISTINCT FROM true
                OR (state#>>'{shared_preload,base_entries}')::int4 < 1
                OR (state#>>'{maintenance,foreground_delta_offload_wakeups}')
                    IS NULL
                OR (state#>>'{maintenance,pending_maintenance_worker_launches}')
                    IS NULL
                OR (state#>>'{maintenance,pending_maintenance_worker_launches}')
                    ::int4 < 0
                OR (state#>>'{maintenance,foreground_delta_local_builds}')
                    IS NULL
                OR (state#>>'{debt,pending_writes}')::int8
                    IS DISTINCT FROM 0 THEN
                RAISE EXCEPTION
                    'structured generation cache state mismatch: %',
                    state;
            END IF;
        END;
        $$;
        ''',
    )
    base_state = wait_until_clean(args, pgdata, port)
    base_rebuilds, _, _, _, _ = parse_state(base_state)

    if args.cache_mb > 1:
        psql(
            args,
            pgdata,
            port,
            '''
            ALTER INDEX docs_bm25_idx
                SET (
                    auto_preload = 0,
                    auto_rebuild_threshold = 1000000,
                    auto_rebuild_delta_bytes = 0
                );
            ''',
        )
        psql(
            args,
            pgdata,
            port,
            '''
            /*
             * Use an oversized indexed value to create the same issue #18
             * counter-only shape as unchanged-key eventual updates: the AM
             * sees a fresh tuple and records pending maintenance, but it
             * cannot write a compact delta record for foreground/shared
             * overlay.
             */
            INSERT INTO docs
            SELECT
                900001,
                array_agg(
                    'counter_only_marker_' || gs::text || '_' || md5(gs::text)
                )
            FROM generate_series(1, 5000) AS gs;
            ''',
        )
        # The background worker may converge this state immediately after the
        # insert schedules maintenance, so this scenario asserts the stable
        # outcome rather than a race-prone intermediate pending state. The
        # earlier counter-only block still covers foreground offload/local-build
        # counters.
        counter_only_cache_state = generation_cache_state(args, pgdata, port)
        counter_only_converged_state = wait_until_clean(args, pgdata, port)
        (
            counter_only_rebuilds,
            _,
            _,
            _,
            _,
        ) = parse_state(counter_only_converged_state)
        if counter_only_rebuilds <= base_rebuilds:
            raise AssertionError(
                'auto_preload=0 shared-resident counter-only debt did not '
                'reach background convergence after foreground offload: '
                f'before={base_state}; after={counter_only_converged_state}'
            )
    else:
        counter_only_cache_state = 'skipped_for_1mb_pressure_smoke'
        counter_only_converged_state = 'skipped_for_1mb_pressure_smoke'

    psql(
        args,
        pgdata,
        port,
        '''
        ALTER INDEX docs_bm25_idx
            SET (
                auto_preload = 1,
                auto_rebuild_threshold = 1,
                auto_rebuild_delta_bytes = 0
            );
        SELECT public.ii42_index_try_maintain('docs_bm25_idx'::regclass);
        ALTER INDEX docs_bm25_idx
            SET (auto_rebuild_threshold = 1000000);
        ''',
    )
    base_state = wait_until_clean(args, pgdata, port)
    base_rebuilds, _, _, _, _ = parse_state(base_state)

    psql(
        args,
        pgdata,
        port,
        "INSERT INTO docs VALUES (5001, ARRAY['shared', 'fresh', 'delta']);",
    )
    post_insert_state = maintenance_state(args, pgdata, port)
    psql(
        args,
        pgdata,
        port,
        '''
        SELECT d.id
        FROM public.ii42_query_tokens(
            'docs_bm25_idx'::regclass,
            ARRAY['fresh'],
            10,
            NULL
        ) AS h
        JOIN docs AS d ON d.ctid = h.ctid
        ORDER BY h.score DESC, d.id
        LIMIT 1;
        ''',
    )
    manual_preload_result = psql(
        args,
        pgdata,
        port,
        "SELECT public.ii42_generation_cache_preload('docs_bm25_idx');",
    )
    manual_preload_cache_state = generation_cache_state(args, pgdata, port)
    if 'shared_text_delta_published=true' not in manual_preload_result:
        raise AssertionError(
            'manual preload did not report shared text delta publication: '
            f'{manual_preload_result}'
        )
    if 'shared_tombstone_delta_published=false' not in manual_preload_result:
        raise AssertionError(
            'manual preload reported unexpected tombstone publication: '
            f'{manual_preload_result}'
        )
    if text_delta_entries(manual_preload_cache_state) == 0:
        raise AssertionError(
            'manual generation preload did not publish shared text delta: '
            f'result={manual_preload_result}; '
            f'cache_state={manual_preload_cache_state}'
        )
    psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            state jsonb;
            maintenance_status jsonb;
            maintain_result text;
            before_wakeups int8;
            after_wakeups int8;
            doc_count int4;
            weight_mask real[];
        BEGIN
            SELECT public.ii42_generation_cache_state_json(
                'docs_bm25_idx'::regclass
            )
            INTO state;
            IF (state#>>'{shared_preload,text_delta_current}')::boolean
                    IS DISTINCT FROM true
                OR (
                    state#>>'{shared_holder_effective,lexical_delta_covered}'
                )::boolean IS DISTINCT FROM true
                OR (
                    state
                    #>>'{shared_holder_effective,lexical_delta_publish_due}'
                )::boolean IS DISTINCT FROM false
                OR (
                    state
                    #>>'{shared_holder_effective,needs_background_convergence}'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'manual preload did not mark lexical delta covered: %',
                    state;
            END IF;
            SELECT public.ii42_model_mutable_maintenance_status(
                'docs_bm25_idx'::regclass
            )
            INTO maintenance_status;
            IF (
                    maintenance_status
                    #>>'{shared_holder_readiness,lexical_delta_covered}'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintenance_status
                    #>>'{shared_holder_readiness,lexical_delta_publish_due}'
                )::boolean IS DISTINCT FROM false
                OR (
                    maintenance_status
                    #>>'{shared_holder_readiness,pending_maintenance_worker_launches}'
                ) IS NULL
                THEN
                RAISE EXCEPTION
                    'maintenance status did not expose lexical shared readiness: %',
                    maintenance_status;
            END IF;
            IF (maintenance_status->>'semantic_bridge_configured')::boolean
                    IS DISTINCT FROM false
                OR (maintenance_status->>'is_model_configured')::boolean
                    IS DISTINCT FROM false
                OR (maintenance_status->>'is_generation_configured')::boolean
                    IS DISTINCT FROM false
                OR (
                    maintenance_status
                    #>>'{maintenance,semantic_maintenance_plan,reason}'
                ) <> 'semantic_bridge_unconfigured' THEN
                RAISE EXCEPTION
                    'lexical status should skip semantic maintenance plan: %',
                    maintenance_status;
            END IF;
            before_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            PERFORM d.id
            FROM public.ii42_query_tokens(
                'docs_bm25_idx'::regclass,
                ARRAY['fresh'],
                10,
                NULL
            ) AS h
            JOIN docs AS d ON d.ctid = h.ctid
            ORDER BY h.score DESC, d.id
            LIMIT 1;
            SELECT public.ii42_generation_cache_state_json(
                'docs_bm25_idx'::regclass
            )
            INTO state;
            after_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            IF after_wakeups IS DISTINCT FROM before_wakeups THEN
                RAISE EXCEPTION
                    'covered lexical delta query still woke maintenance: %',
                    state;
            END IF;
            IF (
                SELECT count(*)
                FROM public.ii42_index_maintain_due(10)
            ) IS DISTINCT FROM 0 THEN
                RAISE EXCEPTION
                    'covered lexical delta was still selected as maintain-due: %',
                    state;
            END IF;

            EXECUTE
                'ALTER INDEX docs_bm25_idx SET (auto_rebuild_threshold = 1)';
            SELECT public.ii42_generation_cache_state_json(
                'docs_bm25_idx'::regclass
            )
            INTO state;
            IF (
                state
                #>>'{shared_holder_effective,covered_delta_fold_due}'
            )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'covered lexical delta did not become fold-due: %',
                    state;
            END IF;
            SELECT result
            INTO maintain_result
            FROM public.ii42_index_maintain_due(10)
            WHERE index_oid = 'docs_bm25_idx'::regclass
            LIMIT 1;
            IF maintain_result IS NULL THEN
                RAISE EXCEPTION
                    'covered lexical delta fold was not selected: %',
                    state;
            END IF;
            IF maintain_result NOT LIKE '%maintained=true%' THEN
                RAISE EXCEPTION
                    'covered lexical delta fold did not maintain: %',
                    maintain_result;
            END IF;
            IF maintain_result NOT LIKE '%reason=lightweight_delta_fold%' THEN
                RAISE EXCEPTION
                    'covered lexical delta did not use lightweight fold: %',
                    maintain_result;
            END IF;
            EXECUTE
                'ALTER INDEX docs_bm25_idx '
                || 'SET (auto_rebuild_threshold = 1000000)';
            SELECT public.ii42_generation_cache_state_json(
                'docs_bm25_idx'::regclass
            )
            INTO state;
            IF (state#>>'{debt,pending_writes}')::int8
                    IS DISTINCT FROM 0
                OR (state#>>'{debt,delta_records}')::int8
                    IS DISTINCT FROM 0
                OR (
                    state
                    #>>'{shared_holder_effective,covered_delta_fold_due}'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'covered lexical delta fold left debt behind: %',
                    state;
            END IF;
        END;
        $$;
        ''',
    )
    if state_is_clean(post_insert_state):
        final_mode = 'clean'
        final_state = post_insert_state
        final_cache_state = generation_cache_state(args, pgdata, port)
    else:
        (
            final_mode,
            final_state,
            final_cache_state,
        ) = wait_until_clean_or_shared_delta(args, pgdata, port)

    final_rebuilds, _, _, _, _ = parse_state(final_state)
    if final_mode == 'clean' and final_rebuilds <= base_rebuilds:
        raise AssertionError(
            'insert did not converge through shared-preload maintenance: '
            f'base_state={base_state}; post_insert_state={post_insert_state}; '
            f'final_state={final_state}'
        )
    if final_mode == 'shared_delta':
        result_id = token_result_id(args, pgdata, port, 'fresh')
        if result_id != '5001':
            raise AssertionError(
                'shared text delta generation was resident but fresh row was '
                'not searchable: '
                f'result_id={result_id!r}; final_state={final_state}; '
                f'final_cache_state={final_cache_state}'
            )

    psql(
        args,
        pgdata,
        port,
        "INSERT INTO docs VALUES (5002, ARRAY['shared', 'fresh2', 'delta']);",
    )
    second_post_insert_state = maintenance_state(args, pgdata, port)
    second_final_state, second_final_cache_state = wait_until_token_result(
        args,
        pgdata,
        port,
        'fresh2',
        '5002',
    )
    second_final_mode = (
        'clean' if state_is_clean(second_final_state) else 'shared_delta'
    )

    psql(
        args,
        pgdata,
        port,
        "INSERT INTO docs VALUES (5003, ARRAY['shared', 'doomed', 'delta']);",
    )
    psql(args, pgdata, port, 'DELETE FROM docs WHERE id = 5003;')
    psql(args, pgdata, port, 'VACUUM docs;')
    tombstone_maintain_result = psql(
        args,
        pgdata,
        port,
        "SELECT public.ii42_index_try_maintain('docs_bm25_idx'::regclass);",
    )
    if 'shared_tombstone_delta_published=true' not in tombstone_maintain_result:
        raise AssertionError(
            'shared tombstone maintain did not report tombstone publication: '
            f'{tombstone_maintain_result}'
        )
    tombstone_final_state, tombstone_cache_state = wait_until_shared_tombstone(
        args,
        pgdata,
        port,
    )
    psql(
        args,
        pgdata,
        port,
        '''
        DO $$
        DECLARE
            state jsonb;
            maintenance_status jsonb;
            before_wakeups int8;
            after_wakeups int8;
            doc_count int4;
            weight_mask real[];
        BEGIN
            SELECT public.ii42_generation_cache_state_json(
                'docs_bm25_idx'::regclass
            )
            INTO state;
            IF (state#>>'{shared_preload,tombstone_current}')::boolean
                    IS DISTINCT FROM true
                OR (
                    state#>>'{shared_holder_effective,tombstone_delta_covered}'
                )::boolean IS DISTINCT FROM true
                OR (
                    state
                    #>>'{shared_holder_effective,tombstone_delta_publish_due}'
                )::boolean IS DISTINCT FROM false
                OR (
                    state
                    #>>'{shared_holder_effective,needs_background_convergence}'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'tombstone publish did not mark tombstone delta covered: %',
                    state;
            END IF;
            IF (
                    state
                    #>>'{shared_holder_effective,covered_delta_query_complete}'
                )::boolean IS DISTINCT FROM true
                OR (
                    state
                    #>>'{shared_holder_effective,covered_delta_fold_due}'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'covered shared deltas should complete query without fold pressure: %',
                    state;
            END IF;
            SELECT public.ii42_model_mutable_maintenance_status(
                'docs_bm25_idx'::regclass
            )
            INTO maintenance_status;
            IF (
                    maintenance_status
                    #>>'{shared_holder_readiness,tombstone_delta_covered}'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintenance_status
                    #>>'{shared_holder_readiness,tombstone_delta_publish_due}'
                )::boolean IS DISTINCT FROM false
                OR (
                    maintenance_status
                    #>>'{shared_holder_readiness,lexical_tombstone_delta_query_complete}'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'maintenance status did not expose tombstone shared readiness: %',
                    maintenance_status;
            END IF;
            IF (
                    maintenance_status
                    #>>'{shared_holder_readiness,covered_delta_query_complete}'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintenance_status
                    #>>'{shared_holder_readiness,covered_delta_fold_due}'
                )::boolean IS DISTINCT FROM false THEN
                RAISE EXCEPTION
                    'maintenance status did not expose covered query-complete state: %',
                    maintenance_status;
            END IF;
            before_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            PERFORM d.id
            FROM public.ii42_query_tokens(
                'docs_bm25_idx'::regclass,
                ARRAY['fresh'],
                10,
                NULL
            ) AS h
            JOIN docs AS d ON d.ctid = h.ctid
            ORDER BY h.score DESC, d.id
            LIMIT 1;
            SELECT public.ii42_generation_cache_state_json(
                'docs_bm25_idx'::regclass
            )
            INTO state;
            after_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            IF after_wakeups IS DISTINCT FROM before_wakeups THEN
                RAISE EXCEPTION
                    'covered tombstone delta query still woke maintenance: %',
                    state;
            END IF;
            IF (
                SELECT count(*)
                FROM public.ii42_index_maintain_due(10)
            ) IS DISTINCT FROM 0 THEN
                RAISE EXCEPTION
                    'covered tombstone delta was still selected as maintain-due: %',
                    state;
            END IF;

            IF NOT EXISTS (
                SELECT 1
                FROM public.ii42_query(
                    'docs_bm25_idx'::regclass,
                    '"shared fresh"',
                    10,
                    NULL
                ) AS h
                JOIN docs AS d ON d.ctid = h.ctid
                WHERE d.id = 5001
            ) THEN
                RAISE EXCEPTION
                    'raw phrase query did not see shared text delta: %',
                    state;
            END IF;
            IF EXISTS (
                SELECT 1
                FROM public.ii42_query(
                    'docs_bm25_idx'::regclass,
                    '"shared doomed"',
                    10,
                    NULL
                ) AS h
                JOIN docs AS d ON d.ctid = h.ctid
                WHERE d.id = 5003
            ) THEN
                RAISE EXCEPTION
                    'raw phrase query returned tombstoned shared delta row: %',
                    state;
            END IF;

            before_wakeups := after_wakeups;
            doc_count := (state#>>'{generation,docs}')::int4;
            weight_mask := array_fill(1.0::real, ARRAY[doc_count]);
            PERFORM d.id
            FROM public.ii42_query_tokens(
                'docs_bm25_idx'::regclass,
                ARRAY['fresh'],
                10,
                weight_mask
            ) AS h
            JOIN docs AS d ON d.ctid = h.ctid
            ORDER BY h.score DESC, d.id
            LIMIT 1;
            PERFORM d.id
            FROM public.ii42_query(
                'docs_bm25_idx'::regclass,
                '"shared fresh"',
                10,
                weight_mask
            ) AS h
            JOIN docs AS d ON d.ctid = h.ctid
            ORDER BY h.score DESC, d.id
            LIMIT 1;
            SELECT public.ii42_generation_cache_state_json(
                'docs_bm25_idx'::regclass
            )
            INTO state;
            after_wakeups := (
                state#>>'{maintenance,foreground_delta_offload_wakeups}'
            )::int8;
            IF after_wakeups <= before_wakeups THEN
                RAISE EXCEPTION
                    'masked query bypassed shared-holder delta wakeup: %',
                    state;
            END IF;
        END;
        $$;
        ''',
    )
    doomed_result_ids = token_result_ids(args, pgdata, port, 'doomed')
    if '5003' in doomed_result_ids:
        raise AssertionError(
            'deleted delta row was still searchable after shared tombstone: '
            f'result_ids={doomed_result_ids!r}; '
            f'tombstone_state={tombstone_final_state}; '
            f'tombstone_cache_state={tombstone_cache_state}'
        )

    psql(
        args,
        pgdata,
        port,
        '''
        ALTER INDEX docs_bm25_idx
            SET (auto_rebuild_threshold = 1);
        DO $$
        DECLARE
            state jsonb;
            maintenance_status jsonb;
        BEGIN
            SELECT public.ii42_generation_cache_state_json(
                'docs_bm25_idx'::regclass
            )
            INTO state;
            IF (
                    state
                    #>>'{shared_holder_effective,covered_delta_query_complete}'
                )::boolean IS DISTINCT FROM true
                OR (
                    state
                    #>>'{shared_holder_effective,covered_delta_fold_due}'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'thresholded covered shared deltas should be fold-due: %',
                    state;
            END IF;
            SELECT public.ii42_model_mutable_maintenance_status(
                'docs_bm25_idx'::regclass
            )
            INTO maintenance_status;
            IF (
                    maintenance_status
                    #>>'{shared_holder_readiness,covered_delta_query_complete}'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintenance_status
                    #>>'{shared_holder_readiness,covered_delta_fold_due}'
                )::boolean IS DISTINCT FROM true THEN
                RAISE EXCEPTION
                    'maintenance status should expose thresholded fold pressure: %',
                    maintenance_status;
            END IF;
            IF (
                    maintenance_status
                    #>>'{shared_holder_readiness,lightweight_multi_delta_fold_candidate}'
                )::boolean IS DISTINCT FROM true
                OR (
                    maintenance_status
                    #>>'{maintenance,lightweight_multi_delta_fold_candidate}'
                )::boolean IS DISTINCT FROM true
                OR maintenance_status
                    #>>'{maintenance,current_fold_strategy}'
                    <> 'lightweight_multi_delta_fold'
                OR (
                        maintenance_status
                        #>>'{maintenance,lightweight_multi_delta_fold_execution_ready}'
                    )::boolean IS DISTINCT FROM true
                OR maintenance_status
                    #>>'{maintenance,lightweight_multi_delta_fold_blocker}'
                    <> 'none'
                OR maintenance_status
                    #>>'{maintenance,next_implementation_step}'
                    <> 'run_lightweight_multi_delta_fold'
                OR maintenance_status
                    #>>'{maintenance,target_fold_strategy}'
                    <> 'lightweight_multi_delta_fold' THEN
                RAISE EXCEPTION
                    'maintenance status should expose lightweight fold candidate: %',
                    maintenance_status;
            END IF;
        END;
        $$;
        DO $$
        DECLARE
            maintain_result text;
        BEGIN
            SELECT result
            INTO maintain_result
            FROM public.ii42_index_maintain_due(1)
            WHERE index_oid = 'docs_bm25_idx'::regclass
            LIMIT 1;
            IF maintain_result IS NULL THEN
                RAISE EXCEPTION
                    'covered fold-due index was not selected by maintain_due';
            END IF;
            IF maintain_result NOT LIKE '%reason=lightweight_delta_fold%' THEN
                RAISE EXCEPTION
                    'covered fold-due index did not use lightweight fold: %',
                    maintain_result;
            END IF;
        END;
        $$;
        ''',
    )
    folded_state, folded_cache_state = wait_until_folded_clean_without_deltas(
        args,
        pgdata,
        port,
    )
    folded_rebuilds, _, _, _, _ = parse_state(folded_state)
    if folded_rebuilds <= base_rebuilds:
        raise AssertionError(
            'lightweight fold did not advance the base generation: '
            f'base_state={base_state}; folded_state={folded_state}'
        )
    fresh_result_id = token_result_id(args, pgdata, port, 'fresh')
    fresh2_result_id = token_result_id(args, pgdata, port, 'fresh2')
    folded_doomed_result_ids = token_result_ids(args, pgdata, port, 'doomed')
    if fresh_result_id != '5001' or fresh2_result_id != '5002':
        raise AssertionError(
            'lightweight fold lost appended rows: '
            f'fresh={fresh_result_id!r}; fresh2={fresh2_result_id!r}; '
            f'folded_state={folded_state}; '
            f'folded_cache_state={folded_cache_state}'
        )
    if '5003' in folded_doomed_result_ids:
        raise AssertionError(
            'lightweight fold resurrected deleted row: '
            f'result_ids={folded_doomed_result_ids!r}; '
            f'folded_state={folded_state}; '
            f'folded_cache_state={folded_cache_state}'
        )

    psql(
        args,
        pgdata,
        port,
        '''
        ALTER SYSTEM SET ii42.maintenance_rebuild_memory_budget = '2MB';
        SELECT pg_reload_conf();
        SELECT pg_sleep(0.2);
        ''',
    )
    compact_publish_result = psql(
        args,
        pgdata,
        port,
        '''
        ALTER INDEX docs_bm25_idx
            SET (
                auto_rebuild_threshold = 1,
                auto_rebuild_delta_bytes = 0
            );
        INSERT INTO docs
        VALUES (5004, ARRAY['shared', 'compact', 'fold']);
        SELECT public.ii42_index_try_maintain('docs_bm25_idx'::regclass);
        ''',
    )
    psql(
        args,
        pgdata,
        port,
        '''
        ALTER SYSTEM RESET ii42.maintenance_rebuild_memory_budget;
        SELECT pg_reload_conf();
        ''',
    )
    if 'maintained=true' not in compact_publish_result:
        raise AssertionError(
            'compact/spill fold smoke did not run maintenance: '
            f'{compact_publish_result}'
        )
    if 'builder=standard' in compact_publish_result:
        raise AssertionError(
            'compact/spill fold smoke unexpectedly used standard builder: '
            f'{compact_publish_result}'
        )
    if 'shared_preload_published=true' not in compact_publish_result:
        raise AssertionError(
            'compact/spill fold did not publish the rebuilt base to shared '
            f'holder: {compact_publish_result}'
        )
    compact_result_id = token_result_id(args, pgdata, port, 'compact')
    if compact_result_id != '5004':
        raise AssertionError(
            'compact/spill shared-preload fold lost appended row: '
            f'result_id={compact_result_id!r}; '
            f'maintain_result={compact_publish_result}'
        )
    compact_cache_state = generation_cache_state(args, pgdata, port)
    if 'shared_preload_resident=true' not in compact_cache_state:
        raise AssertionError(
            'compact/spill shared-preload fold did not leave base resident: '
            f'maintain_result={compact_publish_result}; '
            f'cache_state={compact_cache_state}'
        )

    field_aware_shared_delta_state = run_field_aware_shared_delta_smoke(
        args,
        pgdata,
        port,
    )
    id_shared_delta_state = run_id_shared_delta_smoke(
        args,
        pgdata,
        port,
    )
    shared_evidence_cache_state = run_shared_evidence_resident_smoke(
        args,
        pgdata,
        port,
    )
    generic_pressure_bm25_state = run_shared_generic_pressure_bm25_smoke(
        args,
        pgdata,
        port,
    )
    shared_semantic_setup_state = run_shared_semantic_delta_resident_miss_smoke(
        args,
        pgdata,
        port,
        model_path,
    )
    shared_semantic_failed_publish_state = (
        run_shared_semantic_delta_failed_publish_smoke(
            args,
            pgdata,
            port,
        )
    )
    shared_semantic_connection_pool_state = (
        run_shared_semantic_delta_connection_pool_smoke(
            args,
            pgdata,
            port,
        )
    )

    stop_cluster(args, pgdata)
    start_cluster(args, pgdata)
    shared_semantic_preload_state = (
        run_shared_semantic_delta_preload_after_restart_smoke(
            args,
            pgdata,
            port,
        )
    )

    stop_cluster(args, pgdata)
    start_cluster(args, pgdata)
    shared_semantic_republish_state = (
        run_shared_semantic_delta_republish_after_restart_smoke(
            args,
            pgdata,
            port,
        )
    )
    shared_semantic_delete_due_state = (
        run_shared_semantic_delta_delete_due_smoke(
            args,
            pgdata,
            port,
        )
    )

    print('base_state=' + base_state)
    print('counter_only_cache_state=' + counter_only_cache_state)
    print('counter_only_converged_state=' + counter_only_converged_state)
    print('post_insert_state=' + post_insert_state)
    print('manual_preload_result=' + manual_preload_result)
    print('manual_preload_cache_state=' + manual_preload_cache_state)
    print('final_mode=' + final_mode)
    print('final_state=' + final_state)
    print('final_cache_state=' + final_cache_state)
    print('second_post_insert_state=' + second_post_insert_state)
    print('second_final_mode=' + second_final_mode)
    print('second_final_state=' + second_final_state)
    print('second_final_cache_state=' + second_final_cache_state)
    print('tombstone_maintain_result=' + tombstone_maintain_result)
    print('tombstone_final_state=' + tombstone_final_state)
    print('tombstone_cache_state=' + tombstone_cache_state)
    print('folded_state=' + folded_state)
    print('folded_cache_state=' + folded_cache_state)
    print('compact_publish_result=' + compact_publish_result)
    print('compact_cache_state=' + compact_cache_state)
    print('field_aware_shared_delta_state=' + field_aware_shared_delta_state)
    print('id_shared_delta_state=' + id_shared_delta_state)
    print('shared_evidence_cache_state=' + shared_evidence_cache_state)
    print('generic_pressure_bm25_state=' + generic_pressure_bm25_state)
    print('shared_semantic_setup_state=' + shared_semantic_setup_state)
    print(
        'shared_semantic_failed_publish_state='
        + shared_semantic_failed_publish_state
    )
    print(
        'shared_semantic_connection_pool_state='
        + shared_semantic_connection_pool_state
    )
    print(
        'shared_semantic_preload_state='
        + shared_semantic_preload_state
    )
    print(
        'shared_semantic_republish_state='
        + shared_semantic_republish_state
    )
    print(
        'shared_semantic_delete_due_state='
        + shared_semantic_delete_due_state
    )


def main() -> None:
    args = parse_args()
    workdir = Path(tempfile.mkdtemp(
        prefix='ii42_shared_delta_wakeup_',
        dir='/tmp',
    ))
    pgdata = workdir / 'pgdata'
    port = free_port()
    model_path = write_model_checkout(workdir)

    try:
        init_cluster(args, pgdata, port)
        run_smoke(args, pgdata, port, model_path)
        print('shared-preload delta debt wakeup smoke passed')
    finally:
        stop_cluster(args, pgdata)
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)
        else:
            print(f'kept temporary cluster at {workdir}')


if __name__ == '__main__':
    main()

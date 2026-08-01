#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import psycopg

from ii42_test_support import extension_control_root
from test_p2_mutable_lifecycle_smoke import (
    cache_state,
    configure_cluster,
    connect,
    run,
    sql_literal,
    start_cluster,
    stop_cluster,
)


QUERY = 'semantic retrieval database evidence'
REQUIRED_MODEL_CLUSTER_SETTINGS = (
    'shared_preload_libraries',
    'shared_generation_cache_size',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Validate exact incremental publication and bounded consolidation '
            'of the unified mutable-delta cache.'
        ),
    )
    parser.add_argument(
        '--pg-bin',
        type=Path,
        default=Path('/opt/homebrew/opt/postgresql@18/bin'),
    )
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--extension-libdir', type=Path)
    parser.add_argument('--extension-control-dir', type=Path)
    parser.add_argument('--port', type=int, default=55583)
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def setup(
    connection: psycopg.Connection[Any],
    model_path: Path,
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            CREATE EXTENSION ii42;
            CREATE SCHEMA cap2_incremental;
            CREATE TABLE cap2_incremental.docs (
                id text PRIMARY KEY,
                body text NOT NULL
            );
            INSERT INTO cap2_incremental.docs VALUES
                ('base-a', 'semantic retrieval baseline database'),
                ('base-b', 'clinical evidence and cardiovascular treatment'),
                ('base-c', 'astronomy telescope galaxy observation');
            CREATE INDEX docs_idx
            ON cap2_incremental.docs
            USING ii42 (body)
            WITH (
                sae = true,
                model_path = {sql_literal(str(model_path))},
                consistency = eventual,
                auto_rebuild_threshold = 1000000,
                auto_rebuild_delta_bytes = 1000000000
            );
            """
        )


def validate_model_cluster_config(data_dir: Path) -> None:
    config = (data_dir / 'postgresql.conf').read_text(encoding='utf-8')
    missing = [
        setting
        for setting in REQUIRED_MODEL_CLUSTER_SETTINGS
        if setting not in config
    ]
    if missing:
        raise AssertionError(
            'model-backed CAP-2 cluster is missing required settings: '
            f'{missing}'
        )


def query_rows(
    connection: psycopg.Connection[Any],
    *,
    oracle: bool,
) -> list[tuple[str, float]]:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT set_config("
            "'ii42.test_unified_overlay_oracle', %s, false)",
            ('on' if oracle else 'off',),
        )
        cursor.execute(
            """
            SELECT source.id, hit.score::float8
            FROM ii42_search(
                'cap2_incremental.docs_idx'::regclass,
                %s,
                100
            ) AS hit
            JOIN cap2_incremental.docs AS source
              ON source.ctid = hit.ctid
            ORDER BY hit.score DESC, source.id
            """,
            (QUERY,),
        )
        return [(str(row[0]), float(row[1])) for row in cursor.fetchall()]


def rows_match(
    left: list[tuple[str, float]],
    right: list[tuple[str, float]],
) -> bool:
    if len(left) != len(right):
        return False
    return all(
        left_id == right_id and abs(left_score - right_score) <= 1e-4
        for (left_id, left_score), (right_id, right_score)
        in zip(left, right, strict=True)
    )


def wait_for_current_cache(
    connection: psycopg.Connection[Any],
    *,
    timeout_seconds: float = 30.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_state: dict[str, Any] = {}
    while time.monotonic() < deadline:
        query_rows(connection, oracle=False)
        last_state = cache_state(
            connection,
            'cap2_incremental.docs_idx',
        )
        shared = last_state['shared_preload']
        if shared['unified_delta_cache_current']:
            return last_state
        time.sleep(0.02)
    raise AssertionError(
        'unified delta cache did not become current: '
        f'{json.dumps(last_state, sort_keys=True)}'
    )


def append_document(
    connection: psycopg.Connection[Any],
    number: int,
) -> None:
    repeated = ' '.join(
        [
            'semantic',
            'retrieval',
            'database',
            'evidence',
            f'cap2token{number}',
        ]
        * 24
    )
    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO cap2_incremental.docs (id, body)
            VALUES (%s, %s)
            """,
            (f'delta-{number:02d}', repeated),
        )


def mutate_ancestor_document(
    connection: psycopg.Connection[Any],
    action: str,
) -> None:
    with connection.cursor() as cursor:
        if action == 'update_base':
            cursor.execute(
                """
                UPDATE cap2_incremental.docs
                SET body = %s
                WHERE id = 'base-a'
                """,
                (
                    'semantic retrieval database evidence '
                    'cap2updatedbase',
                ),
            )
        elif action == 'delete_parent_delta':
            cursor.execute(
                """
                DELETE FROM cap2_incremental.docs
                WHERE id = 'delta-01'
                """
            )
        elif action == 'vacuum_tombstones':
            cursor.execute('VACUUM cap2_incremental.docs')
        else:
            raise ValueError(f'unsupported mutation action: {action}')


def raw_state_integer(state: dict[str, Any], name: str) -> int:
    raw_state = str(state.get('raw_state', ''))
    match = re.search(
        rf'(?:^|, ){re.escape(name)}=([0-9]+)',
        raw_state,
    )
    if match is None:
        raise AssertionError(f'cache state is missing {name}: {raw_state}')
    return int(match.group(1))


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    initdb = args.pg_bin / 'initdb'
    pg_ctl = args.pg_bin / 'pg_ctl'

    with tempfile.TemporaryDirectory(
        prefix='ii42_cap2_incremental_',
    ) as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        run(
            [
                str(initdb),
                '-D',
                str(data_dir),
                '-A',
                'trust',
                '-U',
                'postgres',
            ]
        )
        configure_cluster(
            data_dir,
            socket_dir,
            args.port,
            args.extension_libdir,
            args.extension_control_dir,
        )
        validate_model_cluster_config(data_dir)

        started = False
        connection: psycopg.Connection[Any] | None = None
        observations: list[dict[str, Any]] = []
        mutation_observations: list[dict[str, Any]] = []
        try:
            start_cluster(pg_ctl, data_dir, log_path)
            started = True
            connection = connect(socket_dir, args.port)
            setup(connection, args.model_path)

            for number in range(1, 11):
                append_started = time.perf_counter()
                append_document(connection, number)
                append_ms = (
                    time.perf_counter() - append_started
                ) * 1000.0
                state = wait_for_current_cache(connection)
                normal_rows = query_rows(connection, oracle=False)
                oracle_rows = query_rows(connection, oracle=True)
                shared = state['shared_preload']
                observations.append(
                    {
                        'append_number': number,
                        'append_ms': round(append_ms, 3),
                        'delta_records': raw_state_integer(
                            state,
                            'delta_records',
                        ),
                        'delta_bytes': raw_state_integer(
                            state,
                            'delta_bytes',
                        ),
                        'delta_data_pages': raw_state_integer(
                            state,
                            'delta_data_pages',
                        ),
                        'chain_depth': int(
                            shared[
                                'unified_delta_current_chain_depth'
                            ]
                        ),
                        'segment_records': int(
                            shared[
                                'unified_delta_current_segment_records'
                            ]
                        ),
                        'segment_bytes': int(
                            shared[
                                'unified_delta_current_segment_bytes'
                            ]
                        ),
                        'pressure_active_bytes': int(
                            shared['delta_pressure']['active_bytes']
                        ),
                        'unified_delta_cache_entries': int(
                            shared['unified_delta_cache_entries']
                        ),
                        'full_publishes': int(
                            shared['unified_delta_full_publishes']
                        ),
                        'incremental_publishes': int(
                            shared['unified_delta_incremental']['publishes']
                        ),
                        'incremental_records': int(
                            shared['unified_delta_incremental']['records']
                        ),
                        'incremental_bytes': int(
                            shared['unified_delta_incremental']['bytes']
                        ),
                        'incremental_timing_samples': int(
                            shared[
                                'unified_delta_incremental'
                            ]['timing_samples']
                        ),
                        'incremental_last_publish_us': int(
                            shared[
                                'unified_delta_incremental'
                            ]['last_publish_us']
                        ),
                        'incremental_last_append_lock_us': int(
                            shared[
                                'unified_delta_incremental'
                            ]['last_append_lock_us']
                        ),
                        'normal_matches_oracle': rows_match(
                            normal_rows,
                            oracle_rows,
                        ),
                    }
                )

            for action in (
                'update_base',
                'delete_parent_delta',
                'vacuum_tombstones',
            ):
                mutate_ancestor_document(connection, action)
                state = wait_for_current_cache(connection)
                normal_rows = query_rows(connection, oracle=False)
                oracle_rows = query_rows(connection, oracle=True)
                shared = state['shared_preload']
                mutation_observations.append(
                    {
                        'action': action,
                        'chain_depth': int(
                            shared[
                                'unified_delta_current_chain_depth'
                            ]
                        ),
                        'segment_records': int(
                            shared[
                                'unified_delta_current_segment_records'
                            ]
                        ),
                        'full_publishes': int(
                            shared['unified_delta_full_publishes']
                        ),
                        'incremental_publishes': int(
                            shared['unified_delta_incremental']['publishes']
                        ),
                        'normal_matches_oracle': rows_match(
                            normal_rows,
                            oracle_rows,
                        ),
                    }
                )
        except Exception:
            if log_path.exists():
                print(
                    log_path.read_text(
                        encoding='utf-8',
                        errors='replace',
                    )
                )
            raise
        finally:
            if connection is not None:
                connection.close()
            if started:
                stop_cluster(pg_ctl, data_dir)

    chain_depths = [
        observation['chain_depth']
        for observation in observations
    ]
    page_counts = [
        observation['delta_data_pages']
        for observation in observations
    ]
    growing_chain = observations[:8]
    final = observations[-1]
    gates = {
        'first_publish_is_full_root': (
            observations[0]['chain_depth'] == 1
            and observations[0]['full_publishes'] >= 1
        ),
        'small_appends_compile_one_record_segments': all(
            observation['segment_records'] == 1
            for observation in observations
            if observation['chain_depth'] > 1
        ),
        'chain_reaches_bounded_depth': max(chain_depths) == 8,
        'incremental_chain_pressure_counts_parent_segments': all(
            current['pressure_active_bytes']
                > previous['pressure_active_bytes']
            for previous, current in zip(
                growing_chain[:-1],
                growing_chain[1:],
                strict=True,
            )
        ),
        'consolidation_retires_stale_chain': all(
            observation['unified_delta_cache_entries']
                == observation['chain_depth']
            for observation in observations
        ),
        'ninth_append_consolidates_chain': (
            observations[7]['chain_depth'] == 8
            and observations[8]['chain_depth'] == 1
            and observations[8]['full_publishes']
                > observations[7]['full_publishes']
        ),
        'post_consolidation_append_is_incremental': (
            observations[9]['chain_depth'] == 2
            and observations[9]['incremental_publishes']
                > observations[8]['incremental_publishes']
        ),
        'incremental_counters_cover_tail_only': (
            final['incremental_publishes'] >= 8
            and final['incremental_records']
                == final['incremental_publishes']
        ),
        'incremental_timing_is_recorded': (
            final['incremental_timing_samples']
                == final['incremental_publishes']
            and final['incremental_last_publish_us'] > 0
            and final['incremental_last_append_lock_us'] > 0
        ),
        'durable_delta_crosses_page_boundary': max(page_counts) > min(
            page_counts
        ),
        'every_generation_matches_full_overlay_oracle': all(
            observation['normal_matches_oracle']
            for observation in observations
        ),
        'ancestor_update_and_delete_are_incremental': (
            mutation_observations[0]['chain_depth'] == 3
            and mutation_observations[0]['segment_records'] == 1
            and mutation_observations[1]['chain_depth'] == 3
            and mutation_observations[1]['incremental_publishes']
                == mutation_observations[0]['incremental_publishes']
            and mutation_observations[2]['chain_depth'] == 4
            and mutation_observations[2]['segment_records'] >= 1
            and mutation_observations[2]['incremental_publishes']
                > final['incremental_publishes']
        ),
        'ancestor_tombstones_match_full_overlay_oracle': all(
            observation['normal_matches_oracle']
            for observation in mutation_observations
        ),
    }
    return {
        'gates': gates,
        'passed_gates': sum(gates.values()),
        'total_gates': len(gates),
        'all_gates_passed': all(gates.values()),
        'observations': observations,
        'mutation_observations': mutation_observations,
    }


def main() -> None:
    args = parse_args()
    args.model_path = args.model_path.expanduser().resolve()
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

    report = run_audit(args)
    rendered = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')
    if not report['all_gates_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

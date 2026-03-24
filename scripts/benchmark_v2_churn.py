from __future__ import annotations

import json
import random
import re
import statistics
import time
from dataclasses import asdict
from dataclasses import dataclass

import psycopg


DB_NAME = 'psql_bm25s_v2_churn_bench'
DOC_COUNT = 5000
DOC_LEN = 24
VOCAB_SIZE = 4000
QUERY_COUNT = 100
TOP_K = 20
CYCLE_COUNT = 6
INSERT_PER_CYCLE = 50
UPDATE_PER_CYCLE = 50
DELETE_PER_CYCLE = 50
SEED = 20260324


@dataclass
class QueryStats:
    avg_ms: float
    p50_ms: float
    p95_ms: float
    qps: float


@dataclass
class ModeConfig:
    table_name: str
    reloptions: str


def random_doc(rng: random.Random) -> list[int]:
    return [rng.randrange(VOCAB_SIZE) for _ in range(DOC_LEN)]


def make_docs(count: int, rng: random.Random) -> list[tuple[int, list[int]]]:
    return [(i + 1, random_doc(rng)) for i in range(count)]


def make_queries(count: int, rng: random.Random) -> list[list[int]]:
    queries: list[list[int]] = []
    for _ in range(count):
        query_len = rng.randint(2, 5)
        queries.append([rng.randrange(VOCAB_SIZE) for _ in range(query_len)])
    return queries


def measure_query(
    cur: psycopg.Cursor,
    index_name: str,
    queries: list[list[int]],
) -> QueryStats:
    latencies_ms: list[float] = []
    for query in queries:
        start = time.perf_counter()
        cur.execute(
            '''
            SELECT *
            FROM public.psql_bm25s_search_ids_result(
                %s::regclass,
                %s::int4[],
                %s,
                NULL
            )
            ''',
            (index_name, query, TOP_K),
        )
        cur.fetchone()
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    total_ms = sum(latencies_ms)
    return QueryStats(
        avg_ms=total_ms / len(latencies_ms),
        p50_ms=statistics.median(latencies_ms),
        p95_ms=sorted(latencies_ms)[int(len(latencies_ms) * 0.95) - 1],
        qps=(len(latencies_ms) * 1000.0) / total_ms,
    )


def maintenance_state(cur: psycopg.Cursor, index_name: str) -> str:
    cur.execute(
        '''
        SELECT public.psql_bm25s_index_maintenance_state(%s::regclass)
        ''',
        (index_name,),
    )
    return str(cur.fetchone()[0])


def parse_rebuild_count(state: str) -> int:
    match = re.search(r'rebuilds=(\d+)', state)
    if match is None:
        raise ValueError(f'could not parse rebuild count from: {state}')
    return int(match.group(1))


def setup_table(
    cur: psycopg.Cursor,
    docs: list[tuple[int, list[int]]],
    mode: ModeConfig,
) -> None:
    cur.execute(f'DROP TABLE IF EXISTS {mode.table_name} CASCADE')
    cur.execute(
        f'''
        CREATE TABLE {mode.table_name} (
            id int PRIMARY KEY,
            token_ids int4[] NOT NULL
        )
        '''
    )
    cur.executemany(
        f'INSERT INTO {mode.table_name} (id, token_ids) VALUES (%s, %s)',
        docs,
    )
    cur.execute(
        f'''
        CREATE INDEX {mode.table_name}_bm25_idx
            ON {mode.table_name} USING psql_bm25s (token_ids)
            WITH ({mode.reloptions})
        '''
    )


def vacuum_table(db_name: str, table_name: str) -> float:
    start = time.perf_counter()
    with psycopg.connect(f'dbname={db_name}', autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(f'VACUUM {table_name}')
    return (time.perf_counter() - start) * 1000.0


def apply_cycle(
    cur: psycopg.Cursor,
    db_name: str,
    mode: ModeConfig,
    rng: random.Random,
    next_id: int,
    active_ids: list[int],
) -> tuple[int, list[int], dict[str, object]]:
    insert_rows: list[tuple[int, list[int]]] = []
    update_rows: list[tuple[list[int], int]] = []
    delete_ids = rng.sample(active_ids, DELETE_PER_CYCLE)
    surviving_ids = [doc_id for doc_id in active_ids if doc_id not in delete_ids]

    for _ in range(INSERT_PER_CYCLE):
        insert_rows.append((next_id, random_doc(rng)))
        surviving_ids.append(next_id)
        next_id += 1

    update_targets = rng.sample(surviving_ids, UPDATE_PER_CYCLE)
    for doc_id in update_targets:
        update_rows.append((random_doc(rng), doc_id))

    start = time.perf_counter()
    cur.executemany(
        f'INSERT INTO {mode.table_name} (id, token_ids) VALUES (%s, %s)',
        insert_rows,
    )
    cur.executemany(
        f'UPDATE {mode.table_name} SET token_ids = %s WHERE id = %s',
        update_rows,
    )
    cur.executemany(
        f'DELETE FROM {mode.table_name} WHERE id = %s',
        [(doc_id,) for doc_id in delete_ids],
    )
    cur.connection.commit()
    commit_ms = (time.perf_counter() - start) * 1000.0

    vacuum_ms = vacuum_table(db_name, mode.table_name)
    state = maintenance_state(cur, f'{mode.table_name}_bm25_idx')

    return next_id, surviving_ids, {
        'commit_ms': commit_ms,
        'vacuum_ms': vacuum_ms,
        'maintenance_state': state,
        'rebuild_count': parse_rebuild_count(state),
    }


def summarize_mode(cycles: list[dict[str, object]]) -> dict[str, float]:
    qps_values = [float(cycle['query']['qps']) for cycle in cycles]
    commit_values = [float(cycle['commit_ms']) for cycle in cycles]
    vacuum_values = [float(cycle['vacuum_ms']) for cycle in cycles]
    rebuild_increments = [
        int(cycles[i]['rebuild_count']) - int(cycles[i - 1]['rebuild_count'])
        for i in range(1, len(cycles))
    ]

    return {
        'median_qps': statistics.median(qps_values),
        'min_qps': min(qps_values),
        'max_qps': max(qps_values),
        'avg_commit_ms': statistics.mean(commit_values),
        'avg_vacuum_ms': statistics.mean(vacuum_values),
        'final_rebuild_count': int(cycles[-1]['rebuild_count']),
        'max_rebuild_increment': max(rebuild_increments, default=0),
    }


def main() -> None:
    rng = random.Random(SEED)
    docs = make_docs(DOC_COUNT, rng)
    queries = make_queries(QUERY_COUNT, rng)
    modes = [
        ModeConfig(
            table_name='docs_auto_eager',
            reloptions=(
                "method = 'lucene', idf_method = 'lucene', "
                'auto_rebuild_threshold = 0'
            ),
        ),
        ModeConfig(
            table_name='docs_auto_threshold_count',
            reloptions=(
                "method = 'lucene', idf_method = 'lucene', "
                'auto_rebuild_threshold = 1000'
            ),
        ),
        ModeConfig(
            table_name='docs_auto_threshold_tuned',
            reloptions=(
                "method = 'lucene', idf_method = 'lucene', "
                'auto_rebuild_threshold = 1000, '
                'auto_rebuild_delta_bytes = 50000, '
                'auto_rebuild_churn_ratio = 0.05'
            ),
        ),
    ]

    with psycopg.connect('dbname=postgres', autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(f'DROP DATABASE IF EXISTS {DB_NAME}')
            cur.execute(f'CREATE DATABASE {DB_NAME}')

    output: dict[str, object] = {
        'db_name': DB_NAME,
        'doc_count': DOC_COUNT,
        'doc_len': DOC_LEN,
        'query_count': QUERY_COUNT,
        'top_k': TOP_K,
        'cycle_count': CYCLE_COUNT,
        'insert_per_cycle': INSERT_PER_CYCLE,
        'update_per_cycle': UPDATE_PER_CYCLE,
        'delete_per_cycle': DELETE_PER_CYCLE,
        'modes': {},
    }

    with psycopg.connect(f'dbname={DB_NAME}') as conn:
        with conn.cursor() as cur:
            cur.execute('CREATE EXTENSION psql_bm25s')
            for mode in modes:
                setup_table(cur, docs, mode)
            conn.commit()

            for mode in modes:
                active_ids = [doc_id for doc_id, _ in docs]
                next_id = DOC_COUNT + 1
                baseline = measure_query(
                    cur,
                    f'{mode.table_name}_bm25_idx',
                    queries,
                )
                mode_cycles: list[dict[str, object]] = [{
                    'cycle': 0,
                    'query': asdict(baseline),
                    'commit_ms': 0.0,
                    'vacuum_ms': 0.0,
                    'maintenance_state': maintenance_state(
                        cur,
                        f'{mode.table_name}_bm25_idx',
                    ),
                    'rebuild_count': parse_rebuild_count(
                        maintenance_state(cur, f'{mode.table_name}_bm25_idx')
                    ),
                }]

                for cycle in range(1, CYCLE_COUNT + 1):
                    next_id, active_ids, cycle_info = apply_cycle(
                        cur,
                        DB_NAME,
                        mode,
                        rng,
                        next_id,
                        active_ids,
                    )
                    cycle_info['cycle'] = cycle
                    cycle_info['query'] = asdict(
                        measure_query(cur, f'{mode.table_name}_bm25_idx', queries)
                    )
                    mode_cycles.append(cycle_info)

                output['modes'][mode.table_name] = {
                    'config': asdict(mode),
                    'cycles': mode_cycles,
                    'summary': summarize_mode(mode_cycles),
                }

    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

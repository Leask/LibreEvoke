#!/usr/bin/env python3
"""Measure a read-only b8/b16 bound projection over II42 forward rows."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import psycopg


DEFAULT_QUERIES = (
    'cancer immunotherapy biomarkers',
    'graph neural network optimization',
    'protein structure prediction',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', required=True)
    parser.add_argument('--index', required=True)
    parser.add_argument('--lexical-dims', type=int, required=True)
    parser.add_argument('--semantic-dims', type=int, required=True)
    parser.add_argument('--field-count', type=int, default=1)
    parser.add_argument('--query', action='append', dest='queries')
    parser.add_argument('--k', type=int, default=50)
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def bind_probe(cursor: psycopg.Cursor[Any]) -> None:
    cursor.execute(
        """
        CREATE OR REPLACE FUNCTION pg_temp.ii42_forward_bound_cost(
            regclass,
            int4[],
            real[],
            int4[],
            int4
        ) RETURNS jsonb
        AS '$libdir/ii42', 'ii42_test_query_forward_bound_cost'
        LANGUAGE C CALLED ON NULL INPUT
        """
    )


def expand_query(
    encoded: dict[str, Any],
    lexical_dims: int,
    semantic_dims: int,
    field_count: int,
) -> tuple[list[int], list[float]]:
    atoms = encoded.get('atoms')
    weights = encoded.get('weights')
    if not isinstance(atoms, list) or not isinstance(weights, list):
        raise ValueError('encoder response has no atom and weight arrays')
    if len(atoms) != len(weights):
        raise ValueError('encoder atom and weight arrays differ in length')

    lexical_total = lexical_dims * field_count
    source_dims = lexical_dims + semantic_dims
    expanded: list[tuple[int, float]] = []
    for atom_value, weight_value in zip(atoms, weights, strict=True):
        atom = int(atom_value)
        weight = float(weight_value)
        if atom < 0 or atom >= source_dims:
            raise ValueError(f'encoder atom {atom} is outside the contract')
        for field_index in range(field_count):
            if atom < lexical_dims:
                term_id = field_index * lexical_dims + atom
            else:
                term_id = (
                    lexical_total
                    + field_index * semantic_dims
                    + atom
                    - lexical_dims
                )
            expanded.append((term_id, weight))

    expanded.sort(key=lambda pair: pair[0])
    merged: list[tuple[int, float]] = []
    for term_id, weight in expanded:
        if merged and merged[-1][0] == term_id:
            merged[-1] = (term_id, merged[-1][1] + weight)
        else:
            merged.append((term_id, weight))
    return (
        [term_id for term_id, _weight in merged],
        [weight for _term_id, weight in merged],
    )


def filter_slots(document_count: int, modulus: int | None) -> list[int] | None:
    if modulus is None:
        return None
    return list(range(0, document_count, modulus))


def gate_level(level: dict[str, Any], filter_name: str) -> dict[str, Any]:
    posting_fraction = float(level['posting_fraction'])
    row_byte_fraction = float(level['row_byte_fraction'])
    metadata_bytes = int(level['projected_bound_bytes'])
    selected_row_bytes = int(level['competitive_row_bytes'])
    full_row_bytes = int(level['allowed_row_bytes'])
    return {
        'topk_contained': bool(level['topk_contained']),
        'posting_reduction_at_least_50pct': posting_fraction <= 0.5,
        'row_byte_reduction_at_least_50pct': row_byte_fraction <= 0.5,
        'query_metadata_plus_rows_below_direct_rows': (
            metadata_bytes + selected_row_bytes < full_row_bytes
        ),
        'promotion_gate': (
            filter_name == 'p025'
            and bool(level['topk_contained'])
            and posting_fraction <= 0.5
            and row_byte_fraction <= 0.5
            and metadata_bytes + selected_row_bytes < full_row_bytes
        ),
    }


def main() -> int:
    args = parse_args()
    if (
        args.lexical_dims <= 0
        or args.semantic_dims <= 0
        or args.field_count <= 0
        or args.k <= 0
    ):
        raise SystemExit('dimensions, field count, and k must be positive')

    queries = args.queries or list(DEFAULT_QUERIES)
    filters: tuple[tuple[str, int | None], ...] = (
        ('p005', 200),
        ('p025', 40),
        ('p100', 10),
        ('unfiltered', None),
    )
    rows: list[dict[str, Any]] = []

    with psycopg.connect(args.dsn, autocommit=True) as connection:
        with connection.cursor() as cursor:
            bind_probe(cursor)
            cursor.execute(
                'SELECT ii42_index_generation_status_internal(%s::regclass)',
                (args.index,),
            )
            root_before = cursor.fetchone()[0]
            document_count = int(root_before['docs'])
            for query_text in queries:
                cursor.execute(
                    'SELECT ii42_encode_text_internal(%s::regclass, %s)',
                    (args.index, query_text),
                )
                encoded = cursor.fetchone()[0]
                query_ids, query_weights = expand_query(
                    encoded,
                    args.lexical_dims,
                    args.semantic_dims,
                    args.field_count,
                )
                for filter_name, modulus in filters:
                    slots = filter_slots(document_count, modulus)
                    started = time.perf_counter()
                    cursor.execute(
                        'SELECT pg_temp.ii42_forward_bound_cost('
                        '%s::regclass, %s::int4[], %s::real[], '
                        '%s::int4[], %s)',
                        (
                            args.index,
                            query_ids,
                            query_weights,
                            slots,
                            args.k,
                        ),
                    )
                    audit = cursor.fetchone()[0]
                    elapsed_ms = 1000.0 * (time.perf_counter() - started)
                    levels = []
                    for raw_level in audit['levels']:
                        level = dict(raw_level)
                        forward_bytes = int(audit['forward_object_bytes'])
                        level['published_bound_fraction_of_forward'] = (
                            int(level['published_bound_bytes'])
                            / forward_bytes
                            if forward_bytes > 0
                            else 0.0
                        )
                        level['gate'] = gate_level(level, filter_name)
                        levels.append(level)
                    rows.append(
                        {
                            'query': query_text,
                            'filter': filter_name,
                            'modulus': modulus,
                            'elapsed_ms': elapsed_ms,
                            'audit': {**audit, 'levels': levels},
                        }
                    )
            cursor.execute(
                'SELECT ii42_index_generation_status_internal(%s::regclass)',
                (args.index,),
            )
            root_after = cursor.fetchone()[0]

    result = {
        'schema': 'ii42_forward_bound_projection_oracle_v1',
        'index': args.index,
        'document_count': document_count,
        'lexical_dims': args.lexical_dims,
        'semantic_dims': args.semantic_dims,
        'field_count': args.field_count,
        'k': args.k,
        'root_before': root_before,
        'root_after': root_after,
        'root_stable': root_before == root_after,
        'rows': rows,
    }
    output = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output is None:
        print(output, end='')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

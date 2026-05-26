#!/usr/bin/env python3
"""BM25v vector source/index precision policy.

This module keeps external vector source precision separate from the physical
precision BM25v stores inside an index generation.
"""

from __future__ import annotations

from dataclasses import dataclass


VALID_PRECISIONS = ('f64', 'f32', 'f16', 'q8', 'q4')
VALID_PRECISION_VALUES = ('auto', *VALID_PRECISIONS)
DEFAULT_MAX_INDEX_PRECISION = 'f32'

_PRECISION_RANK = {
    'q4': 0,
    'q8': 1,
    'f16': 2,
    'f32': 3,
    'f64': 4,
}

_PRECISION_BITS = {
    'q4': 4,
    'q8': 8,
    'f16': 16,
    'f32': 32,
    'f64': 64,
}


@dataclass(frozen=True)
class VectorPrecisionPolicy:
    source_type: str
    source_precision: str
    index_precision: str
    exact: bool
    default_max_index_precision: str = DEFAULT_MAX_INDEX_PRECISION

    def to_dict(self) -> dict[str, bool | int | str]:
        return {
            'source_type': self.source_type,
            'source_precision': self.source_precision,
            'source_precision_bits': _PRECISION_BITS[self.source_precision],
            'index_precision': self.index_precision,
            'index_precision_bits': _PRECISION_BITS[self.index_precision],
            'exact': self.exact,
            'default_max_index_precision': self.default_max_index_precision,
        }


def normalize_precision(value: str) -> str:
    normalized = str(value or '').strip().lower()
    aliases = {
        'float64': 'f64',
        'float32': 'f32',
        'float16': 'f16',
        'fp64': 'f64',
        'fp32': 'f32',
        'fp16': 'f16',
        'int8': 'q8',
        'uint8': 'q8',
        'int4': 'q4',
        'uint4': 'q4',
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in VALID_PRECISION_VALUES:
        raise ValueError(
            f'unsupported vector precision {value!r}; expected one of '
            f'{VALID_PRECISION_VALUES}'
        )
    return normalized


def normalize_source_type(value: str | None) -> str:
    source_type = str(value or 'unknown').strip().lower()
    return ' '.join(source_type.split()) or 'unknown'


def infer_source_precision(source_type: str) -> str:
    normalized = normalize_source_type(source_type)
    compact = normalized.replace('pg_catalog.', '')
    compact = compact.replace('public.', '')
    compact = compact.replace('extensions.', '')

    if compact in ('double precision[]', 'float8[]', '_float8'):
        return 'f64'
    if compact in ('real[]', 'float4[]', '_float4', 'vector'):
        return 'f32'
    if compact == 'halfvec':
        return 'f16'
    if compact == 'rabitq8':
        return 'q8'
    if compact == 'rabitq4':
        return 'q4'
    raise ValueError(
        f'could not infer vector source precision from PostgreSQL type '
        f'{source_type!r}; pass --vector-source-precision explicitly'
    )


def precision_leq(left: str, right: str) -> bool:
    left = normalize_precision(left)
    right = normalize_precision(right)
    if left == 'auto' or right == 'auto':
        raise ValueError('precision_leq requires concrete precisions')
    return _PRECISION_RANK[left] <= _PRECISION_RANK[right]


def default_index_precision(source_precision: str) -> str:
    source_precision = normalize_precision(source_precision)
    if source_precision == 'auto':
        raise ValueError('source precision must be resolved first')
    if precision_leq(source_precision, DEFAULT_MAX_INDEX_PRECISION):
        return source_precision
    return DEFAULT_MAX_INDEX_PRECISION


def resolve_vector_precision_policy(
    *,
    source_type: str | None,
    source_precision: str,
    index_precision: str,
    exact: bool,
) -> VectorPrecisionPolicy:
    normalized_source_type = normalize_source_type(source_type)
    source = normalize_precision(source_precision)
    if source == 'auto':
        source = infer_source_precision(normalized_source_type)

    index = normalize_precision(index_precision)
    if index == 'auto':
        index = default_index_precision(source)

    if not precision_leq(index, source):
        raise ValueError(
            'BM25v index precision must not exceed source precision: '
            f'{index} > {source}'
        )

    return VectorPrecisionPolicy(
        source_type=normalized_source_type,
        source_precision=source,
        index_precision=index,
        exact=bool(exact),
    )

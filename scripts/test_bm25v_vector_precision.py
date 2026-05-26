#!/usr/bin/env python3

from __future__ import annotations

import bm25v_vector_precision as precision
import bm25v_build_index_from_table as table_builder


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_auto_precision_defaults() -> None:
    cases = [
        ('double precision[]', 'f64', 'f32'),
        ('float8[]', 'f64', 'f32'),
        ('real[]', 'f32', 'f32'),
        ('vector', 'f32', 'f32'),
        ('halfvec', 'f16', 'f16'),
        ('rabitq8', 'q8', 'q8'),
        ('rabitq4', 'q4', 'q4'),
    ]
    for source_type, source, index in cases:
        policy = precision.resolve_vector_precision_policy(
            source_type=source_type,
            source_precision='auto',
            index_precision='auto',
            exact=True,
        )
        assert_true(policy.source_precision == source, f'{source_type} source')
        assert_true(policy.index_precision == index, f'{source_type} index')
        assert_true(policy.exact is True, f'{source_type} exact')


def test_explicit_downgrade_and_exact_off() -> None:
    policy = precision.resolve_vector_precision_policy(
        source_type='double precision[]',
        source_precision='auto',
        index_precision='q4',
        exact=False,
    )
    assert_true(policy.source_precision == 'f64', 'source precision')
    assert_true(policy.index_precision == 'q4', 'index precision')
    assert_true(policy.exact is False, 'exact off')


def test_reject_index_precision_above_source() -> None:
    try:
        precision.resolve_vector_precision_policy(
            source_type='halfvec',
            source_precision='auto',
            index_precision='f32',
            exact=True,
        )
    except ValueError as exc:
        assert_true(
            'must not exceed source precision' in str(exc),
            'expected precision ordering error',
        )
    else:
        raise AssertionError('f32 index over f16 source should fail')


def test_affine_quant_storage_selection() -> None:
    q8_policy = precision.resolve_vector_precision_policy(
        source_type='rabitq8',
        source_precision='auto',
        index_precision='auto',
        exact=True,
    )
    q4_policy = precision.resolve_vector_precision_policy(
        source_type='rabitq4',
        source_precision='auto',
        index_precision='auto',
        exact=True,
    )
    f32_policy = precision.resolve_vector_precision_policy(
        source_type='real[]',
        source_precision='auto',
        index_precision='auto',
        exact=True,
    )

    assert_true(
        table_builder.affine_quant_bits_for_policy(q8_policy) == 8,
        'q8 should use generic affine quant metadata',
    )
    assert_true(
        table_builder.affine_quant_bits_for_policy(q4_policy) == 4,
        'q4 should use generic affine quant metadata',
    )
    assert_true(
        table_builder.affine_quant_bits_for_policy(f32_policy) == 0,
        'f32 should keep the existing q8 optimizer sidecar',
    )


def main() -> int:
    test_auto_precision_defaults()
    test_explicit_downgrade_and_exact_off()
    test_reject_index_precision_above_source()
    test_affine_quant_storage_selection()
    print('bm25v vector precision tests passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

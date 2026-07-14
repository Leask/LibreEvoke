from __future__ import annotations

import sys

import numpy as np
from scipy import sparse

from scripts.audit_m1931_query_local_source_calibration import (
    column_statistic,
    constrain_scales,
    parse_args,
    safe_ratio,
)


def test_column_statistics_are_qrels_free_corpus_summaries() -> None:
    documents = sparse.csr_matrix(
        np.asarray([[1.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    )
    np.testing.assert_allclose(column_statistic(documents, 'upper'), [3, 4])
    np.testing.assert_allclose(column_statistic(documents, 'mean'), [2, 2])
    np.testing.assert_allclose(
        column_statistic(documents, 'rms'),
        [np.sqrt(5), np.sqrt(8)],
    )


def test_safe_ratio_uses_fallback_for_unobservable_queries() -> None:
    result = safe_ratio(
        np.asarray([4.0, 0.0, 2.0]),
        np.asarray([2.0, 3.0, 0.0]),
        fallback=7.0,
    )
    np.testing.assert_allclose(result, [2.0, 7.0, 7.0])


def test_final_scale_constraint_preserves_proven_semantic_floor() -> None:
    result = constrain_scales(
        np.asarray([1.0, 3.0, 30.0]),
        multiplier=2.0,
        global_scale=10.0,
        clip_min=0.5,
        clip_max=4.0,
    )
    np.testing.assert_allclose(result, [5.0, 6.0, 40.0])


def test_generic_semantic_parent_arguments_preserve_fixed_transfer(
    monkeypatch,
    tmp_path,
) -> None:
    output_json = tmp_path / 'result.json'
    output_md = tmp_path / 'result.md'
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'audit_m1931_query_local_source_calibration.py',
            '--semantic-results-root',
            '/tmp/results',
            '--semantic-results-route',
            'opensearch',
            '--semantic-route-label',
            'opensearch',
            '--modes',
            'rms',
            '--multipliers',
            '4',
            '--report-title',
            'M1951 fixed transfer',
            '--output-schema',
            'm1951_v1',
            '--output-json',
            str(output_json),
            '--output-md',
            str(output_md),
        ],
    )

    args = parse_args()

    assert args.semantic_results_root.as_posix() == '/tmp/results'
    assert args.semantic_results_route == 'opensearch'
    assert args.semantic_route_label == 'opensearch'
    assert args.modes == 'rms'
    assert args.multipliers == '4'
    assert args.report_title == 'M1951 fixed transfer'
    assert args.output_schema == 'm1951_v1'

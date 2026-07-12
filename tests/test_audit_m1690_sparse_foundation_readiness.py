from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1690_sparse_foundation_readiness.py'
)
SPEC = importlib.util.spec_from_file_location('m1690_audit', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def make_rows(count: int) -> list[dict[str, object]]:
    return [
        {
            'query': f'Query {index}',
            'docs': [f'positive {index}', f'negative {index}'],
            'scores': [2.0 + index / 100.0, 0.5],
        }
        for index in range(count)
    ]


def test_audit_rows_reports_healthy_candidate_surface() -> None:
    summary, query_groups = MODULE.audit_rows(make_rows(20))

    assert summary['rows_seen'] == 20
    assert summary['valid_rows'] == 20
    assert summary['malformed_rows'] == 0
    assert summary['nonconstant_score_rows'] == 20
    assert summary['identifier_only_rows'] == 0
    assert summary['raw_text_rows'] == 20
    assert summary['unique_queries'] == 20
    assert summary['candidate_count_quantiles']['mean'] == 2.0
    assert len(query_groups) == 20


def test_audit_rows_rejects_malformed_and_constant_rows() -> None:
    rows = make_rows(2)
    rows.append({'query': '', 'docs': ['x'], 'scores': [1.0]})
    rows.append({'query': 'constant', 'docs': ['x', 'y'], 'scores': [1.0, 1.0]})

    summary, _ = MODULE.audit_rows(rows)

    assert summary['rows_seen'] == 4
    assert summary['valid_rows'] == 3
    assert summary['malformed_rows'] == 1
    assert summary['nonconstant_score_rows'] == 2


def test_audit_rows_detects_unmaterialized_identifier_rows() -> None:
    rows = [
        {
            'query': '1185869',
            'docs': ['4714605', '2968771'],
            'scores': [27.2, 29.9],
        }
    ]

    summary, _ = MODULE.audit_rows(rows)

    assert summary['identifier_only_rows'] == 1
    assert summary['raw_text_rows'] == 0


def test_split_manifest_is_deterministic_and_query_disjoint() -> None:
    _, query_groups = MODULE.audit_rows(make_rows(40))

    first, checks = MODULE.build_split_manifest(
        query_groups,
        seed=1690,
        train_rows=20,
        validation_rows=10,
        smoke_train_rows=8,
        smoke_validation_rows=4,
    )
    second, second_checks = MODULE.build_split_manifest(
        query_groups,
        seed=1690,
        train_rows=20,
        validation_rows=10,
        smoke_train_rows=8,
        smoke_validation_rows=4,
    )

    assert first == second
    assert checks == second_checks
    assert all(checks.values())
    assert not set(first['train_rows']).intersection(first['validation_rows'])
    assert first['smoke_train_rows'] == first['train_rows'][:8]
    assert first['smoke_validation_rows'] == first['validation_rows'][:4]


def test_normalized_query_collapses_case_and_whitespace() -> None:
    assert MODULE.normalized_query('  A   Query\n') == 'a query'


def test_reference_source_mapping_uses_the_correct_repo(tmp_path: Path) -> None:
    opensearch = tmp_path / 'opensearch'
    splade = tmp_path / 'splade'
    paths = {
        opensearch / 'scripts/train/loss.py': 'loss',
        opensearch / 'scripts/train/bi_encoder_wrapper.py': 'teacher',
        opensearch / 'scripts/model/sparse_encoders.py': 'model',
        opensearch / 'scripts/train/trainer.py': 'trainer',
        splade / 'splade/losses/pairwise.py': 'pairwise',
    }
    for path, value in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding='utf-8')

    result = MODULE.load_reference_source_texts(opensearch, splade)

    assert result == {
        'os_loss': 'loss',
        'os_teacher': 'teacher',
        'os_model': 'model',
        'os_trainer': 'trainer',
        'splade_pairwise': 'pairwise',
    }

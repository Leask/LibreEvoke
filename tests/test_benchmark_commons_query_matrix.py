from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / 'scripts/benchmark_commons_query_matrix.py'


def load_module():
    spec = importlib.util.spec_from_file_location(
        'benchmark_commons_query_matrix',
        SCRIPT_PATH,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_matrix_contains_every_commons_query_shape() -> None:
    module = load_module()
    cases = module.build_cases(
        'commons.data_pubmed__title_abstract__current_next_idx',
        module.CA_STRESS_DOCUMENT_ID,
    )
    names = {case.name for case in cases}

    assert names == {
        'arxiv_unfiltered',
        'arxiv_date_category',
        'arxiv_broad_date',
        'arxiv_organization_selective',
        'arxiv_organization_broad',
        'pubmed_unfiltered',
        'pubmed_date_journal',
        'pubmed_broad_date',
        'pubmed_partial_date',
        'pubmed_date_category',
        'ca_policy_union',
        'ca_chunk_scope_ordinary',
        'tx_policy_union',
        'tx_chunk_scope_ordinary',
        'wa_policy_union',
        'wa_chunk_scope_ordinary',
        'ca_chunk_scope_stress',
        'system_chunk_scope',
    }


def test_matrix_uses_exact_subset_filter_contract() -> None:
    module = load_module()
    cases = module.build_cases(
        'commons.data_pubmed__title_abstract__current_next_idx',
        module.CA_STRESS_DOCUMENT_ID,
    )
    partial_date = next(
        case for case in cases if case.name == 'pubmed_partial_date'
    )
    category = next(
        case for case in cases if case.name == 'pubmed_date_category'
    )

    assert 'publish_date_end_bound' in partial_date.sql
    assert 'publish_date_start_bound' in partial_date.sql
    assert 'source.publish_date_end_bound < 20240101' in partial_date.sql
    assert "unnest(source.categories)" in category.sql
    assert "'violations'" in category.sql
    assert category.oracle_sql is not None
    assert 'count(*)::bigint' in category.oracle_sql
    assert 'NOT EXISTS' in category.oracle_sql
    assert category.rank_oracle_sql is not None
    assert 'array_agg(source.ctid ORDER BY source.ctid)' in (
        category.rank_oracle_sql
    )
    assert 'allowed.tids' in category.rank_oracle_sql


def test_rank_oracle_rejects_result_mismatch() -> None:
    module = load_module()
    case = module.BenchmarkCase('example', 'SELECT 1', 100.0)
    signature = [['(0,1)', 1, '3f800000']]
    summary = module.summarize_attempts(
        case,
        [{
            'attempt': 1,
            'status': 'completed',
            'elapsed_ms': 80.0,
            'violations': 0,
            'hit_signature': signature,
            'rank_oracle': {
                'allowed_documents': 1,
                'hit_signature': [['(0,2)', 2, '3f800000']],
            },
        }],
    )

    assert summary['rank_oracle']['passed'] is False
    assert summary['rank_oracle']['attempts'] == [{
        'attempt': 1,
        'allowed_documents': 1,
        'passed': False,
    }]
    assert summary['passed'] is False


def test_filter_oracle_rejects_native_membership_mismatch() -> None:
    module = load_module()
    case = module.BenchmarkCase(
        'example',
        'SELECT 1',
        100.0,
        'SELECT 2',
    )
    summary = module.summarize_attempts(
        case,
        [{
            'attempt': 1,
            'status': 'completed',
            'elapsed_ms': 80.0,
            'violations': 0,
            'ii42_trace': {'allowed_documents': '1'},
            'filter_oracle': {'allowed_documents': 2},
        }],
    )

    assert summary['filter_oracle'] == {
        'attempts': [{
            'attempt': 1,
            'sql_allowed_documents': 2,
            'native_allowed_documents': 1,
            'passed': False,
        }],
        'passed': False,
    }
    assert summary['passed'] is False

    no_result = module.summarize_attempts(
        case,
        [{'attempt': 1, 'status': 'statement_timeout'}],
    )
    assert no_result['filter_oracle']['passed'] is False


def test_relation_names_are_restricted() -> None:
    module = load_module()

    assert (
        module.regclass_literal('commons.data_arxiv')
        == "'commons.data_arxiv'::regclass"
    )
    with pytest.raises(ValueError, match='unsafe'):
        module.regclass_literal('commons.data_arxiv; DROP TABLE x')


def test_summary_rejects_timeouts_and_slo_regressions() -> None:
    module = load_module()
    case = module.BenchmarkCase('example', 'SELECT 1', 100.0)
    passing = module.summarize_attempts(
        case,
        [
            {
                'status': 'completed',
                'elapsed_ms': 120.0,
                'violations': 0,
            },
            {
                'status': 'completed',
                'elapsed_ms': 80.0,
                'violations': 0,
            },
        ],
    )
    timeout = module.summarize_attempts(
        case,
        [
            {
                'status': 'statement_timeout',
                'wall_ms': 1_000.0,
            },
        ],
    )

    assert passing['passed'] is True
    assert timeout['passed'] is False


def test_summary_rejects_unbounded_warm_p95() -> None:
    module = load_module()
    case = module.BenchmarkCase('example', 'SELECT 1', 100.0)
    attempts = [
        {
            'attempt': attempt,
            'status': 'completed',
            'elapsed_ms': elapsed_ms,
            'violations': 0,
        }
        for attempt, elapsed_ms in enumerate(
            (50.0, 50.0, 60.0, 250.0),
            start=1,
        )
    ]

    summary = module.summarize_attempts(case, attempts)

    assert summary['warm']['p50_ms'] == 60.0
    assert summary['warm']['p95_ms'] == 250.0
    assert summary['expected_p95_max_ms'] == 200.0
    assert summary['passed'] is False


def test_runner_records_backend_local_query_trace(monkeypatch) -> None:
    module = load_module()
    case = module.BenchmarkCase('example', 'SELECT 1;', 100.0)
    args = SimpleNamespace(timeout_ms=1_000, repeats=1)
    completed = SimpleNamespace(
        returncode=0,
        stdout=(
            '{"elapsed_ms":12,"violations":0}\n'
            '{"ii42_trace":{"query_route":"forward_rows"}}\n'
        ),
        stderr='',
    )

    monkeypatch.setattr(module, 'run_psql', lambda *args, **kwargs: completed)
    result = module.run_case(args, case)

    assert result['attempts'][0]['ii42_trace'] == {
        'query_route': 'forward_rows',
    }


def test_runner_groups_concurrent_sessions_into_waves(monkeypatch) -> None:
    module = load_module()
    case = module.BenchmarkCase('example', 'SELECT 1;', 100.0)
    args = SimpleNamespace(
        timeout_ms=1_000,
        repeats=2,
        concurrency=4,
    )
    completed = SimpleNamespace(
        returncode=0,
        stdout=(
            '{"elapsed_ms":12,"violations":0}\n'
            '{"ii42_trace":{"query_route":"forward_rows"}}\n'
        ),
        stderr='',
    )

    monkeypatch.setattr(module, 'run_psql', lambda *args, **kwargs: completed)
    result = module.run_case(args, case)

    assert result['concurrency'] == 4
    assert result['completed'] == 8
    assert result['first']['count'] == 4
    assert result['warm']['count'] == 4
    assert {
        (attempt['wave'], attempt['client'])
        for attempt in result['attempts']
    } == {
        (wave, client)
        for wave in (1, 2)
        for client in range(1, 5)
    }


def test_psql_sessions_use_a_distinct_application_name(monkeypatch) -> None:
    module = load_module()
    args = SimpleNamespace(psql='psql', dsn='dbname=example')
    observed = {}

    def fake_run(*command, **kwargs):
        observed.update(kwargs)
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr(module.subprocess, 'run', fake_run)
    module.run_psql(args, 'SELECT 1')

    assert observed['env']['PGAPPNAME'] == module.APPLICATION_NAME


def test_rank_oracle_is_separate_from_concurrent_qualification() -> None:
    module = load_module()
    args = SimpleNamespace(
        repeats=2,
        concurrency=4,
        timeout_ms=1_000,
        verify_rank_oracle=True,
    )

    with pytest.raises(ValueError, match='requires --concurrency 1'):
        module.validate_args(args)

    args.concurrency = 1
    module.validate_args(args)


def test_environment_records_planner_health(monkeypatch) -> None:
    module = load_module()
    captured = {}

    def fake_query_json(args, sql_text):
        captured.setdefault('sql', []).append(sql_text)
        if 'ii42_index_generation_status_internal' in sql_text:
            return {
                'generation_id': '1/2/3',
                'health': 'ok',
                'valid': True,
                'runtime_contract_matches': True,
                'accelerator_state': 'ready',
                'forward_complete': True,
                'builder_policy_id': 7,
            }
        return {'ok': True}

    monkeypatch.setattr(module, 'query_json', fake_query_json)
    result = module.collect_environment(
        SimpleNamespace(),
        'commons.data_pubmed__title_abstract__current_next_idx',
        'explicit',
    )

    assert result['ok'] is True
    assert result['qualified'] is True
    assert len(result['indexes']) == 9
    environment_sql = captured['sql'][0]
    assert "'autovacuum'" in environment_sql
    assert "'default_statistics_target'" in environment_sql
    assert "'track_counts'" in environment_sql
    assert "'reltuples'" in environment_sql
    assert "'filter_stats'" in environment_sql
    assert "'publish_date_end_bound'" in environment_sql
    assert "'policy_ca_doc_id'" in environment_sql


def test_environment_records_stale_index_without_hiding_failure(
    monkeypatch,
) -> None:
    module = load_module()
    status_calls = 0

    def fake_query_json(args, sql_text):
        nonlocal status_calls
        if 'ii42_index_generation_status_internal' not in sql_text:
            return {}
        status_calls += 1
        if status_calls == 1:
            raise RuntimeError('invalid serialized format')
        return {
            'generation_id': '1/2/3',
            'health': 'ok',
            'valid': True,
            'runtime_contract_matches': True,
            'accelerator_state': 'ready',
            'forward_complete': True,
            'builder_policy_id': 7,
        }

    monkeypatch.setattr(module, 'query_json', fake_query_json)
    result = module.collect_environment(
        SimpleNamespace(),
        'commons.data_pubmed__title_abstract__current_next_idx',
        'explicit',
    )

    assert result['qualified'] is False
    assert sum('error' in status for status in result['indexes'].values()) == 1

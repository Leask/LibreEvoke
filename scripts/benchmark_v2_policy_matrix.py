from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path

from benchmark_v2_policy_sweep import POLICIES
from benchmark_v2_policy_sweep import PolicyConfig
from benchmark_v2_policy_sweep import ScenarioConfig
from benchmark_v2_policy_sweep import run_scenario
from benchmark_v2_policy_sweep import summarize_scenario


MATRIX_SCENARIOS = [
    ScenarioConfig(
        name='small_mixed',
        db_name='psql_bm25s_v2_policy_matrix_small_mixed',
        doc_count=5000,
        query_count=100,
        cycle_count=6,
        insert_per_cycle=50,
        update_per_cycle=50,
        delete_per_cycle=50,
    ),
    ScenarioConfig(
        name='heavy_mixed',
        db_name='psql_bm25s_v2_policy_matrix_heavy_mixed',
        doc_count=10000,
        query_count=150,
        cycle_count=8,
        insert_per_cycle=100,
        update_per_cycle=100,
        delete_per_cycle=100,
    ),
    ScenarioConfig(
        name='heavy_insert_skew',
        db_name='psql_bm25s_v2_policy_matrix_heavy_insert_skew',
        doc_count=10000,
        query_count=120,
        cycle_count=8,
        insert_per_cycle=150,
        update_per_cycle=50,
        delete_per_cycle=50,
    ),
    ScenarioConfig(
        name='heavy_update_skew',
        db_name='psql_bm25s_v2_policy_matrix_heavy_update_skew',
        doc_count=10000,
        query_count=120,
        cycle_count=8,
        insert_per_cycle=50,
        update_per_cycle=150,
        delete_per_cycle=50,
    ),
    ScenarioConfig(
        name='heavy_delete_skew',
        db_name='psql_bm25s_v2_policy_matrix_heavy_delete_skew',
        doc_count=10000,
        query_count=120,
        cycle_count=8,
        insert_per_cycle=50,
        update_per_cycle=50,
        delete_per_cycle=150,
    ),
]


def best_policy_name(modes: dict[str, object]) -> str:
    best_name = ''
    best_qps = None

    for name, mode in modes.items():
        median_qps = mode['median_qps']
        if best_qps is None or median_qps > best_qps:
            best_qps = median_qps
            best_name = name

    return best_name


def best_deferred_policy_name(modes: dict[str, object]) -> str:
    filtered: dict[str, object] = {
        name: mode for name, mode in modes.items() if name != 'eager'
    }
    return best_policy_name(filtered)


def summarize_matrix(
    scenario: ScenarioConfig,
    summary: dict[str, object],
) -> dict[str, object]:
    modes = summary['modes']
    return {
        'scenario': asdict(scenario),
        'best_policy': best_policy_name(modes),
        'best_deferred_policy': best_deferred_policy_name(modes),
        'modes': modes,
    }


def aggregate_wins(scenarios: dict[str, object]) -> dict[str, object]:
    overall: dict[str, int] = {}
    deferred: dict[str, int] = {}

    for scenario in scenarios.values():
        best = scenario['best_policy']
        best_deferred = scenario['best_deferred_policy']
        overall[best] = overall.get(best, 0) + 1
        deferred[best_deferred] = deferred.get(best_deferred, 0) + 1

    return {
        'overall_best_policy_wins': overall,
        'deferred_best_policy_wins': deferred,
    }


def main() -> None:
    output: dict[str, object] = {
        'policies': [asdict(policy) for policy in POLICIES],
        'scenarios': {},
    }

    with tempfile.TemporaryDirectory(
        prefix='psql_bm25s_v2_policy_matrix_'
    ) as td:
        tmpdir = Path(td)
        for scenario in MATRIX_SCENARIOS:
            raw = run_scenario(
                scenario,
                tmpdir / f'{scenario.name}.json',
            )
            summary = summarize_scenario(scenario, raw)
            output['scenarios'][scenario.name] = summarize_matrix(
                scenario,
                summary,
            )

    output['summary'] = aggregate_wins(output['scenarios'])
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

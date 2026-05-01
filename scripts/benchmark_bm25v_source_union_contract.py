#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
PQ_GATE = REPO_ROOT / 'scripts' / 'benchmark_bm25v_pq_gate.py'
DEFAULT_FIXTURE_ROOT = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache'
)
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-source-union-contract-current.json'
)
DEFAULT_MARKDOWN = Path('BM25v_Source_Union_Contract_Report.md')


@dataclass(frozen=True)
class ContractCase:
    name: str
    fixture_dir: Path
    docs: int
    query_limit: int
    subvector_count: int
    centroids: int
    iterations: int

    @property
    def docs_path(self) -> Path:
        return self.fixture_dir / 'docs.jsonl'

    @property
    def queries_path(self) -> Path:
        return self.fixture_dir / 'queries.jsonl'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run the BM25v source-union benchmark contract and summarize the '
            'winning cached-axis adaptive scheduler.'
        ),
    )
    parser.add_argument(
        '--fixture-root',
        type=Path,
        default=DEFAULT_FIXTURE_ROOT,
        help='Root containing bm25v_standard fixture directories.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='Aggregated JSON report path.',
    )
    parser.add_argument(
        '--markdown-output',
        type=Path,
        default=DEFAULT_MARKDOWN,
        help='Human-readable Markdown report path.',
    )
    parser.add_argument(
        '--work-dir',
        type=Path,
        default=Path('/tmp/psql_bm25s_bm25v_source_union_contract'),
        help='Directory for per-case benchmark JSON artifacts.',
    )
    parser.add_argument(
        '--skip-cross-smoke',
        action='store_true',
        help='Skip the four 500-document BEIR smoke cases.',
    )
    parser.add_argument(
        '--skip-scifact-5k',
        action='store_true',
        help='Skip the medium 5k SciFact case.',
    )
    parser.add_argument(
        '--reuse-existing',
        action='store_true',
        help='Reuse per-case JSON artifacts if they already exist.',
    )
    return parser.parse_args()


def git_text(args: list[str]) -> str:
    completed = subprocess.run(
        ['git', *args],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else ''


def default_cases(root: Path, args: argparse.Namespace) -> list[ContractCase]:
    cases: list[ContractCase] = []
    if not args.skip_cross_smoke:
        standard = root / 'bm25v_standard'
        for dataset in (
            'beir-fiqa-bge-m3',
            'beir-scidocs-bge-m3',
            'beir-quora-bge-m3',
            'beir-scifact-bge-m3',
        ):
            cases.append(
                ContractCase(
                    name=f'{dataset}-500',
                    fixture_dir=standard / dataset,
                    docs=500,
                    query_limit=20,
                    subvector_count=16,
                    centroids=64,
                    iterations=1,
                )
            )
    if not args.skip_scifact_5k:
        cases.append(
            ContractCase(
                name='beir-scifact-bge-m3-5k',
                fixture_dir=(
                    root / 'bm25v_standard_5k' / 'beir-scifact-bge-m3'
                ),
                docs=5000,
                query_limit=50,
                subvector_count=32,
                centroids=128,
                iterations=2,
            )
        )
    return cases


def ensure_case_available(case: ContractCase) -> None:
    missing = [
        str(path)
        for path in (case.docs_path, case.queries_path)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f'missing fixture files for {case.name}: {", ".join(missing)}'
        )


def run_case(
    case: ContractCase,
    args: argparse.Namespace,
) -> dict[str, Any]:
    ensure_case_available(case)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.work_dir / f'{case.name}.json'
    if not args.reuse_existing or not output_path.exists():
        command = [
            sys.executable,
            str(PQ_GATE),
            '--fixture-docs',
            str(case.docs_path),
            '--fixture-queries',
            str(case.queries_path),
            '--docs',
            str(case.docs),
            '--query-limit',
            str(case.query_limit),
            '--k',
            '10',
            '--subvector-counts',
            str(case.subvector_count),
            '--centroids',
            str(case.centroids),
            '--iterations',
            str(case.iterations),
            '--shortlist-multipliers',
            '1,2,4',
            '--bm25-shortlist-multipliers',
            '1,2,4',
            '--bm25-shortlist-mode',
            'postings',
            '--adaptive-source-union',
            '--adaptive-source-mode',
            'axis',
            '--adaptive-source-initial-multiplier',
            '1',
            '--adaptive-source-max-multiplier',
            '16',
            '--adaptive-source-growth',
            '2',
            '--adaptive-source-stable-rounds',
            '1',
            '--query-mode',
            'hybrid',
            '--output',
            str(output_path),
        ]
        subprocess.run(command, cwd=REPO_ROOT, check=True)
    with output_path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    return summarize_case(case, output_path, payload)


def fixed_exact_summary(config: dict[str, Any]) -> dict[str, Any] | None:
    exact = []
    for item in config.get('hybrid_adc_bm25_unions', []):
        quality = item.get('quality', {})
        if (
            quality.get('recall_at_k') == 1.0 and
            quality.get('oracle_miss_count') == 0.0
        ):
            exact.append(item)
    if not exact:
        return None
    best = min(
        exact,
        key=lambda item: (
            item.get('executor', {}).get('mean_exact_rerank_count', 10**9),
            item.get('query_ms', {}).get('mean', 10**9),
        ),
    )
    return {
        'vector_multiplier': best.get('vector_candidate_multiplier'),
        'bm25_multiplier': best.get('bm25_candidate_multiplier'),
        'mean_query_ms': best.get('query_ms', {}).get('mean'),
        'mean_exact_rerank_count': (
            best.get('executor', {}).get('mean_exact_rerank_count')
        ),
    }


def summarize_case(
    case: ContractCase,
    output_path: Path,
    payload: dict[str, Any],
) -> dict[str, Any]:
    config = payload['configs'][0]
    adaptive = config['adaptive_source_union']
    quality = adaptive['quality']
    executor = adaptive['executor']
    return {
        'case': case.name,
        'artifact': str(output_path),
        'dataset': payload.get('dataset', {}),
        'config': {
            'docs': case.docs,
            'query_limit': case.query_limit,
            'k': 10,
            'subvector_count': case.subvector_count,
            'centroids': case.centroids,
            'iterations': case.iterations,
            'adaptive_source_mode': adaptive.get('mode'),
        },
        'adaptive_axis': {
            'recall_at_k': quality.get('recall_at_k'),
            'oracle_miss_count': quality.get('oracle_miss_count'),
            'queries_with_misses': quality.get('queries_with_misses'),
            'mean_query_ms': adaptive.get('query_ms', {}).get('mean'),
            'mean_exact_rerank_count': (
                executor.get('mean_exact_rerank_count')
            ),
            'mean_exact_score_evaluations': (
                adaptive.get('mean_exact_score_evaluations')
            ),
            'mean_probe_score_overhead': (
                adaptive.get('mean_probe_score_overhead')
            ),
            'mean_final_vector_multiplier': (
                adaptive.get('mean_final_vector_multiplier')
            ),
            'mean_final_bm25_multiplier': (
                adaptive.get('mean_final_bm25_multiplier')
            ),
            'stable_stop_count': adaptive.get('stable_stop_count'),
            'max_budget_stop_count': adaptive.get('max_budget_stop_count'),
        },
        'best_fixed_exact_union': fixed_exact_summary(config),
    }


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return ''
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def markdown_table(results: list[dict[str, Any]]) -> str:
    lines = [
        '| Case | Recall | Miss | Mean ms | Rerank | Score evals | '
        'Probe overhead | Final v/b | Best fixed exact |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |',
    ]
    for item in results:
        adaptive = item['adaptive_axis']
        fixed = item.get('best_fixed_exact_union')
        if fixed is None:
            fixed_text = 'none'
        else:
            fixed_text = (
                f"v{fmt(fixed['vector_multiplier'], 1)} / "
                f"b{fmt(fixed['bm25_multiplier'], 1)}, "
                f"{fmt(fixed['mean_exact_rerank_count'], 1)} rerank"
            )
        lines.append(
            '| '
            + ' | '.join([
                item['case'],
                fmt(adaptive['recall_at_k']),
                fmt(adaptive['oracle_miss_count'], 2),
                fmt(adaptive['mean_query_ms']),
                fmt(adaptive['mean_exact_rerank_count'], 1),
                fmt(adaptive['mean_exact_score_evaluations'], 1),
                fmt(adaptive['mean_probe_score_overhead'], 1),
                (
                    f"{fmt(adaptive['mean_final_vector_multiplier'], 2)} / "
                    f"{fmt(adaptive['mean_final_bm25_multiplier'], 2)}"
                ),
                fixed_text,
            ])
            + ' |'
        )
    return '\n'.join(lines)


def write_markdown(
    path: Path,
    report: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '# BM25v Source-Union Contract Report',
        '',
        f"Generated at: `{report['generated_at']}`",
        '',
        f"Branch: `{report['branch']}`",
        '',
        f"Commit: `{report['commit']}`",
        '',
        '## Contract',
        '',
        'The benchmark fixes the current winning BM25v source-union shape:',
        '',
        '- PQ ADC vector candidate source;',
        '- postings-backed BM25 candidate source;',
        '- cached axis-adaptive source expansion;',
        '- exact fixed-score rerank of the final candidate union.',
        '',
        '## Results',
        '',
        markdown_table(report['results']),
        '',
        '## Interpretation',
        '',
        'This contract is the regression target for moving the source-union '
        'path from Python harness code into PostgreSQL/C diagnostics. A case '
        'passes only when adaptive recall is exact and oracle misses are zero.',
    ]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    cases = default_cases(args.fixture_root, args)
    if not cases:
        raise SystemExit('no benchmark cases selected')
    results = [run_case(case, args) for case in cases]
    report = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'branch': git_text(['branch', '--show-current']),
        'commit': git_text(['rev-parse', 'HEAD']),
        'contract': {
            'vector_source': 'PQ ADC shortlist',
            'lexical_source': 'postings-backed BM25 shortlist',
            'scheduler': 'cached axis-adaptive source expansion',
            'rerank': 'exact fixed-score rerank',
        },
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.markdown_output, report)
    print(json.dumps({
        'output': str(args.output),
        'markdown_output': str(args.markdown_output),
        'cases': len(results),
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

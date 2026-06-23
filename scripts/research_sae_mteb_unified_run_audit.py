#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import time
from typing import Any, Iterable, Sequence

from research_sae_mteb_m310_surface_eval import (
    build_rankings as build_m310_rankings,
    surface_path_for,
)
from research_sae_mteb_retrieval_eval import (
    DEFAULT_K_VALUES,
    fmt_float,
    read_json,
    read_rankings,
    score_source,
    summarize_scores,
)


DEFAULT_SIMPLE_SOURCES = (
    'bm25',
    'dense',
    'bm25_dense_score_fusion',
    'sae',
    'bm25_sae_score_fusion',
)

DEFAULT_M310_SOURCES = (
    'bm25',
    'posting_score',
    'sae',
    'latent_binary_bm25',
    'bm25_plus_latent_binary_bm25_additive_w0p35',
    'bm25_plus_latent_binary_bm25_additive_w0p5',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Audit Simple C6 and M310B MTEB rankings with one shared metric '
            'implementation and optional TREC qrels/run exports.'
        ),
    )
    parser.add_argument('--simple-root', type=Path, required=True)
    parser.add_argument('--m310-root', type=Path, required=True)
    parser.add_argument('--qrels-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--tasks', nargs='*', default=[])
    parser.add_argument('--simple-sources', nargs='*', default=list(DEFAULT_SIMPLE_SOURCES))
    parser.add_argument('--m310-sources', nargs='*', default=list(DEFAULT_M310_SOURCES))
    parser.add_argument('--surface-subdir', default='cache_hit')
    parser.add_argument('--k-values', default=','.join(str(k) for k in DEFAULT_K_VALUES))
    parser.add_argument('--m310-top-k', type=int, default=300)
    parser.add_argument('--m310-k1', type=float, default=1.2)
    parser.add_argument('--m310-b', type=float, default=0.75)
    parser.add_argument('--m310-query-k3', type=float, default=8.0)
    parser.add_argument('--allow-missing-rankings', action='store_true')
    parser.add_argument('--strict', action='store_true')
    parser.add_argument('--no-trec', action='store_true')
    return parser.parse_args()


def safe_name(value: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', value).strip('_') or 'run'


def parse_int_list(value: str) -> list[int]:
    output: list[int] = []
    for item in value.split(','):
        item = item.strip()
        if item:
            output.append(int(item))
    if not output:
        raise ValueError('empty k-values')
    return sorted(set(output))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def qrels_for(task: str, qrels_root: Path) -> dict[str, dict[str, float]]:
    raw = read_json(qrels_root / task / 'quality_qrels.json')
    return {
        str(query_id): {
            str(doc_id): float(score)
            for doc_id, score in docs.items()
        }
        for query_id, docs in raw.items()
    }


def summary_for(task: str, qrels_root: Path) -> dict[str, Any]:
    path = qrels_root / task / 'mteb_retrieval_prepare_summary.json'
    if path.exists():
        return read_json(path)
    return {
        'main_score': 'ndcg_at_10',
        'split': 'unknown',
        'subset': 'default',
        'task': task,
    }


def available_tasks(args: argparse.Namespace) -> list[str]:
    if args.tasks:
        return sorted(set(args.tasks))
    qrels_tasks = {
        path.name
        for path in args.qrels_root.iterdir()
        if path.is_dir() and (path / 'quality_qrels.json').exists()
    }
    simple_tasks = {
        path.name
        for path in (args.simple_root / 'tasks').iterdir()
        if path.is_dir()
    }
    m310_tasks = {
        path.name
        for path in (args.m310_root / 'tasks').iterdir()
        if path.is_dir()
    }
    return sorted(qrels_tasks & simple_tasks & m310_tasks)


def m310_policy_specs() -> list[tuple[str, float, float, float]]:
    return [
        ('lin_latent1_bm250p75_sae1', 1.0, 0.75, 1.0),
        ('lin_latent1p25_bm250p75_sae0p5', 1.25, 0.75, 0.5),
    ]


def write_qrels_trec(path: Path, qrels: dict[str, dict[str, float]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for query_id in sorted(qrels):
        for doc_id, rel in sorted(qrels[query_id].items()):
            lines.append(f'{query_id} 0 {doc_id} {rel:g}\n')
    path.write_text(''.join(lines), encoding='utf-8')
    return len(lines)


def iter_run_lines(
    *,
    ranking_by_query: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, float]],
    run_name: str,
) -> Iterable[str]:
    for query_id in sorted(qrels):
        ranking = ranking_by_query.get(query_id, [])
        for rank, (doc_id, score) in enumerate(ranking, start=1):
            yield f'{query_id} Q0 {doc_id} {rank} {float(score):.12g} {run_name}\n'


def write_run_trec(
    path: Path,
    *,
    ranking_by_query: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, float]],
    run_name: str,
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for line in iter_run_lines(
            ranking_by_query=ranking_by_query,
            qrels=qrels,
            run_name=run_name,
        ):
            handle.write(line)
            count += 1
    return count


def score_rankings(
    *,
    rankings: dict[str, dict[str, list[tuple[str, float]]]],
    qrels: dict[str, dict[str, float]],
    requested_sources: Sequence[str],
    k_values: Sequence[int],
    allow_missing: bool,
) -> dict[str, Any]:
    source_scores: dict[str, Any] = {}
    for source in requested_sources:
        if source not in rankings:
            continue
        scored = score_source(
            rankings=rankings[source],
            qrels=qrels,
            k_values=k_values,
            allow_missing=allow_missing,
        )
        if scored is not None:
            source_scores[source] = scored
    return source_scores


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# Unified MTEB Run Audit',
        '',
        f"Generated at: `{payload['created_at']}`",
        f"Qrels root: `{payload['config']['qrels_root']}`",
        f"Simple root: `{payload['config']['simple_root']}`",
        f"M310 root: `{payload['config']['m310_root']}`",
        '',
        'The two systems below are rescored with the same qrels, the same '
        'metric implementation, and the same cutoffs. TREC qrels/run files '
        'are exported for external replay.',
        '',
        '## Macro Mean',
        '',
        '| System | Source | NDCG@10 | MAP@100 | R@100 | MRR@10 | Tasks |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['macro_rows']:
        metrics = row['metrics']
        lines.append(
            f"| `{row['system']}` | `{row['source']}` | "
            f"{fmt_float(metrics.get('ndcg_at_10'))} | "
            f"{fmt_float(metrics.get('map_at_100'))} | "
            f"{fmt_float(metrics.get('recall_at_100'))} | "
            f"{fmt_float(metrics.get('mrr_at_10'))} | {row['tasks']} |",
        )

    lines.extend([
        '',
        '## Task Detail',
        '',
        '| Task | System | Source | NDCG@10 | MAP@100 | R@100 | MRR@10 | Missing |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['task_rows']:
        metrics = row['metrics']
        lines.append(
            f"| `{row['task']}` | `{row['system']}` | `{row['source']}` | "
            f"{fmt_float(metrics.get('ndcg_at_10'))} | "
            f"{fmt_float(metrics.get('map_at_100'))} | "
            f"{fmt_float(metrics.get('recall_at_100'))} | "
            f"{fmt_float(metrics.get('mrr_at_10'))} | "
            f"{row['missing_queries']} |",
        )

    lines.extend([
        '',
        '## TREC Exports',
        '',
        f"Qrels directory: `{payload['trec']['qrels_dir']}`",
        f"Run directory: `{payload['trec']['runs_dir']}`",
    ])
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    k_values = parse_int_list(args.k_values)
    args.output_root.mkdir(parents=True, exist_ok=True)
    qrels_dir = args.output_root / 'trec' / 'qrels'
    runs_dir = args.output_root / 'trec' / 'runs'

    units: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}
    trec_counts: dict[str, Any] = {'qrels': {}, 'runs': {}}

    for task in available_tasks(args):
        qrels = qrels_for(task, args.qrels_root)
        summary = summary_for(task, args.qrels_root)
        if not args.no_trec:
            trec_counts['qrels'][task] = write_qrels_trec(qrels_dir / f'{safe_name(task)}.qrels', qrels)

        simple_path = (
            args.simple_root
            / 'tasks'
            / task
            / 'eval'
            / 'm110_full_corpus_rankings.jsonl'
        )
        simple_rankings = read_rankings(simple_path)
        simple_scores = score_rankings(
            rankings=simple_rankings,
            qrels=qrels,
            requested_sources=args.simple_sources,
            k_values=k_values,
            allow_missing=args.allow_missing_rankings,
        )
        units.append(
            {
                'main_score': summary.get('main_score') or 'ndcg_at_10',
                'output_root': str(args.simple_root / 'tasks' / task),
                'sources': simple_scores,
                'split': summary.get('split') or 'unknown',
                'subset': summary.get('subset') or 'default',
                'system': 'simple_c6',
                'task': summary.get('task') or task,
            },
        )
        if not args.no_trec:
            for source in simple_scores:
                run_name = safe_name(f'simple_c6__{source}')
                count = write_run_trec(
                    runs_dir / 'simple_c6' / f'{safe_name(source)}__{safe_name(task)}.run',
                    ranking_by_query=simple_rankings[source],
                    qrels=qrels,
                    run_name=run_name,
                )
                trec_counts['runs'][f'simple_c6/{source}/{task}'] = count

        surface_path = surface_path_for(task, args.m310_root / 'tasks', args.surface_subdir)
        m310_rankings, task_diagnostics = build_m310_rankings(
            surface_path=surface_path,
            qrels=qrels,
            top_k=args.m310_top_k,
            k1=args.m310_k1,
            b=args.m310_b,
            query_k3=args.m310_query_k3,
            fusion_bm25_weights=(0.35, 0.50),
            source_fusion_policies=m310_policy_specs(),
            strict=args.strict,
        )
        m310_scores = score_rankings(
            rankings=m310_rankings,
            qrels=qrels,
            requested_sources=args.m310_sources,
            k_values=k_values,
            allow_missing=args.allow_missing_rankings,
        )
        units.append(
            {
                'main_score': summary.get('main_score') or 'ndcg_at_10',
                'output_root': str(args.m310_root / 'tasks' / task),
                'sources': m310_scores,
                'split': summary.get('split') or 'unknown',
                'subset': summary.get('subset') or 'default',
                'system': 'm310b_surface',
                'task': summary.get('task') or task,
            },
        )
        diagnostics[task] = task_diagnostics
        if not args.no_trec:
            for source in m310_scores:
                run_name = safe_name(f'm310b_surface__{source}')
                count = write_run_trec(
                    runs_dir / 'm310b_surface' / f'{safe_name(source)}__{safe_name(task)}.run',
                    ranking_by_query=m310_rankings[source],
                    qrels=qrels,
                    run_name=run_name,
                )
                trec_counts['runs'][f'm310b_surface/{source}/{task}'] = count

    task_rows: list[dict[str, Any]] = []
    macro_values: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for unit in units:
        system = unit['system']
        for source, scored in unit['sources'].items():
            metrics = scored['metrics']
            task_rows.append(
                {
                    'missing_queries': scored['missing_queries'],
                    'metrics': metrics,
                    'queries': scored['queries'],
                    'source': source,
                    'system': system,
                    'task': unit['task'],
                },
            )
            for metric_name, value in metrics.items():
                macro_values[(system, source)][metric_name].append(float(value))

    macro_rows: list[dict[str, Any]] = []
    for (system, source), metric_values in sorted(macro_values.items()):
        macro_rows.append(
            {
                'metrics': {
                    metric_name: round(sum(values) / len(values), 5)
                    for metric_name, values in sorted(metric_values.items())
                },
                'source': source,
                'system': system,
                'tasks': len(metric_values.get('ndcg_at_10', [])),
            },
        )

    payload = {
        'config': {
            'k_values': k_values,
            'm310_b': args.m310_b,
            'm310_k1': args.m310_k1,
            'm310_query_k3': args.m310_query_k3,
            'm310_root': str(args.m310_root),
            'm310_sources': args.m310_sources,
            'm310_top_k': args.m310_top_k,
            'qrels_root': str(args.qrels_root),
            'simple_root': str(args.simple_root),
            'simple_sources': args.simple_sources,
            'tasks': sorted({row['task'] for row in task_rows}),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'diagnostics': diagnostics,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'macro_rows': macro_rows,
        'summary_by_system_compatible': {
            system: summarize_scores([
                {key: value for key, value in unit.items() if key != 'system'}
                for unit in units
                if unit['system'] == system
            ])
            for system in sorted({unit['system'] for unit in units})
        },
        'task_rows': task_rows,
        'trec': {
            'counts': trec_counts,
            'qrels_dir': str(qrels_dir),
            'runs_dir': str(runs_dir),
        },
        'units': units,
    }

    output_json = args.output_root / 'unified_mteb_run_audit.json'
    output_md = args.output_root / 'unified_mteb_run_audit.md'
    write_json(output_json, payload)
    render_markdown(payload, output_md)

    print(json.dumps({'macro_rows': macro_rows, 'output_json': str(output_json)}, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

#!/usr/bin/env python3
"""M603 P1 fixed-alpha recall matrix.

This is a reporting/evaluation wrapper over the audited M601 stage-2
functions.  It deliberately keeps only fixed P1 alpha points and does not
train or select a learned gate.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    write_json,
)
from research_sae_m500_retrieval_aware_pplx_trim import parse_csv
from research_sae_m549u_encode_jsonl import load_trained_compiler
from research_sae_m601_stage2_audit_rebuild import (
    alpha_label,
    parse_float_csv,
    run_task,
    summarize,
    summarize_alpha_decision,
    validate_args,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m603-p1-fixed-alpha-matrix')
DEFAULT_TASKS = (
    'ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,'
    'ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,'
    'HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3'
)
DEFAULT_ALPHAS = '0.10,0.125'
MAIN_SOURCES = (
    'exact_dense',
    'bm25',
    'm549u_active_locked',
    'm549u_active_locked_bm25_zblend_a010',
    'm549u_active_locked_bm25_zblend_a0125',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run fixed-alpha P1 M549U+BM25 recall matrix.',
    )
    parser.add_argument('--surface', default='broad10')
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument('--doc-limit', type=int, default=0)
    parser.add_argument('--seed', type=int, default=603)
    parser.add_argument('--bm25-k1', type=float, default=0.9)
    parser.add_argument('--bm25-b', type=float, default=0.4)
    parser.add_argument('--alphas', default=DEFAULT_ALPHAS)
    parser.add_argument('--baseline-alpha', type=float, default=0.10)
    parser.add_argument('--heldout-fraction', type=float, default=0.5)
    parser.add_argument('--m549-tail-top-k', type=int, default=768)
    parser.add_argument('--m549-tail-gamma', type=float, default=1.02562527)
    parser.add_argument('--transform-block-size', type=int, default=4096)
    parser.add_argument('--compiler-checkpoint', type=Path, required=True)
    parser.add_argument('--compiler-name', default='m549u_active_locked')
    parser.add_argument('--compiler-device', default='cpu')
    parser.add_argument('--compiler-batch-size', type=int, default=2048)
    parser.add_argument('--json-name', default='m603_p1_fixed_alpha_matrix.json')
    parser.add_argument('--report-name', default='m603_p1_fixed_alpha_matrix.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m603] {message}', flush=True)


def metric(row: dict[str, Any], name: str) -> float:
    return float(row.get(name, 0.0))


def source_row(
    macro: dict[str, Any],
    source: str,
) -> dict[str, Any] | None:
    row = macro.get(source)
    return row if isinstance(row, dict) else None


def fmt(value: Any) -> str:
    return f'{float(value):.5f}'


def safe_source_name(source: str) -> str:
    aliases = {
        'exact_dense': 'dense',
        'bm25': 'BM25',
        'm549u_active_locked': 'M549U',
        'm549u_active_locked_bm25_zblend_a010': 'P1-a010',
        'm549u_active_locked_bm25_zblend_a0125': 'P1-a0125',
    }
    return aliases.get(source, source)


def render_macro_table(lines: list[str], macro: dict[str, Any]) -> None:
    lines.extend([
        '| Source | NDCG@10 | MAP@100 | R@100 | CUB@1000 | MRR@20 | '
        'O@100 | dNDCG | dR@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for source in MAIN_SOURCES:
        row = source_row(macro, source)
        if row is None:
            continue
        lines.append(
            f'| `{safe_source_name(source)}` | '
            f'{fmt(row["ndcg_at_10"])} | '
            f'{fmt(row["map_at_100"])} | '
            f'{fmt(row["recall_at_100"])} | '
            f'{fmt(row.get("recall_at_1000", 0.0))} | '
            f'{fmt(row["mrr_at_20"])} | '
            f'{fmt(row["dense_overlap_at_100"])} | '
            f'{fmt(row["delta_ndcg_at_10_vs_exact"])} | '
            f'{fmt(row["delta_recall_at_100_vs_exact"])} |',
        )


def render_per_task_table(
    lines: list[str],
    units: Sequence[dict[str, Any]],
) -> None:
    lines.extend([
        '| Task | Source | NDCG@10 | MAP@100 | R@100 | CUB@1000 | '
        'MRR@20 | O@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    main_sources = set(MAIN_SOURCES)
    for unit in units:
        for row in unit['rows']:
            source = str(row['source'])
            if source not in main_sources:
                continue
            metrics = row['metrics']
            lines.append(
                f'| `{unit["task"]}` | `{safe_source_name(source)}` | '
                f'{fmt(metrics["ndcg_at_10"])} | '
                f'{fmt(metrics["map_at_100"])} | '
                f'{fmt(metrics["recall_at_100"])} | '
                f'{fmt(metrics.get("recall_at_1000", 0.0))} | '
                f'{fmt(metrics["mrr_at_20"])} | '
                f'{fmt(row["dense_overlap_at_100"])} |',
            )


def recommendation(payload: dict[str, Any]) -> str:
    macro = payload['summary']['source_macro_by_split']['all']
    a010 = source_row(macro, 'm549u_active_locked_bm25_zblend_a010')
    a0125 = source_row(macro, 'm549u_active_locked_bm25_zblend_a0125')
    if a010 is None or a0125 is None:
        return 'insufficient fixed-alpha rows; keep P1-a010 as frozen default.'
    better_ndcg = metric(a0125, 'ndcg_at_10') > metric(a010, 'ndcg_at_10')
    recall_ok = metric(a0125, 'recall_at_100') >= metric(a010, 'recall_at_100')
    mrr_ok = metric(a0125, 'mrr_at_20') >= metric(a010, 'mrr_at_20')
    if better_ndcg and recall_ok and mrr_ok:
        return (
            'P1-a0125 is eligible on this surface: higher NDCG with no '
            'Recall/MRR drop versus P1-a010.'
        )
    return (
        'Keep P1-a010 as frozen default on this surface; P1-a0125 does not '
        'clear the no-regression rule.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    config = payload['config']
    lines = [
        '# M603 P1 Fixed-Alpha Recall Matrix',
        '',
        'This evaluates fixed P1 alpha points only.  No learned gate is ',
        'trained, selected, or reported as a candidate source.',
        '',
        '## Config',
        '',
        f"- Surface: `{config['surface']}`",
        f"- Shared root: `{config['shared_root']}`",
        f"- Tasks: `{', '.join(config['tasks'])}`",
        f"- Alphas: `{config['alphas']}`",
        f"- Compiler: `{config['compiler_name']}`",
        f"- Compiler checkpoint: `{config['compiler_checkpoint']}`",
        '',
        '## Macro',
        '',
    ]
    render_macro_table(lines, payload['summary']['source_macro_by_split']['all'])
    lines.extend([
        '',
        '## Heldout Macro',
        '',
    ])
    render_macro_table(
        lines,
        payload['summary']['source_macro_by_split']['heldout'],
    )
    lines.extend([
        '',
        '## Alpha Decision',
        '',
        f"- Recommendation: {recommendation(payload)}",
        f"- Baseline alpha: `{payload['alpha_decision']['baseline_alpha']}`",
        f"- Best heldout: `{json.dumps(payload['alpha_decision'].get('best_heldout'), sort_keys=True)}`",
        '',
        '## Per Task',
        '',
    ])
    render_per_task_table(lines, payload['units'])
    lines.extend([
        '',
        '## Audit Boundary',
        '',
        '- P1 fixed alpha only: `0.10` and `0.125`.',
        '- No dataset-specific alpha choice.',
        '- No learned gate in this output.',
        '- Qrels are used only for metric reporting.',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def strip_query_rows(units: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for unit in units:
        item = dict(unit)
        item.pop('query_rows', None)
        output.append(item)
    return output


def add_recall_at_1000(
    summary: dict[str, Any],
    units: Sequence[dict[str, Any]],
) -> None:
    split_macros = summary.get('source_macro_by_split', {})
    for split, macro in split_macros.items():
        if not isinstance(macro, dict):
            continue
        grouped: dict[str, list[float]] = {}
        metrics_key = 'metrics' if split == 'all' else f'{split}_metrics'
        for unit in units:
            for row in unit.get('rows', []):
                metrics = row.get(metrics_key, {})
                if not isinstance(metrics, dict):
                    continue
                source = str(row.get('source'))
                grouped.setdefault(source, []).append(
                    float(metrics.get('recall_at_1000', 0.0)),
                )
        for source, values in grouped.items():
            if source in macro and values:
                macro[source]['recall_at_1000'] = round(
                    sum(values) / float(len(values)),
                    5,
                )
    source_macro = summary.get('source_macro', {})
    all_macro = split_macros.get('all', {})
    if isinstance(source_macro, dict) and isinstance(all_macro, dict):
        for source, row in source_macro.items():
            if source in all_macro and 'recall_at_1000' in all_macro[source]:
                row['recall_at_1000'] = all_macro[source]['recall_at_1000']


def build_payload(args: argparse.Namespace, started: float) -> dict[str, Any]:
    alphas = parse_float_csv(args.alphas)
    validate_args(args, alphas)
    task_roots = [args.shared_root / task for task in parse_csv(args.tasks)]
    for root in task_roots:
        if not root.exists():
            raise FileNotFoundError(f'missing task root: {root}')
    compiler, _checkpoint = load_trained_compiler(
        args.compiler_checkpoint,
        device_name=args.compiler_device,
    )
    units = [
        run_task(root, alphas=alphas, args=args, compiler=compiler)
        for root in task_roots
    ]
    summary = summarize(units)
    add_recall_at_1000(summary, units)
    return {
        'alpha_decision': summarize_alpha_decision(
            alphas=alphas,
            baseline_alpha=args.baseline_alpha,
            compiler_name=str(args.compiler_name),
            summary=summary,
        ),
        'config': {
            'alphas': [float(alpha) for alpha in alphas],
            'baseline_alpha': float(args.baseline_alpha),
            'bm25_b': float(args.bm25_b),
            'bm25_k1': float(args.bm25_k1),
            'compiler_checkpoint': str(args.compiler_checkpoint),
            'compiler_name': str(args.compiler_name),
            'doc_limit': int(args.doc_limit),
            'heldout_fraction': float(args.heldout_fraction),
            'm549_tail_gamma': float(args.m549_tail_gamma),
            'm549_tail_top_k': int(args.m549_tail_top_k),
            'query_limit': int(args.query_limit),
            'seed': int(args.seed),
            'shared_root': str(args.shared_root),
            'surface': str(args.surface),
            'tasks': parse_csv(args.tasks),
            'top_k': int(args.top_k),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'manifest': {
            'schema': 'm603_p1_fixed_alpha_matrix_v1',
            'score_normalization': 'per-query z-score over task documents',
            'source_boundary': 'fixed P1 alpha points only; no learned gate',
        },
        'summary': summary,
        'units': strip_query_rows(units),
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    payload = build_payload(args, started)
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    log(f'wrote {args.output_root / args.json_name}')
    log(f'wrote {args.output_root / args.report_name}')


if __name__ == '__main__':
    main()

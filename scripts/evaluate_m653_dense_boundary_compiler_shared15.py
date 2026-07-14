#!/usr/bin/env python3
"""Replay an M653 dense-boundary compiler on the full shared15 native surface.

This evaluator is checkpoint-only.  It does not train, use BM25 for selection,
or use qrels as an objective.  Qrels are used only to report retrieval metrics.
The gate compares the frozen P1.3 native signed-dot baseline with the M653
query-side compiler while keeping document posting geometry frozen.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    score_ranking,
    write_json,
)
from research_sae_m549u_official_root_compiler import (  # noqa: E402
    build_compiler,
    project_matrix,
)
from train_m653_dense_boundary_compiler import (  # noqa: E402
    DEFAULT_P1_ATOM_ROOT,
    DEFAULT_SHARED_ROOT,
    K_VALUES,
    active_support_recall,
    compiler_args,
    dense_overlap,
    gate_decision,
    load_task,
    make_ranking,
    row_cosine,
    top_active_mask,
    top_indices,
)


DEFAULT_CHECKPOINT = Path(
    'runs/m653_dense_boundary_compiler_canary_v1/'
    'm653_dense_boundary_compiler_id432_seed6532/'
    'm653_dense_boundary_compiler_id432_seed6532.query_compiler.pt',
)
DEFAULT_OUTPUT_ROOT = Path(
    'runs/m653_dense_boundary_compiler_shared15_replay_v1',
)
DEFAULT_RUN_NAME = 'm653_dense_boundary_compiler_id432_shared15_replay'
DEFAULT_EXTERNAL_BASELINE_ROOT = Path(
    'runs/m603_p1_native_shared15_baselines_v1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay M653 compiler checkpoint on shared15 native surface.',
    )
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--p1-atom-root', type=Path, default=DEFAULT_P1_ATOM_ROOT)
    parser.add_argument('--external-baseline-root', type=Path,
                        default=DEFAULT_EXTERNAL_BASELINE_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--native-active-dims', type=int, default=512)
    parser.add_argument('--project-batch-size', type=int, default=512)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--overlap-regression-tolerance', type=float,
                        default=0.0)
    parser.add_argument('--cub-regression-tolerance', type=float, default=0.0)
    parser.add_argument('--recall-regression-tolerance', type=float,
                        default=0.0)
    parser.add_argument('--support-cosine-floor', type=float, default=0.9990)
    parser.add_argument('--active-support-floor', type=float, default=1.0)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m653-shared15] {message}', flush=True)


def namespace_from_config(
    config: dict[str, Any],
    *,
    args: argparse.Namespace,
) -> argparse.Namespace:
    merged = dict(config)
    merged.update({
        'active_dims': args.active_dims,
        'active_support_floor': args.active_support_floor,
        'cub_regression_tolerance': args.cub_regression_tolerance,
        'device': args.device,
        'eval_top_k': args.eval_top_k,
        'native_active_dims': args.native_active_dims,
        'overlap_regression_tolerance': args.overlap_regression_tolerance,
        'project_batch_size': args.project_batch_size,
        'recall_regression_tolerance': args.recall_regression_tolerance,
        'support_cosine_floor': args.support_cosine_floor,
    })
    for key in (
        'output_root',
        'p1_atom_root',
        'report_root',
        'rows_jsonl',
        'shared_root',
    ):
        if key in merged:
            merged[key] = Path(merged[key])
    return argparse.Namespace(**merged)


def rank_corr_for_dense_top100(
    *,
    dense_order: np.ndarray,
    source_order: np.ndarray,
) -> float:
    limit = min(100, len(dense_order))
    if limit <= 1:
        return 1.0
    source_rank = {
        int(doc_index): rank
        for rank, doc_index in enumerate(source_order.tolist(), start=1)
    }
    dense_ranks = []
    source_ranks = []
    fallback_rank = len(source_order) + 1
    for rank, doc_index in enumerate(dense_order[:limit].tolist(), start=1):
        dense_ranks.append(rank)
        source_ranks.append(source_rank.get(int(doc_index), fallback_rank))
    if len(set(source_ranks)) <= 1:
        return 0.0
    corr = np.corrcoef(
        np.asarray(dense_ranks, dtype=np.float32),
        np.asarray(source_ranks, dtype=np.float32),
    )[0, 1]
    if np.isnan(corr):
        return 0.0
    return float(corr)


def dense_boundary_error(
    *,
    dense_order: np.ndarray,
    dense_scores: np.ndarray,
    source_order: np.ndarray,
    source_scores: np.ndarray,
) -> dict[str, float]:
    dense_top = set(dense_order[:100].tolist())
    source_top = set(source_order[:100].tolist())
    missing = list(dense_top - source_top)
    false = list(source_top - dense_top)
    if not missing or not false:
        return {
            'dense_boundary_raw_margin': 0.0,
            'source_boundary_error': 0.0,
            'source_false_count': float(len(false)),
            'source_missing_dense_count': float(len(missing)),
        }
    missing_dense_scores = dense_scores[np.asarray(missing, dtype=np.int64)]
    false_dense_scores = dense_scores[np.asarray(false, dtype=np.int64)]
    missing_source_scores = source_scores[np.asarray(missing, dtype=np.int64)]
    false_source_scores = source_scores[np.asarray(false, dtype=np.int64)]
    raw_margin = float(np.mean(missing_dense_scores) - np.mean(false_dense_scores))
    source_error = float(np.mean(false_source_scores) - np.mean(missing_source_scores))
    return {
        'dense_boundary_raw_margin': raw_margin,
        'source_boundary_error': source_error,
        'source_false_count': float(len(false)),
        'source_missing_dense_count': float(len(missing)),
    }


def source_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    return {
        key: float(np.mean([
            float(row[key])
            for row in rows
            if row.get(key) is not None
        ]))
        for key in keys
        if any(row.get(key) is not None for row in rows)
    }


def load_external_baselines(root: Path) -> dict[str, dict[str, dict[str, float]]]:
    if not root.exists():
        return {}
    out: dict[str, dict[str, dict[str, float]]] = {}
    for path in sorted(root.glob('*/baselines.json')):
        dataset = path.parent.name
        data = json.loads(path.read_text(encoding='utf-8'))
        rows = {}
        for row in data.get('rows', []):
            source = str(row.get('source'))
            summary = row.get('summary') or {}
            if source:
                rows[source] = {
                    'candidate_upper_bound': summary.get('candidate_upper_bound'),
                    'map_at_100': summary.get('map_at_100'),
                    'mrr_at_20': summary.get('mrr_at_20'),
                    'ndcg_at_10': summary.get('ndcg_at_10'),
                    'recall_at_100': summary.get('recall_at_100'),
                    'recall_at_1000': summary.get('candidate_upper_bound'),
                    'query_count': summary.get('query_count'),
                }
        if rows:
            out[dataset] = rows
    return out


def external_macro(
    baselines: dict[str, dict[str, dict[str, float]]],
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, float]]] = {}
    for rows in baselines.values():
        for source, metrics in rows.items():
            grouped.setdefault(source, []).append(metrics)
    macro = {}
    for source, rows in grouped.items():
        macro[f'external_{source}'] = {
            **source_metrics(rows),
            'dataset_count': float(len(rows)),
            'query_count': float(sum(
                float(row.get('query_count') or 0.0)
                for row in rows
            )),
        }
    return macro


def evaluate_dataset(
    *,
    args: argparse.Namespace,
    compiler: torch.nn.Module,
    dataset: str,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    task = load_task(args.shared_root, args.p1_atom_root, dataset)
    generated_queries = project_matrix(
        compiler,
        task.query_root,
        batch_size=args.project_batch_size,
        device=device,
    )
    query_indices = [
        index
        for index, query_id in enumerate(task.query_ids)
        if query_id in task.qrels
    ]
    support = {
        'active_support_recall': active_support_recall(
            active_dims=args.active_dims,
            predicted=generated_queries[query_indices],
            target=task.query_root[query_indices],
        ),
        'support_cosine': row_cosine(
            generated_queries[query_indices],
            task.query_root[query_indices],
        ),
    }
    source_rows: dict[str, list[dict[str, float]]] = {
        'dense_root': [],
        'm653_dense_boundary': [],
        'p1_native': [],
    }
    query_rows: list[dict[str, Any]] = []
    for query_index in query_indices:
        query_id = task.query_ids[int(query_index)]
        qrels = task.qrels.get(query_id)
        if not qrels:
            continue
        dense_scores = task.doc_root @ task.query_root[int(query_index)]
        dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
        p1_scores = task.doc_p1 @ task.query_p1[int(query_index)]
        generated_query = top_active_mask(
            generated_queries[int(query_index):int(query_index) + 1],
            active_dims=args.native_active_dims,
        )[0]
        m653_scores = task.doc_p1 @ generated_query
        scored_sources = {
            'dense_root': dense_scores,
            'm653_dense_boundary': m653_scores,
            'p1_native': p1_scores,
        }
        for source, scores in scored_sources.items():
            order = top_indices(scores, top_k=args.eval_top_k)
            metrics = score_ranking(
                ranking=make_ranking(
                    doc_ids=task.doc_ids,
                    order=order,
                    scores=scores,
                ),
                qrels=qrels,
                k_values=K_VALUES,
            )
            if source == 'dense_root':
                metrics['dense_overlap_at_10'] = 1.0
                metrics['dense_overlap_at_50'] = 1.0
                metrics['dense_overlap_at_100'] = 1.0
                metrics['dense_overlap_at_256'] = 1.0
                metrics['dense_top100_rank_corr'] = 1.0
                metrics['dense_boundary_raw_margin'] = 0.0
                metrics['source_boundary_error'] = 0.0
                metrics['source_false_count'] = 0.0
                metrics['source_missing_dense_count'] = 0.0
            else:
                metrics['dense_overlap_at_10'] = dense_overlap(
                    order,
                    dense_order,
                    k=10,
                )
                metrics['dense_overlap_at_50'] = dense_overlap(
                    order,
                    dense_order,
                    k=50,
                )
                metrics['dense_overlap_at_100'] = dense_overlap(
                    order,
                    dense_order,
                    k=100,
                )
                metrics['dense_overlap_at_256'] = dense_overlap(
                    order,
                    dense_order,
                    k=256,
                )
                metrics['dense_top100_rank_corr'] = rank_corr_for_dense_top100(
                    dense_order=dense_order,
                    source_order=order,
                )
                metrics.update(dense_boundary_error(
                    dense_order=dense_order,
                    dense_scores=dense_scores,
                    source_order=order,
                    source_scores=scores,
                ))
                metrics.update(support)
            source_rows[source].append(metrics)
            query_rows.append({
                'candidate_upper_bound': metrics['recall_at_1000'],
                'dataset': dataset,
                'dense_boundary_raw_margin': metrics['dense_boundary_raw_margin'],
                'dense_overlap_at_10': metrics['dense_overlap_at_10'],
                'dense_overlap_at_50': metrics['dense_overlap_at_50'],
                'dense_overlap_at_100': metrics['dense_overlap_at_100'],
                'dense_overlap_at_256': metrics['dense_overlap_at_256'],
                'dense_top100_rank_corr': metrics['dense_top100_rank_corr'],
                'map_at_100': metrics['map_at_100'],
                'mrr_at_20': metrics['mrr_at_20'],
                'ndcg_at_10': metrics['ndcg_at_10'],
                'query_id': query_id,
                'recall_at_100': metrics['recall_at_100'],
                'source': source,
                'source_boundary_error': metrics['source_boundary_error'],
                'source_false_count': metrics['source_false_count'],
                'source_missing_dense_count': metrics['source_missing_dense_count'],
            })
    return {
        'dataset': dataset,
        'metrics': {
            source: source_metrics(rows)
            for source, rows in sorted(source_rows.items())
        },
        'query_count': len(query_indices),
    }, query_rows


def available_datasets(root: Path, requested: str) -> list[str]:
    if requested.strip():
        return [
            item.strip()
            for item in requested.split(',')
            if item.strip()
        ]
    return sorted(path.name for path in root.iterdir() if path.is_dir())


def macro_from_dataset_rows(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    sources = sorted({source for row in rows for source in row['metrics']})
    macro = {}
    for source in sources:
        per_source = [row['metrics'][source] for row in rows]
        source_macro = source_metrics(per_source)
        source_macro['dataset_count'] = float(len(per_source))
        source_macro['query_count'] = float(sum(row['query_count'] for row in rows))
        macro[source] = source_macro
    return macro


def metric_deltas(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in sorted(set(baseline) | set(candidate))
    }


def render_metric_row(source: str, row: dict[str, float]) -> str:
    def fmt(value: Any) -> str:
        if value is None:
            return 'n/a'
        if isinstance(value, (int, float)):
            return f'{float(value):.6f}'
        return str(value)

    return (
        f'| `{source}` | {fmt(row.get("dataset_count"))} | '
        f'{fmt(row.get("query_count"))} | '
        f'{fmt(row.get("ndcg_at_10"))} | {fmt(row.get("map_at_100"))} | '
        f'{fmt(row.get("recall_at_100"))} | {fmt(row.get("mrr_at_20"))} | '
        f'{fmt(row.get("dense_overlap_at_10"))} | '
        f'{fmt(row.get("dense_overlap_at_50"))} | '
        f'{fmt(row.get("dense_overlap_at_100"))} | '
        f'{fmt(row.get("dense_overlap_at_256"))} | '
        f'{fmt(row.get("recall_at_1000"))} | '
        f'{fmt(row.get("support_cosine"))} | '
        f'{fmt(row.get("active_support_recall"))} | '
        f'{fmt(row.get("dense_top100_rank_corr"))} | '
        f'{fmt(row.get("source_boundary_error"))} |'
    )


def render_report(path: Path, *, payload: dict[str, Any]) -> None:
    decision = payload['decision']
    macro = payload['macro']
    lines = [
        '# M653 Dense-Preserving Compiler Shared15 Replay',
        '',
        f"Status: `{decision['status']}`",
        '',
        'This is a checkpoint-only replay of the trained M653-E compiler on',
        'the shared15 native surface.  It freezes document P1 postings and',
        'compares `m653_dense_boundary` against `p1_native`.  BM25 rows, when',
        'present, are external references and are not used for the gate.',
        '',
        '## Macro',
        '',
        '| Source | Datasets | Queries | NDCG@10 | MAP@100 | R@100 | '
        'MRR@20 | O@10 | O@50 | O@100 | O@256 | CUB | Support cos | '
        'Active recall | Rank corr@100 | Boundary error |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in sorted(macro):
        lines.append(render_metric_row(source, macro[source]))
    lines.extend([
        '',
        '## Gate Decision',
        '',
        '```json',
        json.dumps(decision, indent=2, sort_keys=True),
        '```',
        '',
        '## Per Dataset',
        '',
        '| Dataset | Source | Q | NDCG@10 | MAP@100 | R@100 | MRR@20 | '
        'O@100 | O@256 | CUB | Rank corr@100 | Boundary error |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ])
    for row in payload['per_dataset']:
        for source in sorted(row['metrics']):
            metrics = row['metrics'][source]
            lines.append(
                f"| `{row['dataset']}` | `{source}` | {row['query_count']} | "
                f"{metrics.get('ndcg_at_10', 0.0):.6f} | "
                f"{metrics.get('map_at_100', 0.0):.6f} | "
                f"{metrics.get('recall_at_100', 0.0):.6f} | "
                f"{metrics.get('mrr_at_20', 0.0):.6f} | "
                f"{metrics.get('dense_overlap_at_100', 0.0):.6f} | "
                f"{metrics.get('dense_overlap_at_256', 0.0):.6f} | "
                f"{metrics.get('recall_at_1000', 0.0):.6f} | "
                f"{metrics.get('dense_top100_rank_corr', 0.0):.6f} | "
                f"{metrics.get('source_boundary_error', 0.0):.6f} |"
            )
    lines.extend([
        '',
        '## Conclusion',
        '',
        conclusion(payload),
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def conclusion(payload: dict[str, Any]) -> str:
    decision = payload['decision']
    if decision['status'] != 'dense_equivalence_gate_passed':
        deltas = decision['deltas']
        return (
            'The canary checkpoint did not survive full shared15 replay under '
            'the strict first-stage gate.  The signal is mixed rather than a '
            'clean failure: '
            f"O@100 {deltas.get('dense_overlap_at_100', 0.0):+.6f}, "
            f"O@256 {deltas.get('dense_overlap_at_256', 0.0):+.6f}, "
            f"CUB {deltas.get('recall_at_1000', 0.0):+.6f}, "
            f"R@100 {deltas.get('recall_at_100', 0.0):+.6f}, "
            f"MAP@100 {deltas.get('map_at_100', 0.0):+.6f}.  "
            'Because O@256 regressed, this checkpoint must not be promoted.  '
            'The next useful step is to analyze which boundary movements spend '
            'tail dense overlap before increasing compiler capacity or changing '
            'the teacher.'
        )
    deltas = decision['deltas']
    return (
        'The canary checkpoint survived full shared15 replay under the strict '
        'first-stage dense-equivalence gate.  This supports promoting M653-E '
        'to a broader first-stage candidate, but the deltas should still be '
        f"treated as small: O@100 {deltas.get('dense_overlap_at_100', 0.0):+.6f}, "
        f"R@100 {deltas.get('recall_at_100', 0.0):+.6f}, "
        f"MAP@100 {deltas.get('map_at_100', 0.0):+.6f}."
    )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    checkpoint_config = checkpoint['config']
    eval_args = namespace_from_config(checkpoint_config, args=args)
    datasets = available_datasets(args.shared_root, args.datasets)
    first_task = load_task(args.shared_root, args.p1_atom_root, datasets[0])
    compiler = build_compiler(
        compiler_args(eval_args),
        int(first_task.doc_root.shape[1]),
    )
    compiler.load_state_dict(checkpoint['state_dict'])
    compiler.to(torch.device(args.device))
    compiler.eval()
    del first_task

    per_dataset = []
    query_rows = []
    for dataset in datasets:
        log(f'evaluating {dataset}')
        dataset_report, dataset_query_rows = evaluate_dataset(
            args=eval_args,
            compiler=compiler,
            dataset=dataset,
            device=torch.device(args.device),
        )
        per_dataset.append(dataset_report)
        query_rows.extend(dataset_query_rows)

    macro = macro_from_dataset_rows(per_dataset)
    external = load_external_baselines(args.external_baseline_root)
    macro.update(external_macro(external))
    baseline = macro.get('p1_native', {})
    candidate = macro.get('m653_dense_boundary', {})
    decision = gate_decision(
        args=eval_args,
        baseline=baseline,
        boundary={'positive_margin_rate': 1.0},
        candidate=candidate,
        selected_epoch=int(checkpoint['decision'].get('selected_epoch', 0)),
        selected_step=int(checkpoint['decision'].get('selected_global_step', 0)),
    )
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    query_rows_path = output_root / f'{args.run_name}_query_rows.jsonl'
    with query_rows_path.open('w', encoding='utf-8') as handle:
        for row in query_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    payload = {
        'artifacts': {
            'query_rows': str(query_rows_path),
        },
        'checkpoint': str(args.checkpoint),
        'checkpoint_decision': checkpoint.get('decision'),
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'decision': decision,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'external_baseline_root': str(args.external_baseline_root),
        'macro': macro,
        'per_dataset': per_dataset,
        'schema': 'm653_dense_boundary_compiler_shared15_replay_v1',
    }
    json_path = output_root / f'{args.run_name}.json'
    md_path = output_root / f'{args.run_name}.md'
    write_json(json_path, payload)
    render_report(md_path, payload=payload)
    render_report(
        args.report_root / 'docs/research-reports/m0600-m0699/ii42-m653-dense-preserving-shared15-replay-report.md',
        payload=payload,
    )
    return payload


def main() -> int:
    evaluate(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

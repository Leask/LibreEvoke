#!/usr/bin/env python3
"""Build the M548 BM25-pre monotonic frontier report.

M548 is still a dense-only stage.  It combines:

* M546 teacher-fit traces for the monotonic output compiler.
* M547-style dense retrieval metrics for a gamma frontier.

The purpose is to decide whether the current bounded monotonic compiler is
solid enough before introducing BM25 or any search-aware training objective.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import write_json


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m548-monotonic-frontier-report')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Render M548 monotonic frontier report.',
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--m546-jsons', type=Path, nargs='+', required=True)
    parser.add_argument('--m548-retrieval-json', type=Path, required=True)
    parser.add_argument('--support-drop-floor', type=float, default=0.0005)
    parser.add_argument('--recall-drop-floor', type=float, default=0.0003)
    parser.add_argument('--overlap-at-100-floor', type=float, default=0.994)
    parser.add_argument('--json-name', default='m548_monotonic_frontier.json')
    parser.add_argument('--report-name', default='m548_monotonic_frontier.md')
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def infer_run_name(path: Path) -> str:
    return path.parent.name or path.stem


def teacher_trace_rows(paths: Sequence[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        payload = load_json(path)
        initial = payload.get('initial_summary', {})
        initial_support = float(initial.get('support_cosine', 0.0))
        initial_active = float(initial.get('active_recall', 0.0))
        initial_kl = float(initial.get('soft_support_kl', 0.0))
        for row in payload.get('training', {}).get('trace', []):
            gamma = float_or_none(row.get('monotonic_gamma'))
            support = float_or_none(row.get('eval_support_cosine'))
            active = float_or_none(row.get('eval_active_recall'))
            kl = float_or_none(row.get('eval_soft_support_kl'))
            if gamma is None or support is None or active is None or kl is None:
                continue
            support_drop = initial_support - support
            active_drop = initial_active - active
            kl_improvement = initial_kl - kl
            rows.append({
                'active_drop': active_drop,
                'active_recall': active,
                'checkpoint': row.get('checkpoint', ''),
                'gamma': gamma,
                'kl_improvement': kl_improvement,
                'kl_relative_improvement': (
                    kl_improvement / initial_kl if initial_kl > 0.0 else 0.0
                ),
                'run': infer_run_name(path),
                'selection_constraints_ok': bool(
                    row.get('selection_constraints_ok', False),
                ),
                'soft_support_kl': kl,
                'support_cosine': support,
                'support_drop': support_drop,
            })
    return rows


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def aggregate_teacher_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row['checkpoint']), []).append(row)
    aggregates = []
    for checkpoint, items in sorted(grouped.items()):
        aggregates.append({
            'active_drop_mean': mean([float(row['active_drop']) for row in items]),
            'gamma_mean': mean([float(row['gamma']) for row in items]),
            'kl_improvement_mean': mean([
                float(row['kl_improvement'])
                for row in items
            ]),
            'kl_relative_improvement_mean': mean([
                float(row['kl_relative_improvement'])
                for row in items
            ]),
            'passes_all_runs': all(
                bool(row['selection_constraints_ok'])
                for row in items
            ),
            'runs': len(items),
            'support_drop_mean': mean([
                float(row['support_drop'])
                for row in items
            ]),
            'teacher_checkpoint': checkpoint,
        })
    return aggregates


def retrieval_rows(path: Path) -> list[dict[str, Any]]:
    payload = load_json(path)
    source_macro = payload.get('summary', {}).get('source_macro', {})
    rows = []
    for source, row in source_macro.items():
        rows.append({
            'dense_overlap_at_10': float(row.get('dense_overlap_at_10', 0.0)),
            'dense_overlap_at_100': float(row.get('dense_overlap_at_100', 0.0)),
            'delta_ndcg_at_10_vs_exact': float(
                row.get('delta_ndcg_at_10_vs_exact', 0.0),
            ),
            'delta_recall_at_100_vs_exact': float(
                row.get('delta_recall_at_100_vs_exact', 0.0),
            ),
            'gamma': float_or_none(row.get('gamma')),
            'map_at_100': float(row.get('map_at_100', 0.0)),
            'mrr_at_20': float(row.get('mrr_at_20', 0.0)),
            'ndcg_at_10': float(row.get('ndcg_at_10', 0.0)),
            'recall_at_100': float(row.get('recall_at_100', 0.0)),
            'source': source,
            'tasks': int(row.get('tasks', 0)),
        })
    return sorted(rows, key=source_sort_key)


def source_sort_key(row: dict[str, Any]) -> tuple[int, float, str]:
    source = str(row['source'])
    if source == 'exact_dense':
        return (0, 0.0, source)
    if source in {'dense_fp16', 'row_int8'}:
        return (1, 0.0, source)
    gamma = row.get('gamma')
    return (2, float(gamma) if gamma is not None else 0.0, source)


def mark_retrieval_gates(
    rows: Sequence[dict[str, Any]],
    *,
    recall_drop_floor: float,
    overlap_at_100_floor: float,
) -> list[dict[str, Any]]:
    marked = []
    for row in rows:
        is_gamma = row.get('gamma') is not None
        recall_ok = (
            float(row['delta_recall_at_100_vs_exact'])
            >= -max(0.0, recall_drop_floor)
        )
        overlap_ok = (
            float(row['dense_overlap_at_100'])
            >= max(0.0, overlap_at_100_floor)
        )
        marked.append({
            **row,
            'retrieval_gate_ok': (not is_gamma) or (recall_ok and overlap_ok),
            'retrieval_overlap_ok': overlap_ok,
            'retrieval_recall_ok': recall_ok,
        })
    return marked


def select_teacher_gamma(
    aggregates: Sequence[dict[str, Any]],
    *,
    support_drop_floor: float,
) -> dict[str, Any] | None:
    candidates = []
    for row in aggregates:
        if not row.get('passes_all_runs', False):
            continue
        if float(row['support_drop_mean']) > support_drop_floor:
            continue
        if float(row['kl_improvement_mean']) <= 0.0:
            continue
        candidates.append(row)
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda row: (
            float(row['kl_improvement_mean']),
            -float(row['support_drop_mean']),
        ),
    )


def closest_retrieval_row(
    rows: Sequence[dict[str, Any]],
    *,
    gamma: float,
) -> dict[str, Any] | None:
    gamma_rows = [row for row in rows if row.get('gamma') is not None]
    if not gamma_rows:
        return None
    return min(gamma_rows, key=lambda row: abs(float(row['gamma']) - gamma))


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    teacher = payload['summary'].get('teacher_selected')
    retrieval = payload['summary'].get('teacher_selected_retrieval')
    lines = [
        '# M548 BM25-Pre Monotonic Frontier',
        '',
        'M548 keeps the route strictly before BM25 and search-aware training.',
        'It validates the M546 bounded monotonic output compiler as a dense-only',
        'stage-one surface.',
        '',
        '## Decision',
        '',
    ]
    if teacher:
        lines.extend([
            (
                f"- Teacher-fit selected checkpoint: "
                f"`{teacher['teacher_checkpoint']}`."
            ),
            f"- Selected gamma: `{teacher['gamma_mean']:.8f}`.",
            (
                f"- Mean KL improvement: "
                f"`{teacher['kl_relative_improvement_mean']:.2%}`."
            ),
            (
                f"- Mean support cosine drop: "
                f"`{teacher['support_drop_mean']:.8f}`."
            ),
            '- The selected gamma is chosen by teacher-fit gates, not qrels.',
        ])
    else:
        lines.append('- No non-identity gamma passed the teacher-fit gate.')
    if retrieval:
        lines.extend([
            (
                f"- Retrieval row nearest selected gamma: "
                f"`{retrieval['source']}`."
            ),
            (
                f"- Dense-only retrieval delta: "
                f"NDCG@10 `{retrieval['delta_ndcg_at_10_vs_exact']:+.5f}`, "
                f"Recall@100 `{retrieval['delta_recall_at_100_vs_exact']:+.5f}`, "
                f"O@100 `{retrieval['dense_overlap_at_100']:.5f}`."
            ),
        ])
    lines.extend([
        '',
        '## Teacher-Fit Frontier',
        '',
        (
            '| Checkpoint | Runs | Gamma Mean | Support Drop | Active Drop | '
            'KL Improvement | KL Relative | Passes |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for row in payload['teacher_fit_aggregate']:
        lines.append(
            f"| `{row['teacher_checkpoint']}` | {row['runs']} | "
            f"{row['gamma_mean']:.8f} | "
            f"{row['support_drop_mean']:.8f} | "
            f"{row['active_drop_mean']:.8f} | "
            f"{row['kl_improvement_mean']:.8f} | "
            f"{row['kl_relative_improvement_mean']:.2%} | "
            f"{'yes' if row['passes_all_runs'] else 'no'} |",
        )
    lines.extend([
        '',
        '## Dense-Only Retrieval Frontier',
        '',
        (
            '| Source | Gamma | NDCG@10 | MAP@100 | R@100 | MRR@20 | '
            'O@100 | dNDCG | dR@100 | Gate |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for row in payload['retrieval_rows']:
        gamma = row.get('gamma')
        gamma_text = f'{gamma:.8f}' if gamma is not None else ''
        lines.append(
            f"| `{row['source']}` | {gamma_text} | "
            f"{row['ndcg_at_10']:.5f} | {row['map_at_100']:.5f} | "
            f"{row['recall_at_100']:.5f} | {row['mrr_at_20']:.5f} | "
            f"{row['dense_overlap_at_100']:.5f} | "
            f"{row['delta_ndcg_at_10_vs_exact']:+.5f} | "
            f"{row['delta_recall_at_100_vs_exact']:+.5f} | "
            f"{'pass' if row['retrieval_gate_ok'] else 'fail'} |",
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- The useful BM25-pre lever is a global monotonic magnitude exponent,',
        '  not an unconstrained output compiler.',
        '- Exact active support is preserved by construction for monotonic power;',
        '  the only real tradeoff is KL improvement versus support geometry and',
        '  dense-ranking overlap.',
        '- If the retrieval frontier does not reveal a larger safe gamma, the',
        '  current `~1.0256` gamma is already the practical pre-BM25 stopping',
        '  point.  The next gain should then come from a separate BM25/search',
        '  stage, not from further dense-only compiler tuning.',
        '',
        '## Config',
        '',
        f"`{payload['config']}`",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    teacher_rows = teacher_trace_rows(args.m546_jsons)
    teacher_aggregate = aggregate_teacher_rows(teacher_rows)
    retrieval = mark_retrieval_gates(
        retrieval_rows(args.m548_retrieval_json),
        recall_drop_floor=args.recall_drop_floor,
        overlap_at_100_floor=args.overlap_at_100_floor,
    )
    teacher_selected = select_teacher_gamma(
        teacher_aggregate,
        support_drop_floor=args.support_drop_floor,
    )
    selected_retrieval = None
    if teacher_selected is not None:
        selected_retrieval = closest_retrieval_row(
            retrieval,
            gamma=float(teacher_selected['gamma_mean']),
        )
    return {
        'config': {
            'm546_jsons': [str(path) for path in args.m546_jsons],
            'm548_retrieval_json': str(args.m548_retrieval_json),
            'overlap_at_100_floor': args.overlap_at_100_floor,
            'recall_drop_floor': args.recall_drop_floor,
            'support_drop_floor': args.support_drop_floor,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'retrieval_rows': retrieval,
        'summary': {
            'teacher_selected': teacher_selected,
            'teacher_selected_retrieval': selected_retrieval,
        },
        'teacher_fit_aggregate': teacher_aggregate,
        'teacher_fit_rows': teacher_rows,
    }


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = build_payload(args)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

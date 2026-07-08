#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from rankstage_l_common import (
    METRIC_KEYS,
    cohort_for_first_positive,
    dataset_from_id,
    first_positive_rank,
    mean_by_group,
    paired_bootstrap,
    per_query_metrics,
    read_jsonl,
    sort_with_scores,
    split_for_query,
    summarize_metric_rows,
    write_csv,
    write_json,
)


DEFAULT_MANIFEST = Path(
    '/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/'
    'rankstage_l_eval_manifest.json'
)
DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/rankstage-l-p1-baseline-eval-v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate RankStage-L B800 baseline or teacher rerank scores.'
    )
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--candidate-scores', type=Path)
    parser.add_argument('--candidate-label', default='b800_rrf')
    parser.add_argument('--split', choices=('all', 'train', 'validation', 'test'), default='all')
    parser.add_argument('--surface', action='append', default=[])
    parser.add_argument('--rerank-depth', type=int, default=0)
    parser.add_argument('--bootstrap-samples', type=int, default=1000)
    parser.add_argument('--bootstrap-seed', type=int, default=42)
    return parser.parse_args()


def load_score_rows(path: Path | None) -> dict[tuple[str, str], dict[str, Any]]:
    if path is None:
        return {}
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(path):
        key = (str(row.get('surface') or ''), str(row.get('query_id') or ''))
        if not key[0] or not key[1]:
            continue
        rows[key] = row
    return rows


def aligned_scores(
    row: dict[str, Any],
    score_row: dict[str, Any],
    *,
    rerank_depth: int,
) -> tuple[list[str], list[float], list[float]] | None:
    doc_ids = [str(value) for value in row.get('candidate_doc_ids') or []]
    labels = [float(value) for value in row.get('labels') or []]
    scored_doc_ids = [str(value) for value in score_row.get('candidate_doc_ids') or []]
    scores = [float(value) for value in score_row.get('scores') or []]
    if len(scored_doc_ids) != len(scores) or not scored_doc_ids:
        return None
    score_by_doc = dict(zip(scored_doc_ids, scores))
    depth = rerank_depth or int(score_row.get('rerank_depth') or len(scored_doc_ids))
    depth = min(depth, len(doc_ids))
    if any(doc_id not in score_by_doc for doc_id in doc_ids[:depth]):
        return None
    aligned = [score_by_doc[doc_id] for doc_id in doc_ids[:depth]]
    aligned.extend([0.0] * max(0, len(doc_ids) - depth))
    return sort_with_scores(doc_ids, labels, aligned, rerank_depth=depth)


def row_with_metrics(
    *,
    surface: str,
    row: dict[str, Any],
    labels: Sequence[float],
    doc_ids: Sequence[str],
    label: str,
    baseline_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    query_id = str(row.get('query_id') or '')
    metrics = per_query_metrics(labels)
    first_rank = metrics.get('first_positive_rank')
    baseline_rank = (
        baseline_metrics.get('first_positive_rank')
        if baseline_metrics is not None
        else first_positive_rank([float(value) for value in row.get('labels') or []])
    )
    output: dict[str, Any] = {
        'surface': surface,
        'query_id': query_id,
        'label': label,
        'split': split_for_query(query_id),
        'dataset': dataset_from_id(query_id),
        'source_family': str(row.get('source_family') or ''),
        'candidate_depth': len(row.get('candidate_doc_ids') or []),
        'first_positive_rank': first_rank,
        'baseline_first_positive_rank': baseline_rank,
        'baseline_cohort': cohort_for_first_positive(
            int(baseline_rank) if baseline_rank is not None else None
        ),
    }
    output.update(metrics)
    if baseline_metrics is not None:
        for key in METRIC_KEYS:
            output[f'delta_{key}'] = float(metrics[key]) - float(baseline_metrics[key])
        output['delta_first_positive_rank'] = (
            None
            if first_rank is None or baseline_rank is None
            else int(baseline_rank) - int(first_rank)
        )
        output['win_loss_ndcg@20'] = (
            'win'
            if output['delta_ndcg@20'] > 1.0e-12
            else 'loss'
            if output['delta_ndcg@20'] < -1.0e-12
            else 'tie'
        )
    return output


def should_include(row: dict[str, Any], split: str) -> bool:
    if split == 'all':
        return True
    return split_for_query(str(row.get('query_id') or '')) == split


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    selected_surfaces = set(args.surface or manifest['surfaces'].keys())
    score_rows = load_score_rows(args.candidate_scores)
    baseline_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    coverage = {
        'candidate_score_rows': len(score_rows),
        'missing_score_rows': 0,
        'unaligned_score_rows': 0,
        'evaluated_candidate_queries': 0,
    }

    for surface, surface_info in manifest['surfaces'].items():
        if surface not in selected_surfaces:
            continue
        candidate_path = Path(surface_info['candidate_rows'])
        for row in read_jsonl(candidate_path):
            if not should_include(row, args.split):
                continue
            query_id = str(row.get('query_id') or '')
            docs = [str(value) for value in row.get('candidate_doc_ids') or []]
            labels = [float(value) for value in row.get('labels') or []]
            baseline_metric_row = row_with_metrics(
                surface=surface,
                row=row,
                labels=labels,
                doc_ids=docs,
                label='b800_rrf',
            )
            if args.candidate_scores is None:
                baseline_rows.append(baseline_metric_row)
                continue

            score_row = score_rows.get((surface, query_id))
            if score_row is None:
                coverage['missing_score_rows'] += 1
                continue
            aligned = aligned_scores(row, score_row, rerank_depth=args.rerank_depth)
            if aligned is None:
                coverage['unaligned_score_rows'] += 1
                continue
            reranked_docs, reranked_labels, _scores = aligned
            candidate_metric_row = row_with_metrics(
                surface=surface,
                row=row,
                labels=reranked_labels,
                doc_ids=reranked_docs,
                label=args.candidate_label,
                baseline_metrics=baseline_metric_row,
            )
            baseline_rows.append(baseline_metric_row)
            candidate_rows.append(candidate_metric_row)
            coverage['evaluated_candidate_queries'] += 1

    active_rows = candidate_rows if args.candidate_scores is not None else baseline_rows
    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'manifest': str(args.manifest),
        'manifest_id': manifest.get('manifest_id'),
        'label': args.candidate_label,
        'split': args.split,
        'surfaces': sorted(selected_surfaces),
        'query_count': len(active_rows),
        'baseline_query_count': len(baseline_rows),
        'metrics': summarize_metric_rows(active_rows),
        'by_surface': mean_by_group(active_rows, 'surface'),
        'by_dataset': mean_by_group(active_rows, 'dataset'),
        'by_cohort': mean_by_group(active_rows, 'baseline_cohort'),
        'first_positive_rank_distribution': first_positive_distribution(active_rows),
        'coverage': coverage,
    }
    if args.candidate_scores is not None:
        summary['baseline_metrics_on_evaluated_queries'] = summarize_metric_rows(baseline_rows)
        summary['deltas'] = {
            key: summary['metrics'][key] - summary['baseline_metrics_on_evaluated_queries'][key]
            for key in METRIC_KEYS
        }
        summary['win_loss_ndcg@20'] = dict(
            sorted(Counter(str(row.get('win_loss_ndcg@20')) for row in candidate_rows).items())
        )
        summary['bootstrap'] = paired_bootstrap(
            baseline_rows,
            candidate_rows,
            metrics=METRIC_KEYS,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )
        summary['noharm'] = noharm_summary(baseline_rows, candidate_rows)
        summary['paired_by_surface'] = paired_group_deltas(
            baseline_rows,
            candidate_rows,
            'surface',
        )
        summary['paired_by_dataset'] = paired_group_deltas(
            baseline_rows,
            candidate_rows,
            'dataset',
        )
        summary['paired_by_cohort'] = paired_group_deltas(
            baseline_rows,
            candidate_rows,
            'baseline_cohort',
        )
    return {
        'summary': summary,
        'baseline_rows': baseline_rows,
        'candidate_rows': candidate_rows,
        'active_rows': active_rows,
    }


def first_positive_distribution(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        rank = row.get('first_positive_rank')
        if rank is None or rank == '':
            counts['missing'] += 1
        else:
            value = int(rank)
            if value <= 20:
                counts['001-020'] += 1
            elif value <= 50:
                counts['021-050'] += 1
            elif value <= 100:
                counts['051-100'] += 1
            elif value <= 200:
                counts['101-200'] += 1
            elif value <= 400:
                counts['201-400'] += 1
            else:
                counts['401-800'] += 1
    return dict(sorted(counts.items()))


def noharm_summary(
    baseline_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    by_cohort: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for base, candidate in zip(baseline_rows, candidate_rows):
        by_cohort[str(base.get('baseline_cohort') or 'unknown')].append((base, candidate))

    output: dict[str, Any] = {}
    for cohort, pairs in sorted(by_cohort.items()):
        if not pairs:
            continue
        row: dict[str, Any] = {'queries': len(pairs)}
        for key in ('ndcg@20', 'hit@20', 'hit@50', 'hit@100'):
            row[f'delta_{key}'] = sum(
                float(candidate[key]) - float(base[key]) for base, candidate in pairs
            ) / len(pairs)
        row['lost_hit@20'] = sum(
            1
            for base, candidate in pairs
            if float(base['hit@20']) > float(candidate['hit@20'])
        )
        row['lost_hit@50'] = sum(
            1
            for base, candidate in pairs
            if float(base['hit@50']) > float(candidate['hit@50'])
        )
        row['lost_hit@100'] = sum(
            1
            for base, candidate in pairs
            if float(base['hit@100']) > float(candidate['hit@100'])
        )
        output[cohort] = row
    return output


def paired_group_deltas(
    baseline_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
    group_key: str,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for base, candidate in zip(baseline_rows, candidate_rows):
        groups[str(candidate.get(group_key) or base.get(group_key) or 'unknown')].append(
            (base, candidate)
        )
    output: dict[str, dict[str, Any]] = {}
    for group, pairs in sorted(groups.items()):
        base_items = [base for base, _candidate in pairs]
        candidate_items = [candidate for _base, candidate in pairs]
        base_metrics = summarize_metric_rows(base_items)
        candidate_metrics = summarize_metric_rows(candidate_items)
        output[group] = {
            'queries': len(pairs),
            'baseline': base_metrics,
            'candidate': candidate_metrics,
            'deltas': {
                key: candidate_metrics[key] - base_metrics[key]
                for key in METRIC_KEYS
            },
        }
    return output


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# RankStage-L Evaluation: {summary['label']}",
        '',
        f"- Generated at: `{summary['generated_at']}`",
        f"- Manifest id: `{summary.get('manifest_id')}`",
        f"- Split: `{summary['split']}`",
        f"- Queries: `{summary['query_count']}`",
        '',
        '## Overall Metrics',
        '',
        '| metric | value |',
        '|---|---:|',
    ]
    for key in METRIC_KEYS:
        lines.append(f"| {key} | {fmt(summary['metrics'].get(key, 0.0))} |")
    if 'deltas' in summary:
        lines.extend(['', '## Deltas vs B800 RRF', '', '| metric | delta | bootstrap 95% CI |', '|---|---:|---|'])
        for key in METRIC_KEYS:
            boot = summary.get('bootstrap', {}).get(key, {})
            lines.append(
                f"| {key} | {fmt(summary['deltas'].get(key, 0.0))} | "
                f"[{fmt(boot.get('ci95_low', 0.0))}, {fmt(boot.get('ci95_high', 0.0))}] |"
            )
        lines.extend(['', '## No-Harm Cohorts', '', '| cohort | queries | delta hit@20 | delta hit@50 | delta hit@100 | lost hit@100 |', '|---|---:|---:|---:|---:|---:|'])
        for cohort, row in summary.get('noharm', {}).items():
            lines.append(
                f"| {cohort} | {row['queries']} | {fmt(row['delta_hit@20'])} | "
                f"{fmt(row['delta_hit@50'])} | {fmt(row['delta_hit@100'])} | {row['lost_hit@100']} |"
            )
        lines.extend(['', f"- Win/loss/tie by NDCG@20: `{summary.get('win_loss_ndcg@20', {})}`"])
        lines.extend(['', '## Paired Surface Deltas', '', '| surface | queries | delta ndcg@20 | delta hit@20 | delta hit@50 | delta hit@100 |', '|---|---:|---:|---:|---:|---:|'])
        for surface, row in summary.get('paired_by_surface', {}).items():
            deltas = row.get('deltas', {})
            lines.append(
                f"| {surface} | {row['queries']} | {fmt(deltas.get('ndcg@20', 0.0))} | "
                f"{fmt(deltas.get('hit@20', 0.0))} | {fmt(deltas.get('hit@50', 0.0))} | "
                f"{fmt(deltas.get('hit@100', 0.0))} |"
            )
    lines.extend(['', '## By Surface', '', '| surface | queries | ndcg@20 | hit@50 | hit@100 |', '|---|---:|---:|---:|---:|'])
    for surface, row in summary['by_surface'].items():
        lines.append(
            f"| {surface} | {row['queries']} | {fmt(row.get('ndcg@20', 0.0))} | "
            f"{fmt(row.get('hit@50', 0.0))} | {fmt(row.get('hit@100', 0.0))} |"
        )
    lines.extend(['', '## Coverage', '', '```json', json.dumps(summary.get('coverage', {}), indent=2, sort_keys=True), '```', ''])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    result = evaluate(args)
    summary = result['summary']
    write_json(args.output_root / f'{args.candidate_label}_summary.json', summary)
    write_csv(args.output_root / f'{args.candidate_label}_per_query.csv', result['active_rows'])
    if args.candidate_scores is not None:
        write_csv(args.output_root / f'{args.candidate_label}_baseline_per_query.csv', result['baseline_rows'])
    md = render_markdown(summary)
    (args.output_root / f'{args.candidate_label}_report.md').write_text(md + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

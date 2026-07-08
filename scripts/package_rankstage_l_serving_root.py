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
    paired_bootstrap,
    per_query_metrics,
    read_jsonl,
    split_for_query,
    summarize_metric_rows,
    write_csv,
    write_json,
)


DEFAULT_MANIFEST = Path(
    '/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/'
    'rankstage_l_eval_manifest.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Package RankStage-L serving-wrapper candidate rows as standard '
            'surface candidate roots and audit the local20 serving contract.'
        )
    )
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--serving-candidate-rows', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'validation', 'test'), required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--surface', action='append', default=[])
    parser.add_argument('--expected-depth', type=int, default=800)
    parser.add_argument('--local-depth', type=int, default=20)
    parser.add_argument('--bootstrap-samples', type=int, default=1000)
    parser.add_argument('--bootstrap-seed', type=int, default=42)
    parser.add_argument(
        '--link-mode',
        choices=('symlink', 'copy'),
        default='symlink',
        help='How to attach documents/queries/qrels files from the B800 roots.',
    )
    parser.add_argument(
        '--allow-violations',
        action='store_true',
        help='Write outputs even if the local20 serving contract fails.',
    )
    return parser.parse_args()


def symlink_or_copy(source: Path, target: Path, *, mode: str) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    if not source.exists() and not source.is_symlink():
        return
    if mode == 'symlink':
        target.symlink_to(source)
        return
    if source.is_dir():
        raise ValueError(f'copy mode does not support directories: {source}')
    target.write_bytes(source.read_bytes())


def doc_ids(row: dict[str, Any]) -> list[str]:
    return [str(value) for value in row.get('candidate_doc_ids') or []]


def labels(row: dict[str, Any]) -> list[float]:
    return [float(value) for value in row.get('labels') or []]


def row_surface_hint(row: dict[str, Any]) -> str | None:
    value = row.get('surface')
    if value:
        return str(value)
    cascade = row.get('rankstage_l_cascade') or {}
    value = cascade.get('surface')
    if value:
        return str(value)
    return None


def metric_row(
    *,
    surface: str,
    source_row: dict[str, Any],
    row_labels: Sequence[float],
    label: str,
    baseline_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    query_id = str(source_row.get('query_id') or '')
    metrics = per_query_metrics(row_labels)
    first_rank = metrics.get('first_positive_rank')
    baseline_rank = (
        baseline_metrics.get('first_positive_rank')
        if baseline_metrics is not None
        else first_positive_rank(labels(source_row))
    )
    output: dict[str, Any] = {
        'surface': surface,
        'query_id': query_id,
        'label': label,
        'split': split_for_query(query_id),
        'dataset': dataset_from_id(query_id),
        'source_family': str(source_row.get('source_family') or ''),
        'candidate_depth': len(doc_ids(source_row)),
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


def noharm_summary(
    baseline_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    by_cohort: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for base, candidate in zip(baseline_rows, candidate_rows):
        by_cohort[str(base.get('baseline_cohort') or 'unknown')].append((base, candidate))
    output: dict[str, Any] = {}
    for cohort, pairs in sorted(by_cohort.items()):
        row: dict[str, Any] = {'queries': len(pairs)}
        for key in ('ndcg@20', 'hit@20', 'hit@50', 'hit@100'):
            row[f'delta_{key}'] = sum(
                float(candidate[key]) - float(base[key]) for base, candidate in pairs
            ) / len(pairs)
        for key in ('hit@20', 'hit@50', 'hit@100'):
            row[f'lost_{key}'] = sum(
                1 for base, candidate in pairs if float(base[key]) > float(candidate[key])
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
        group = str(candidate.get(group_key) or base.get(group_key) or 'unknown')
        groups[group].append((base, candidate))
    output: dict[str, dict[str, Any]] = {}
    for group, pairs in sorted(groups.items()):
        base_metrics = summarize_metric_rows([base for base, _candidate in pairs])
        candidate_metrics = summarize_metric_rows([candidate for _base, candidate in pairs])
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


def find_surface_for_serving_row(
    *,
    row: dict[str, Any],
    selected_surfaces: set[str],
    expected_by_query: dict[str, list[tuple[str, dict[str, Any]]]],
) -> str | None:
    hint = row_surface_hint(row)
    if hint in selected_surfaces:
        return hint
    query_id = str(row.get('query_id') or '')
    candidates = expected_by_query.get(query_id, [])
    if len(candidates) == 1:
        return candidates[0][0]
    row_doc_set = set(doc_ids(row))
    matches = [
        surface
        for surface, base_row in candidates
        if set(doc_ids(base_row)) == row_doc_set
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def audit_pair(
    *,
    base_row: dict[str, Any],
    output_row: dict[str, Any],
    expected_depth: int,
    local_depth: int,
) -> tuple[list[str], str, int]:
    base_docs = doc_ids(base_row)
    out_docs = doc_ids(output_row)
    base_labels = labels(base_row)
    out_labels = labels(output_row)
    violations: list[str] = []

    if len(base_docs) != expected_depth:
        violations.append('base_depth_mismatch')
    if len(out_docs) != expected_depth:
        violations.append('output_depth_mismatch')
    if len(out_docs) != len(set(out_docs)):
        violations.append('duplicate_output_docs')
    if set(out_docs) != set(base_docs):
        violations.append('candidate_membership_mismatch')
    if set(out_docs[:local_depth]) != set(base_docs[:local_depth]):
        violations.append('local_top_membership_mismatch')
    if out_docs[local_depth:] != base_docs[local_depth:]:
        violations.append('tail_order_mismatch')
    if len(out_labels) != len(out_docs):
        violations.append('label_length_mismatch')
    else:
        label_by_doc = dict(zip(base_docs, base_labels))
        for index, doc_id in enumerate(out_docs):
            if float(out_labels[index]) != float(label_by_doc.get(doc_id, 0.0)):
                violations.append('label_alignment_mismatch')
                break

    original_ranks = output_row.get('rankstage_l_original_ranks')
    if original_ranks is not None and len(original_ranks) == len(out_docs):
        rank_by_doc = {doc_id: index + 1 for index, doc_id in enumerate(base_docs)}
        expected_ranks = [rank_by_doc.get(doc_id) for doc_id in out_docs]
        if [int(value) for value in original_ranks] != expected_ranks:
            violations.append('original_rank_trace_mismatch')

    cascade = output_row.get('rankstage_l_cascade') or {}
    action = str(cascade.get('action') or 'unknown')
    if action in {'b800_missing_score', 'b800_gate_fallback', 'b800_gate_missing'} and out_docs != base_docs:
        violations.append('fallback_order_mismatch')
    moved_local_docs = sum(
        1
        for index, doc_id in enumerate(out_docs[:local_depth])
        if index >= len(base_docs) or doc_id != base_docs[index]
    )
    return violations, action, moved_local_docs


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        f"# RankStage-L Serving Root Integration: {summary['label']}",
        '',
        f"- Generated at: `{summary['generated_at']}`",
        f"- Split: `{summary['split']}`",
        f"- Serving rows: `{summary['inputs']['serving_candidate_rows']}`",
        f"- Output root: `{summary['output_root']}`",
        f"- Contract pass: `{summary['contract_pass']}`",
        '',
        '## Counts',
        '',
        '```json',
        json.dumps(summary['counts'], indent=2, sort_keys=True),
        '```',
        '',
        '## Deltas vs B800',
        '',
        '| metric | delta | bootstrap 95% CI |',
        '|---|---:|---|',
    ]
    for key in METRIC_KEYS:
        boot = summary.get('bootstrap', {}).get(key, {})
        lines.append(
            f"| {key} | {summary['deltas'].get(key, 0.0):.6f} | "
            f"[{boot.get('ci95_low', 0.0):.6f}, {boot.get('ci95_high', 0.0):.6f}] |"
        )
    lines.extend([
        '',
        '## Surfaces',
        '',
        '| surface | rows | action rerank | action b800 missing | action b800 gate | violations | root |',
        '|---|---:|---:|---:|---:|---:|---|',
    ])
    for surface, row in summary['surface_roots'].items():
        counts = row['counts']
        rerank_actions = sum(
            value
            for key, value in counts.items()
            if key.startswith('action_') and key not in {
                'action_b800_missing_score',
                'action_b800_gate_fallback',
                'action_b800_gate_missing',
            }
        )
        lines.append(
            f"| {surface} | {counts.get('rows', 0)} | "
            f"{rerank_actions} | "
            f"{counts.get('action_b800_missing_score', 0)} | "
            f"{counts.get('action_b800_gate_fallback', 0) + counts.get('action_b800_gate_missing', 0)} | "
            f"{counts.get('violation_rows', 0)} | `{row['root']}` |"
        )
    lines.extend([
        '',
        '## No-Harm',
        '',
        '| cohort | queries | delta hit@20 | delta hit@50 | delta hit@100 | lost hit@20 | lost hit@50 | lost hit@100 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for cohort, row in summary.get('noharm', {}).items():
        lines.append(
            f"| {cohort} | {row['queries']} | {row['delta_hit@20']:.6f} | "
            f"{row['delta_hit@50']:.6f} | {row['delta_hit@100']:.6f} | "
            f"{row['lost_hit@20']} | {row['lost_hit@50']} | {row['lost_hit@100']} |"
        )
    lines.append('')
    return '\n'.join(lines)


def package(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    selected_surfaces = set(args.surface or manifest['surfaces'].keys())
    expected_order: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    expected_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    expected_by_query: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)

    for surface, surface_info in manifest['surfaces'].items():
        if surface not in selected_surfaces:
            continue
        for row in read_jsonl(Path(surface_info['candidate_rows'])):
            query_id = str(row.get('query_id') or '')
            if split_for_query(query_id) != args.split:
                continue
            key = (surface, query_id)
            expected_order[surface].append((query_id, row))
            expected_by_key[key] = row
            expected_by_query[query_id].append((surface, row))

    serving_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    duplicate_rows: list[dict[str, str]] = []
    unmatched_rows: list[dict[str, str]] = []
    input_rows = 0
    for row in read_jsonl(args.serving_candidate_rows):
        input_rows += 1
        query_id = str(row.get('query_id') or '')
        surface = find_surface_for_serving_row(
            row=row,
            selected_surfaces=selected_surfaces,
            expected_by_query=expected_by_query,
        )
        if surface is None:
            unmatched_rows.append({'query_id': query_id})
            continue
        key = (surface, query_id)
        if key in serving_by_key:
            duplicate_rows.append({'surface': surface, 'query_id': query_id})
            continue
        serving_by_key[key] = row

    args.output_root.mkdir(parents=True, exist_ok=True)
    by_surface_counts: dict[str, Counter[str]] = defaultdict(Counter)
    output_paths: dict[str, dict[str, Any]] = {}
    baseline_metric_rows: list[dict[str, Any]] = []
    candidate_metric_rows: list[dict[str, Any]] = []
    violation_counts: Counter[str] = Counter()
    violation_samples: list[dict[str, Any]] = []
    missing_rows: list[dict[str, str]] = []
    extra_keys = sorted(set(serving_by_key) - set(expected_by_key))

    for surface in sorted(selected_surfaces):
        root = args.output_root / surface
        root.mkdir(parents=True, exist_ok=True)
        rows_path = root / 'candidate_rows.jsonl'
        surface_info = manifest['surfaces'][surface]
        base_root = Path(surface_info['root'])
        with rows_path.open('w', encoding='utf-8') as handle:
            for query_id, base_row in expected_order.get(surface, []):
                key = (surface, query_id)
                output_row = serving_by_key.get(key)
                by_surface_counts[surface]['expected_rows'] += 1
                if output_row is None:
                    missing_rows.append({'surface': surface, 'query_id': query_id})
                    by_surface_counts[surface]['missing_rows'] += 1
                    continue
                violations, action, moved_local_docs = audit_pair(
                    base_row=base_row,
                    output_row=output_row,
                    expected_depth=args.expected_depth,
                    local_depth=args.local_depth,
                )
                by_surface_counts[surface]['rows'] += 1
                by_surface_counts[surface][f'action_{action}'] += 1
                if moved_local_docs:
                    by_surface_counts[surface]['rows_with_local_reorder'] += 1
                    by_surface_counts[surface]['moved_local_docs'] += moved_local_docs
                if violations:
                    by_surface_counts[surface]['violation_rows'] += 1
                    for violation in violations:
                        violation_counts[violation] += 1
                    if len(violation_samples) < 20:
                        violation_samples.append({
                            'surface': surface,
                            'query_id': query_id,
                            'violations': violations,
                        })
                handle.write(json.dumps(output_row, ensure_ascii=False, sort_keys=True) + '\n')

                base_metrics = metric_row(
                    surface=surface,
                    source_row=base_row,
                    row_labels=labels(base_row),
                    label='b800_rrf',
                )
                candidate_metrics = metric_row(
                    surface=surface,
                    source_row=base_row,
                    row_labels=labels(output_row),
                    label=args.label,
                    baseline_metrics=base_metrics,
                )
                baseline_metric_rows.append(base_metrics)
                candidate_metric_rows.append(candidate_metrics)

        for name in (
            'documents.jsonl',
            'queries.jsonl',
            'quality_qrels.json',
            'quality_qrels.jsonl',
            'candidate_metadata.jsonl',
        ):
            symlink_or_copy(base_root / name, root / name, mode=args.link_mode)

        surface_summary = {
            'schema_version': 1,
            'kind': 'rankstage_l_serving_candidate_root',
            'label': args.label,
            'split': args.split,
            'surface': surface,
            'base_root': str(base_root),
            'candidate_rows': str(rows_path),
            'rows': by_surface_counts[surface].get('rows', 0),
            'expected_rows': by_surface_counts[surface].get('expected_rows', 0),
            'counts': dict(sorted(by_surface_counts[surface].items())),
        }
        write_json(root / 'm130_candidate_rows_summary.json', surface_summary)
        manifest_path = root / 'manifest.json'
        if manifest_path.exists() or manifest_path.is_symlink():
            manifest_path.unlink()
        write_json(root / 'manifest.json', surface_summary)
        output_paths[surface] = {
            'root': str(root),
            'candidate_rows': str(rows_path),
            'base_root': str(base_root),
            'counts': dict(sorted(by_surface_counts[surface].items())),
        }

    counts = Counter()
    counts['input_serving_rows'] = input_rows
    counts['expected_rows'] = len(expected_by_key)
    counts['matched_rows'] = len(set(serving_by_key) & set(expected_by_key))
    counts['emitted_rows'] = len(candidate_metric_rows)
    counts['missing_rows'] = len(missing_rows)
    counts['extra_rows'] = len(extra_keys)
    counts['duplicate_rows'] = len(duplicate_rows)
    counts['unmatched_rows'] = len(unmatched_rows)
    counts['violation_rows'] = sum(
        counter.get('violation_rows', 0)
        for counter in by_surface_counts.values()
    )
    for surface, counter in by_surface_counts.items():
        for key, value in counter.items():
            if key.startswith('action_'):
                counts[key] += value

    metrics = summarize_metric_rows(candidate_metric_rows)
    baseline_metrics = summarize_metric_rows(baseline_metric_rows)
    summary = {
        'schema_version': 1,
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label,
        'split': args.split,
        'manifest': str(args.manifest),
        'manifest_id': manifest.get('manifest_id'),
        'output_root': str(args.output_root),
        'inputs': {
            'serving_candidate_rows': str(args.serving_candidate_rows),
            'selected_surfaces': sorted(selected_surfaces),
            'expected_depth': args.expected_depth,
            'local_depth': args.local_depth,
            'link_mode': args.link_mode,
        },
        'contract': {
            'name': 'rankstage_l_serving_root_v1',
            'candidate_depth': args.expected_depth,
            'local_rerank_depth': args.local_depth,
            'required': [
                'complete split rows',
                'B800 candidate membership preserved',
                f'original top{args.local_depth} membership preserved',
                f'ranks >{args.local_depth} keep original B800 order',
                'labels stay aligned to doc ids',
            ],
        },
        'counts': {
            **dict(sorted(counts.items())),
            'violations': dict(sorted(violation_counts.items())),
        },
        'contract_pass': (
            not missing_rows
            and not extra_keys
            and not duplicate_rows
            and not unmatched_rows
            and not violation_counts
        ),
        'surface_roots': output_paths,
        'missing_samples': missing_rows[:20],
        'extra_samples': [
            {'surface': surface, 'query_id': query_id}
            for surface, query_id in extra_keys[:20]
        ],
        'duplicate_samples': duplicate_rows[:20],
        'unmatched_samples': unmatched_rows[:20],
        'violation_samples': violation_samples,
        'query_count': len(candidate_metric_rows),
        'baseline_query_count': len(baseline_metric_rows),
        'metrics': metrics,
        'baseline_metrics_on_emitted_queries': baseline_metrics,
        'deltas': {
            key: metrics[key] - baseline_metrics[key]
            for key in METRIC_KEYS
        },
        'bootstrap': paired_bootstrap(
            baseline_metric_rows,
            candidate_metric_rows,
            metrics=METRIC_KEYS,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        ),
        'win_loss_ndcg@20': dict(
            sorted(Counter(str(row.get('win_loss_ndcg@20')) for row in candidate_metric_rows).items())
        ),
        'noharm': noharm_summary(baseline_metric_rows, candidate_metric_rows),
        'paired_by_surface': paired_group_deltas(
            baseline_metric_rows,
            candidate_metric_rows,
            'surface',
        ),
        'paired_by_dataset': paired_group_deltas(
            baseline_metric_rows,
            candidate_metric_rows,
            'dataset',
        ),
        'outputs': {
            'summary': str(args.output_root / f'{args.label}_package_summary.json'),
            'report': str(args.output_root / f'{args.label}_package_report.md'),
            'candidate_per_query': str(args.output_root / f'{args.label}_per_query.csv'),
            'baseline_per_query': str(args.output_root / f'{args.label}_baseline_per_query.csv'),
        },
    }
    return summary, baseline_metric_rows, candidate_metric_rows


def main() -> int:
    args = parse_args()
    if args.expected_depth <= 0 or args.local_depth <= 0:
        raise ValueError('--expected-depth and --local-depth must be positive')
    summary, baseline_metric_rows, candidate_metric_rows = package(args)
    write_json(Path(summary['outputs']['summary']), summary)
    Path(summary['outputs']['report']).write_text(render_report(summary), encoding='utf-8')
    write_csv(Path(summary['outputs']['candidate_per_query']), candidate_metric_rows)
    write_csv(Path(summary['outputs']['baseline_per_query']), baseline_metric_rows)
    if not summary['contract_pass'] and not args.allow_violations:
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        raise RuntimeError('RankStage-L serving root contract failed')
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

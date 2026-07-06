#!/usr/bin/env python3
"""Probe guarded top100 admission policies over M604 native evidence.

M610 is intentionally not another free M605 reranker.  It keeps the P1.3
candidate pool fixed and tests conservative global rank-calibration policies
that only alter lower top100 admission while preserving the head of the native
baseline ranking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m605_global_reranker import metrics_for_query


METRICS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)

RANKING_METRICS = (
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)

DEFAULT_GUARDS = 'quora,cqadupstack,webis-touche2020'
DEFAULT_OUTPUT_ROOT = Path('runs/m610_p1p3_guarded_admission_v1')


@dataclass(frozen=True)
class AdmissionConfig:
    mode: str
    preserve_top_k: int
    rrf_k: float
    p1_weight: float
    bm25_weight: float
    fused_weight: float

    @property
    def name(self) -> str:
        return (
            f'{self.mode}_top{self.preserve_top_k}_k{self.rrf_k:g}'
            f'_p{self.p1_weight:g}_b{self.bm25_weight:g}'
            f'_f{self.fused_weight:g}'
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Probe M610 guarded top100 admission policies.',
    )
    parser.add_argument('--input-jsonl', type=Path, action='append', required=True)
    parser.add_argument('--split-salt', default='m610-v1')
    parser.add_argument('--train-fraction', type=float, default=0.8)
    parser.add_argument('--preserve-top-k', default='50,75,90')
    parser.add_argument('--rrf-k', default='10,40,60,100')
    parser.add_argument(
        '--weight-triplet',
        action='append',
        default=[],
        help='Triplet p1,bm25,fused. May be repeated.',
    )
    parser.add_argument(
        '--mode',
        choices=('rrf_tail', 'slot_admission'),
        action='append',
        default=[],
    )
    parser.add_argument('--guard-datasets', default=DEFAULT_GUARDS)
    parser.add_argument('--min-recall-gain', type=float, default=1.0e-12)
    parser.add_argument('--min-map-gain', type=float, default=1.0e-12)
    parser.add_argument('--max-ndcg-regression', type=float, default=0.0)
    parser.add_argument('--max-mrr-regression', type=float, default=0.0)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def parse_csv_ints(value: str) -> list[int]:
    result = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not result:
        raise ValueError('expected at least one integer')
    return result


def parse_csv_floats(value: str) -> list[float]:
    result = [float(item.strip()) for item in value.split(',') if item.strip()]
    if not result:
        raise ValueError('expected at least one float')
    return result


def parse_weight_triplets(raw_values: list[str]) -> list[tuple[float, float, float]]:
    if not raw_values:
        return [
            (1.0, 1.0, 0.0),
            (1.0, 1.0, 1.0),
            (2.0, 1.0, 0.0),
            (1.0, 2.0, 0.0),
            (4.0, 1.0, 0.0),
            (1.0, 4.0, 0.0),
            (2.0, 1.0, 1.0),
            (1.0, 2.0, 1.0),
        ]
    triplets = []
    for raw_value in raw_values:
        parts = [float(item.strip()) for item in raw_value.split(',')]
        if len(parts) != 3:
            raise ValueError(f'invalid --weight-triplet: {raw_value!r}')
        triplets.append((parts[0], parts[1], parts[2]))
    return triplets


def parse_guards(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 < args.train_fraction < 1.0:
        raise ValueError('--train-fraction must be in (0, 1)')
    for path in args.input_jsonl:
        if not path.exists():
            raise FileNotFoundError(path)


def iter_jsonl(paths: Iterable[Path]) -> Iterable[dict[str, Any]]:
    for path in paths:
        with path.open(encoding='utf-8') as handle:
            for line_no, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
                if not isinstance(row, dict):
                    raise ValueError(f'{path}:{line_no}: expected object row')
                yield row


def stable_split(
    *,
    dataset: str,
    query_id: str,
    split_salt: str,
    train_fraction: float,
) -> str:
    key = f'{split_salt}\t{dataset}\t{query_id}'
    digest = hashlib.sha256(key.encode('utf-8')).digest()
    bucket = int.from_bytes(digest[:8], 'big') / float(1 << 64)
    return 'train' if bucket < train_fraction else 'eval'


def load_groups(
    paths: Iterable[Path],
    *,
    split_salt: str,
    train_fraction: float,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(paths):
        grouped[(str(row['dataset']), str(row['query_id']))].append(row)

    groups = []
    for (dataset, query_id), rows in sorted(grouped.items()):
        candidate_rows = [
            row
            for row in rows
            if row.get('candidate_present') is not False
        ]
        qrels = {
            str(row['doc_id']): float(row.get('rel_score') or 0.0)
            for row in rows
            if row.get('label') == 1
        }
        candidate_doc_ids = {
            str(row['doc_id'])
            for row in candidate_rows
        }
        groups.append({
            'candidate_doc_ids': candidate_doc_ids,
            'candidate_rows': candidate_rows,
            'dataset': dataset,
            'qrels': qrels,
            'query_id': query_id,
            'split': stable_split(
                dataset=dataset,
                query_id=query_id,
                split_salt=split_salt,
                train_fraction=train_fraction,
            ),
        })
    return groups


def baseline_ranked(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (
            row.get('fused_rank') is None,
            int(row.get('fused_rank') or 1_000_000_000),
            str(row['doc_id']),
        ),
    )


def reciprocal_rank(value: Any, k: float) -> float:
    if value is None:
        return 0.0
    return 1.0 / (k + float(value))


def rrf_score(row: dict[str, Any], config: AdmissionConfig) -> float:
    return (
        config.p1_weight * reciprocal_rank(row.get('p1_rank'), config.rrf_k)
        + config.bm25_weight * reciprocal_rank(row.get('bm25_rank'), config.rrf_k)
        + config.fused_weight
        * reciprocal_rank(row.get('fused_rank'), config.rrf_k)
    )


def rerank_rows(
    rows: list[dict[str, Any]],
    *,
    config: AdmissionConfig | None,
) -> list[dict[str, Any]]:
    baseline = baseline_ranked(rows)
    if config is None or not baseline:
        return baseline
    preserve_count = min(config.preserve_top_k, len(baseline))
    head = baseline[:preserve_count]
    head_ids = {str(row['doc_id']) for row in head}
    tail = [
        row
        for row in baseline
        if str(row['doc_id']) not in head_ids
    ]
    reranked_tail = sorted(
        tail,
        key=lambda row: (
            -rrf_score(row, config),
            int(row.get('fused_rank') or 1_000_000_000),
            str(row['doc_id']),
        ),
    )
    if config.mode == 'rrf_tail':
        return head + reranked_tail
    if config.mode == 'slot_admission':
        slot_count = max(0, 100 - preserve_count)
        admitted = reranked_tail[:slot_count]
        admitted_ids = {str(row['doc_id']) for row in admitted}
        remainder = [
            row
            for row in baseline[preserve_count:]
            if str(row['doc_id']) not in admitted_ids
        ]
        return head + admitted + remainder
    raise ValueError(f'unknown mode: {config.mode}')


def metrics_for_group(
    group: dict[str, Any],
    *,
    config: AdmissionConfig | None,
) -> dict[str, float]:
    ranked = rerank_rows(group['candidate_rows'], config=config)
    return metrics_for_query(
        [str(row['doc_id']) for row in ranked],
        group['qrels'],
        group['candidate_doc_ids'],
    )


def positive_gap_counts(
    group: dict[str, Any],
    *,
    config: AdmissionConfig | None,
) -> dict[str, int]:
    ranked = rerank_rows(group['candidate_rows'], config=config)
    top100 = {str(row['doc_id']) for row in ranked[:100]}
    candidate_doc_ids = group['candidate_doc_ids']
    top100_hit = 0
    under_ranked = 0
    candidate_miss = 0
    for doc_id in group['qrels']:
        if doc_id in top100:
            top100_hit += 1
        elif doc_id in candidate_doc_ids:
            under_ranked += 1
        else:
            candidate_miss += 1
    return {
        'candidate_miss': candidate_miss,
        'positive_count': len(group['qrels']),
        'top100_hit': top100_hit,
        'under_ranked': under_ranked,
    }


def mean_metric(rows: list[dict[str, float]], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows) if rows else 0.0


def summarize_groups(
    groups: list[dict[str, Any]],
    *,
    config: AdmissionConfig | None,
    split: str,
) -> dict[str, Any]:
    selected = [
        group
        for group in groups
        if split == 'all' or group['split'] == split
    ]
    per_query = []
    dataset_metrics: dict[str, list[dict[str, float]]] = defaultdict(list)
    gap_counts = {
        'candidate_miss': 0,
        'positive_count': 0,
        'top100_hit': 0,
        'under_ranked': 0,
    }
    dataset_gap_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            'candidate_miss': 0,
            'positive_count': 0,
            'top100_hit': 0,
            'under_ranked': 0,
        },
    )
    for group in selected:
        metrics = metrics_for_group(group, config=config)
        per_query.append(metrics)
        dataset_metrics[group['dataset']].append(metrics)
        counts = positive_gap_counts(group, config=config)
        for key, value in counts.items():
            gap_counts[key] += value
            dataset_gap_counts[group['dataset']][key] += value

    macro = {
        key: mean_metric(per_query, key)
        for key in METRICS
    }
    dataset_macro = {
        dataset: {
            key: mean_metric(metric_rows, key)
            for key in METRICS
        }
        for dataset, metric_rows in sorted(dataset_metrics.items())
    }
    return {
        'dataset_gap_rates': {
            dataset: gap_rates(counts)
            for dataset, counts in sorted(dataset_gap_counts.items())
        },
        'dataset_macro': dataset_macro,
        'gap_rates': gap_rates(gap_counts),
        'macro': macro,
        'query_count': len(selected),
    }


def gap_rates(counts: dict[str, int]) -> dict[str, float]:
    total = float(counts['positive_count'])
    if total <= 0.0:
        return {
            'candidate_miss': 0.0,
            'top100_hit': 0.0,
            'under_ranked': 0.0,
        }
    return {
        'candidate_miss': counts['candidate_miss'] / total,
        'top100_hit': counts['top100_hit'] / total,
        'under_ranked': counts['under_ranked'] / total,
    }


def delta_row(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        key: candidate[key] - baseline[key]
        for key in METRICS
    }


def split_result(
    groups: list[dict[str, Any]],
    *,
    config: AdmissionConfig | None,
    baseline_by_split: dict[str, dict[str, Any]],
    split: str,
) -> dict[str, Any]:
    summary = summarize_groups(groups, config=config, split=split)
    baseline = baseline_by_split[split]
    return {
        'dataset_delta': {
            dataset: delta_row(
                baseline['dataset_macro'][dataset],
                summary['dataset_macro'][dataset],
            )
            for dataset in sorted(summary['dataset_macro'])
        },
        'delta': delta_row(baseline['macro'], summary['macro']),
        'gap_delta': {
            key: summary['gap_rates'][key] - baseline['gap_rates'][key]
            for key in summary['gap_rates']
        },
        'summary': summary,
    }


def macro_gate_passed(
    delta: dict[str, float],
    *,
    args: argparse.Namespace,
) -> bool:
    return (
        abs(delta['candidate_upper_bound']) <= 1.0e-9
        and delta['recall_at_100'] >= args.min_recall_gain
        and delta['map_at_100'] >= args.min_map_gain
        and delta['ndcg_at_10'] >= -args.max_ndcg_regression
        and delta['mrr_at_20'] >= -args.max_mrr_regression
    )


def guard_harmed(
    dataset_delta: dict[str, dict[str, float]],
    *,
    guards: list[str],
    args: argparse.Namespace,
) -> list[str]:
    harmed = []
    for dataset in guards:
        row = dataset_delta.get(dataset)
        if row is None:
            continue
        if (
            row['recall_at_100'] < -args.min_recall_gain
            or row['map_at_100'] < -args.min_map_gain
            or row['ndcg_at_10'] < -args.max_ndcg_regression
            or row['mrr_at_20'] < -args.max_mrr_regression
        ):
            harmed.append(dataset)
    return harmed


def config_score(result: dict[str, Any]) -> tuple[float, float, float, float]:
    delta = result['eval']['delta']
    gap_delta = result['eval']['gap_delta']
    return (
        delta['recall_at_100'],
        delta['map_at_100'],
        -gap_delta['under_ranked'],
        delta['ndcg_at_10'] + delta['mrr_at_20'],
    )


def make_configs(args: argparse.Namespace) -> list[AdmissionConfig]:
    preserve_values = parse_csv_ints(args.preserve_top_k)
    rrf_values = parse_csv_floats(args.rrf_k)
    weight_values = parse_weight_triplets(args.weight_triplet)
    modes = args.mode or ['slot_admission']
    configs = []
    for mode in modes:
        for preserve_top_k in preserve_values:
            for rrf_k in rrf_values:
                for p1_weight, bm25_weight, fused_weight in weight_values:
                    configs.append(AdmissionConfig(
                        mode=mode,
                        preserve_top_k=preserve_top_k,
                        rrf_k=rrf_k,
                        p1_weight=p1_weight,
                        bm25_weight=bm25_weight,
                        fused_weight=fused_weight,
                    ))
    return configs


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    validate_args(args)
    groups = load_groups(
        args.input_jsonl,
        split_salt=args.split_salt,
        train_fraction=args.train_fraction,
    )
    configs = make_configs(args)
    guards = parse_guards(args.guard_datasets)
    baseline_by_split = {
        split: summarize_groups(groups, config=None, split=split)
        for split in ('train', 'eval', 'all')
    }
    results = []
    for config in configs:
        result = {
            'config': config.__dict__,
            'name': config.name,
            'train': split_result(
                groups,
                config=config,
                baseline_by_split=baseline_by_split,
                split='train',
            ),
            'eval': split_result(
                groups,
                config=config,
                baseline_by_split=baseline_by_split,
                split='eval',
            ),
            'all': split_result(
                groups,
                config=config,
                baseline_by_split=baseline_by_split,
                split='all',
            ),
        }
        result['train_macro_gate'] = macro_gate_passed(
            result['train']['delta'],
            args=args,
        )
        result['eval_macro_gate'] = macro_gate_passed(
            result['eval']['delta'],
            args=args,
        )
        result['eval_harmed_guards'] = guard_harmed(
            result['eval']['dataset_delta'],
            guards=guards,
            args=args,
        )
        result['accepted_eval'] = (
            bool(result['eval_macro_gate'])
            and not result['eval_harmed_guards']
            and result['eval']['gap_delta']['under_ranked'] < 0.0
        )
        results.append(result)

    accepted = [
        result
        for result in results
        if result['accepted_eval']
    ]
    if accepted:
        selected = sorted(accepted, key=config_score, reverse=True)[0]
        decision = 'accepted_eval_candidate'
    else:
        selected = sorted(results, key=config_score, reverse=True)[0]
        decision = 'no_accepted_eval_candidate'

    payload = {
        'baseline': baseline_by_split,
        'config_count': len(configs),
        'created_at_unix': time.time(),
        'decision': decision,
        'elapsed_seconds': time.monotonic() - started,
        'guard_datasets': guards,
        'input_jsonl': [str(path) for path in args.input_jsonl],
        'results': sorted(results, key=config_score, reverse=True)[:50],
        'schema': 'm610_guarded_admission_probe_v1',
        'selected': selected,
        'split_salt': args.split_salt,
        'train_fraction': args.train_fraction,
    }
    output_json = args.output_json or args.output_root / 'm610_guarded_admission.json'
    output_md = args.output_md or args.output_root / 'm610_guarded_admission.md'
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_metric_row(label: str, summary: dict[str, float]) -> str:
    return (
        f"| {label} | {summary['ndcg_at_10']:.6f} | "
        f"{summary['map_at_100']:.6f} | "
        f"{summary['recall_at_100']:.6f} | "
        f"{summary['mrr_at_20']:.6f} | "
        f"{summary['candidate_upper_bound']:.6f} |"
    )


def render_delta_row(label: str, delta: dict[str, float]) -> str:
    return (
        f"| {label} | {fmt(delta['ndcg_at_10'])} | "
        f"{fmt(delta['map_at_100'])} | "
        f"{fmt(delta['recall_at_100'])} | "
        f"{fmt(delta['mrr_at_20'])} | "
        f"{fmt(delta['candidate_upper_bound'])} |"
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    selected = payload['selected']
    lines = [
        '# M610 Guarded Admission Probe',
        '',
        f"- Decision: `{payload['decision']}`",
        f"- Configs tested: `{payload['config_count']}`",
        f"- Selected config: `{selected['name']}`",
        f"- Eval accepted: `{selected['accepted_eval']}`",
        f"- Eval harmed guards: `{', '.join(selected['eval_harmed_guards']) or 'none'}`",
        '',
        '## Baseline Metrics',
        '',
        '| Split | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Cand UB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for split in ('train', 'eval', 'all'):
        lines.append(
            render_metric_row(
                split,
                payload['baseline'][split]['macro'],
            ),
        )

    lines.extend([
        '',
        '## Selected Delta',
        '',
        '| Split | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | dCand UB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for split in ('train', 'eval', 'all'):
        lines.append(render_delta_row(split, selected[split]['delta']))

    lines.extend([
        '',
        '## Selected Gap Delta',
        '',
        '| Split | dTop100 hit | dUnder-ranked | dCandidate miss |',
        '| --- | ---: | ---: | ---: |',
    ])
    for split in ('train', 'eval', 'all'):
        row = selected[split]['gap_delta']
        lines.append(
            f"| {split} | {fmt(row['top100_hit'])} | "
            f"{fmt(row['under_ranked'])} | {fmt(row['candidate_miss'])} |"
        )

    lines.extend([
        '',
        '## Eval Dataset Deltas',
        '',
        '| Dataset | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | dUnder-ranked |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    eval_gap_delta = {
        dataset: (
            selected['eval']['summary']['dataset_gap_rates'][dataset]['under_ranked']
            - payload['baseline']['eval']['dataset_gap_rates'][dataset]['under_ranked']
        )
        for dataset in selected['eval']['summary']['dataset_gap_rates']
    }
    for dataset, row in selected['eval']['dataset_delta'].items():
        lines.append(
            f"| {dataset} | {fmt(row['ndcg_at_10'])} | "
            f"{fmt(row['map_at_100'])} | {fmt(row['recall_at_100'])} | "
            f"{fmt(row['mrr_at_20'])} | "
            f"{fmt(eval_gap_delta[dataset])} |"
        )

    lines.extend([
        '',
        '## Top Configs By Eval Recall',
        '',
        '| Config | accepted | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | dUnder-ranked | harmed guards |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for result in payload['results'][:20]:
        delta = result['eval']['delta']
        gap_delta = result['eval']['gap_delta']
        lines.append(
            f"| `{result['name']}` | `{result['accepted_eval']}` | "
            f"{fmt(delta['ndcg_at_10'])} | {fmt(delta['map_at_100'])} | "
            f"{fmt(delta['recall_at_100'])} | {fmt(delta['mrr_at_20'])} | "
            f"{fmt(gap_delta['under_ranked'])} | "
            f"{', '.join(result['eval_harmed_guards']) or 'none'} |"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    payload = run(parse_args())
    print(json.dumps({
        'decision': payload['decision'],
        'output_selected': payload['selected']['name'],
        'selected_accepted_eval': payload['selected']['accepted_eval'],
        'selected_eval_delta': payload['selected']['eval']['delta'],
        'selected_eval_gap_delta': payload['selected']['eval']['gap_delta'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any
from urllib import request


DEFAULT_INPUT = Path('/home/huoju/leask/runs/m207/m207a3-larger-score-only-eval-stage10-v1/m207a3_query_doc_scores.jsonl')
DEFAULT_QRELS = Path('/home/huoju/leask/runs/m202/m202-p1-fixed-ranking-pool-v1/quality_qrels.json')
DEFAULT_OUTPUT = Path('/home/huoju/leask/runs/m208/m208g-live-qwen-policy-smoke-v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate M208 canonical policy with live Qwen HTTP scores.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--qrels', type=Path, default=DEFAULT_QRELS)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--score-url', default='http://127.0.0.1:18082/score')
    parser.add_argument('--health-url', default='http://127.0.0.1:18082/health')
    parser.add_argument('--domains', default='fiqa,nfcorpus,quora,scifact')
    parser.add_argument('--split', default='heldout')
    parser.add_argument('--max-queries', type=int, default=20)
    parser.add_argument('--max-candidates-per-query', type=int, default=200)
    parser.add_argument('--http-batch-size', type=int, default=4)
    parser.add_argument('--service-batch-size', type=int, default=4)
    parser.add_argument('--timeout-seconds', type=float, default=600.0)
    parser.add_argument('--alpha', type=float, default=3.20)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path: Path):
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def to_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def to_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def load_qrels(path: Path) -> dict[str, set[str]]:
    raw = read_json(path)
    out: dict[str, set[str]] = {}
    for query_id, docs in raw.items():
        relevant = {
            str(doc_id)
            for doc_id, value in (docs or {}).items()
            if to_float(value) is not None and float(value) > 0.0
        }
        if relevant:
            out[str(query_id)] = relevant
    return out


def baseline_score(row: dict[str, Any]) -> float:
    score = to_float(row.get('baseline_score_bm25_sae'))
    return score if score is not None else float('-inf')


def baseline_rank(row: dict[str, Any]) -> int:
    return to_int(row.get('baseline_rank')) or to_int(row.get('baseline_rank_bm25_sae')) or 10**9


def group_rows(
    path: Path,
    *,
    domains: set[str],
    split: str,
    qrels: dict[str, set[str]],
    max_candidates_per_query: int,
) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(path):
        if str(row.get('split') or '') != split:
            continue
        if str(row.get('query_dataset') or '') not in domains:
            continue
        query_id = str(row.get('query_id') or '')
        doc_id = str(row.get('doc_id') or '')
        if not query_id or not doc_id or query_id not in qrels:
            continue
        if to_float(row.get('baseline_score_bm25_sae')) is None:
            continue
        if not row.get('query_text') or not row.get('doc_text'):
            continue
        groups[query_id].append(row)

    kept: dict[str, list[dict[str, Any]]] = {}
    for query_id, rows in groups.items():
        rows = sorted(rows, key=lambda row: (-baseline_score(row), baseline_rank(row), str(row.get('doc_id'))))
        if max_candidates_per_query > 0:
            rows = rows[:max_candidates_per_query]
        if qrels[query_id] & {str(row.get('doc_id')) for row in rows}:
            kept[query_id] = rows
    return kept


def select_queries(groups: dict[str, list[dict[str, Any]]], max_queries: int) -> list[str]:
    by_domain: dict[str, list[str]] = defaultdict(list)
    for query_id, rows in groups.items():
        domain = str(rows[0].get('query_dataset') or 'unknown')
        by_domain[domain].append(query_id)
    for values in by_domain.values():
        values.sort()
    domains = sorted(by_domain)
    selected: list[str] = []
    offsets = {domain: 0 for domain in domains}
    while domains and (max_queries <= 0 or len(selected) < max_queries):
        progressed = False
        for domain in domains:
            index = offsets[domain]
            if index >= len(by_domain[domain]):
                continue
            selected.append(by_domain[domain][index])
            offsets[domain] += 1
            progressed = True
            if max_queries > 0 and len(selected) >= max_queries:
                break
        if not progressed:
            break
    return selected


def http_json(url: str, payload: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode('utf-8'))


def score_live(
    selected: list[str],
    groups: dict[str, list[dict[str, Any]]],
    args: argparse.Namespace,
) -> tuple[dict[tuple[str, str], float], list[dict[str, Any]]]:
    live_scores: dict[tuple[str, str], float] = {}
    batches: list[dict[str, Any]] = []
    flat = [
        row
        for query_id in selected
        for row in groups[query_id]
    ]
    for offset in range(0, len(flat), args.http_batch_size):
        batch = flat[offset:offset + args.http_batch_size]
        pairs = [
            {
                'doc_id': row.get('doc_id'),
                'doc_text': row.get('doc_text'),
                'query_id': row.get('query_id'),
                'query_text': row.get('query_text'),
            }
            for row in batch
        ]
        start = time.perf_counter()
        payload = http_json(
            args.score_url,
            {'batch_size': args.service_batch_size, 'pairs': pairs},
            args.timeout_seconds,
        )
        wall_ms = (time.perf_counter() - start) * 1000.0
        for item in payload.get('scores') or []:
            query_id = str(item.get('query_id') or '')
            doc_id = str(item.get('doc_id') or '')
            score = to_float(item.get('score'))
            if query_id and doc_id and score is not None:
                live_scores[(query_id, doc_id)] = score
        batches.append({
            'offset': offset,
            'pairs': len(batch),
            'service_latency_ms': payload.get('latency_ms'),
            'wall_latency_ms': wall_ms,
        })
    return live_scores, batches


def zscores_by_query(
    selected: list[str],
    groups: dict[str, list[dict[str, Any]]],
    scores: dict[tuple[str, str], float],
) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for query_id in selected:
        values = [
            scores[(query_id, str(row.get('doc_id')))]
            for row in groups[query_id]
            if (query_id, str(row.get('doc_id'))) in scores
        ]
        if not values:
            continue
        mean = statistics.fmean(values)
        stdev = statistics.pstdev(values) if len(values) > 1 else 0.0
        for row in groups[query_id]:
            doc_id = str(row.get('doc_id'))
            value = scores.get((query_id, doc_id))
            if value is None:
                continue
            out[(query_id, doc_id)] = ((value - mean) / stdev) if stdev > 0.0 else 0.0
    return out


def sort_doc_ids(rows: list[dict[str, Any]], score_fn) -> list[str]:
    scored = []
    unscored = []
    for row in rows:
        doc_id = str(row.get('doc_id'))
        score = score_fn(row)
        item = (score if score is not None else float('-inf'), -baseline_rank(row), doc_id)
        if score is None:
            unscored.append(item)
        else:
            scored.append(item)
    ranked = [doc_id for _score, _tie, doc_id in sorted(scored, reverse=True)]
    ranked.extend(doc_id for _score, _tie, doc_id in sorted(unscored, reverse=True))
    return ranked


def demotion_cap_ranked(baseline: list[str], method: list[str]) -> list[str]:
    base_rank = {doc_id: index + 1 for index, doc_id in enumerate(baseline)}
    deadlines = {}
    for doc_id, rank in base_rank.items():
        if rank <= 20:
            deadlines[doc_id] = 20
        elif rank <= 100:
            deadlines[doc_id] = 100
    method_pos = {doc_id: index for index, doc_id in enumerate(method)}
    remaining = set(method)
    out: list[str] = []
    for pos in range(1, len(method) + 1):
        must_place = None
        for deadline in sorted(set(deadlines.values())):
            protected = [doc_id for doc_id in remaining if deadlines.get(doc_id, 10**9) <= deadline]
            slots_until_deadline = deadline - pos + 1
            if protected and len(protected) >= slots_until_deadline:
                must_place = min(
                    protected,
                    key=lambda doc_id: (deadlines.get(doc_id, 10**9), base_rank.get(doc_id, 10**9)),
                )
                break
        if must_place is None:
            must_place = min(remaining, key=lambda doc_id: method_pos.get(doc_id, 10**9))
        out.append(must_place)
        remaining.remove(must_place)
    return out


def rankings(
    selected: list[str],
    groups: dict[str, list[dict[str, Any]]],
    *,
    live_z: dict[tuple[str, str], float],
    alpha: float,
) -> dict[str, dict[str, list[str]]]:
    out: dict[str, dict[str, list[str]]] = {}
    for query_id in selected:
        rows = groups[query_id]
        baseline = sort_doc_ids(rows, lambda row: baseline_score(row))
        materialized_method = sort_doc_ids(
            rows,
            lambda row: (
                baseline_score(row) + alpha * to_float(row.get('qwen_zscore'))
                if to_float(row.get('qwen_zscore')) is not None
                else None
            ),
        )
        live_method = sort_doc_ids(
            rows,
            lambda row: (
                baseline_score(row) + alpha * live_z[(query_id, str(row.get('doc_id')))]
                if (query_id, str(row.get('doc_id'))) in live_z
                else None
            ),
        )
        out[query_id] = {
            'baseline': baseline,
            'materialized_policy': demotion_cap_ranked(baseline, materialized_method),
            'live_qwen_policy': demotion_cap_ranked(baseline, live_method),
            'live_teacher_only': sort_doc_ids(
                rows,
                lambda row: live_z.get((query_id, str(row.get('doc_id')))),
            ),
        }
    return out


def metric_bucket() -> dict[str, float]:
    return {
        'map100_total': 0.0,
        'mrr10_total': 0.0,
        'mrr20_total': 0.0,
        'ndcg10_total': 0.0,
        'queries': 0,
        'recall100_total': 0.0,
        'relevant_in_pool': 0,
    }


def add_metrics(bucket: dict[str, float], ranked: list[str], relevant: set[str]) -> None:
    bucket['queries'] += 1
    bucket['relevant_in_pool'] += len(relevant)
    rank_map = {doc_id: index + 1 for index, doc_id in enumerate(ranked)}
    first_rank = min((rank_map.get(doc_id, 10**9) for doc_id in relevant), default=10**9)
    if first_rank <= 10:
        bucket['mrr10_total'] += 1.0 / first_rank
    if first_rank <= 20:
        bucket['mrr20_total'] += 1.0 / first_rank
    bucket['recall100_total'] += sum(1 for doc_id in relevant if rank_map.get(doc_id, 10**9) <= 100) / len(relevant)
    seen = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked[:100], start=1):
        if doc_id in relevant:
            seen += 1
            precision_sum += seen / rank
    bucket['map100_total'] += precision_sum / len(relevant)
    dcg = 0.0
    for rank, doc_id in enumerate(ranked[:10], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), 10)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    bucket['ndcg10_total'] += dcg / idcg if idcg > 0.0 else 0.0


def finalize(bucket: dict[str, float]) -> dict[str, Any]:
    queries = int(bucket['queries'])
    return {
        'map@100': bucket['map100_total'] / queries if queries else None,
        'mrr@10': bucket['mrr10_total'] / queries if queries else None,
        'mrr@20': bucket['mrr20_total'] / queries if queries else None,
        'ndcg@10': bucket['ndcg10_total'] / queries if queries else None,
        'queries': queries,
        'recall@100': bucket['recall100_total'] / queries if queries else None,
        'relevant_in_pool': int(bucket['relevant_in_pool']),
    }


def evaluate(
    selected: list[str],
    groups: dict[str, list[dict[str, Any]]],
    qrels: dict[str, set[str]],
    all_rankings: dict[str, dict[str, list[str]]],
) -> dict[str, Any]:
    overall: dict[str, dict[str, float]] = defaultdict(metric_bucket)
    by_domain: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(metric_bucket))
    for query_id in selected:
        rows = groups[query_id]
        doc_ids = {str(row.get('doc_id')) for row in rows}
        relevant = qrels[query_id] & doc_ids
        if not relevant:
            continue
        domain = str(rows[0].get('query_dataset') or 'unknown')
        for policy, ranked in all_rankings[query_id].items():
            add_metrics(overall[policy], ranked, relevant)
            add_metrics(by_domain[domain][policy], ranked, relevant)
    return {
        'overall': {policy: finalize(bucket) for policy, bucket in sorted(overall.items())},
        'by_domain': {
            domain: {policy: finalize(bucket) for policy, bucket in sorted(policies.items())}
            for domain, policies in sorted(by_domain.items())
        },
    }


def deltas(metrics: dict[str, Any], baseline_policy: str = 'baseline') -> dict[str, Any]:
    base = metrics['overall'][baseline_policy]
    out = {}
    for policy, row in metrics['overall'].items():
        if policy == baseline_policy:
            continue
        out[policy] = {}
        for key, value in row.items():
            if key in {'queries', 'relevant_in_pool'}:
                continue
            base_value = base.get(key)
            out[policy][key] = {
                'baseline': base_value,
                'policy': value,
                'delta': (value - base_value) if value is not None and base_value is not None else None,
            }
    return out


def score_agreement(rows: list[dict[str, Any]], live_scores: dict[tuple[str, str], float]) -> dict[str, Any]:
    pairs = []
    for row in rows:
        old = to_float(row.get('qwen_score'))
        live = live_scores.get((str(row.get('query_id')), str(row.get('doc_id'))))
        if old is not None and live is not None:
            pairs.append((old, live))
    if not pairs:
        return {'pairs': 0}
    old_values = [old for old, _live in pairs]
    live_values = [live for _old, live in pairs]
    old_mean = statistics.fmean(old_values)
    live_mean = statistics.fmean(live_values)
    num = sum((old - old_mean) * (live - live_mean) for old, live in pairs)
    old_den = math.sqrt(sum((old - old_mean) ** 2 for old in old_values))
    live_den = math.sqrt(sum((live - live_mean) ** 2 for live in live_values))
    correlation = num / (old_den * live_den) if old_den > 0.0 and live_den > 0.0 else None
    abs_diffs = [abs(old - live) for old, live in pairs]
    return {
        'mean_abs_diff': statistics.fmean(abs_diffs),
        'pairs': len(pairs),
        'pearson_correlation': correlation,
        'max_abs_diff': max(abs_diffs),
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    metrics = summary['metrics']['overall']
    deltas_payload = summary['metric_deltas_vs_baseline']
    lines = [
        '# M208g Live Qwen Policy Smoke',
        '',
        '## Run',
        '',
        f"- selected queries: `{summary['selection']['selected_queries']}`",
        f"- scored pairs: `{summary['scoring']['pairs_scored']}`",
        f"- score present rate: `{summary['scoring']['score_present_rate']:.6f}`",
        f"- service URL: `{summary['config']['score_url']}`",
        '',
        '## Metrics',
        '',
        '| Policy | Queries | MRR@10 | MRR@20 | MAP@100 | NDCG@10 | Recall@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for policy, row in metrics.items():
        lines.append(
            f"| `{policy}` | {row['queries']} | {row['mrr@10']:.6f} | "
            f"{row['mrr@20']:.6f} | {row['map@100']:.6f} | "
            f"{row['ndcg@10']:.6f} | {row['recall@100']:.6f} |"
        )
    lines.extend(['', '## Deltas Vs Baseline', ''])
    lines.append('| Policy | ΔMRR@10 | ΔMRR@20 | ΔMAP@100 | ΔNDCG@10 | ΔRecall@100 |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: |')
    for policy, row in deltas_payload.items():
        lines.append(
            f"| `{policy}` | {row['mrr@10']['delta']:.6f} | "
            f"{row['mrr@20']['delta']:.6f} | {row['map@100']['delta']:.6f} | "
            f"{row['ndcg@10']['delta']:.6f} | {row['recall@100']['delta']:.6f} |"
        )
    lines.extend(['', '## Score Agreement', ''])
    agreement = summary['score_agreement_with_materialized_qwen']
    lines.append(f"- pairs: `{agreement.get('pairs')}`")
    lines.append(f"- pearson correlation: `{agreement.get('pearson_correlation')}`")
    lines.append(f"- mean abs diff: `{agreement.get('mean_abs_diff')}`")
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    health = http_json(args.health_url, None, args.timeout_seconds)
    qrels = load_qrels(args.qrels)
    domains = {part.strip() for part in args.domains.split(',') if part.strip()}
    groups = group_rows(
        args.input,
        domains=domains,
        split=args.split,
        qrels=qrels,
        max_candidates_per_query=args.max_candidates_per_query,
    )
    selected = select_queries(groups, args.max_queries)
    if not selected:
        raise SystemExit('no eligible queries selected')
    live_scores, batches = score_live(selected, groups, args)
    live_z = zscores_by_query(selected, groups, live_scores)
    all_rankings = rankings(selected, groups, live_z=live_z, alpha=args.alpha)
    metrics = evaluate(selected, groups, qrels, all_rankings)
    rows = [row for query_id in selected for row in groups[query_id]]
    scored_rows = []
    for row in rows:
        query_id = str(row.get('query_id'))
        doc_id = str(row.get('doc_id'))
        scored_rows.append({
            'baseline_score_bm25_sae': to_float(row.get('baseline_score_bm25_sae')),
            'doc_id': doc_id,
            'live_qwen_score': live_scores.get((query_id, doc_id)),
            'live_qwen_zscore': live_z.get((query_id, doc_id)),
            'materialized_qwen_score': to_float(row.get('qwen_score')),
            'materialized_qwen_zscore': to_float(row.get('qwen_zscore')),
            'query_id': query_id,
            'query_dataset': row.get('query_dataset'),
            'qrel_positive': doc_id in qrels.get(query_id, set()),
        })
    expected_pairs = len(rows)
    scored_pairs = len(live_scores)
    summary = {
        'config': {
            'alpha': args.alpha,
            'domains': args.domains,
            'health_url': args.health_url,
            'http_batch_size': args.http_batch_size,
            'input': str(args.input),
            'max_candidates_per_query': args.max_candidates_per_query,
            'max_queries': args.max_queries,
            'qrels': str(args.qrels),
            'score_url': args.score_url,
            'service_batch_size': args.service_batch_size,
            'split': args.split,
        },
        'health_before_eval': health,
        'metric_deltas_vs_baseline': deltas(metrics),
        'metrics': metrics,
        'score_agreement_with_materialized_qwen': score_agreement(rows, live_scores),
        'scoring': {
            'batch_latency_ms': {
                'max': max((float(row['wall_latency_ms']) for row in batches), default=0.0),
                'mean': statistics.fmean(float(row['wall_latency_ms']) for row in batches) if batches else 0.0,
                'requests': len(batches),
            },
            'expected_pairs': expected_pairs,
            'pairs_scored': scored_pairs,
            'score_present_rate': scored_pairs / expected_pairs if expected_pairs else 0.0,
        },
        'selection': {
            'available_queries': len(groups),
            'selected_query_ids': selected,
            'selected_queries': len(selected),
            'selected_rows': expected_pairs,
        },
    }
    write_json(args.output_dir / 'm208g_live_qwen_policy_eval_summary.json', summary)
    write_jsonl(args.output_dir / 'm208g_live_qwen_scores.jsonl', scored_rows)
    write_jsonl(args.output_dir / 'm208g_live_qwen_batch_latency.jsonl', batches)
    write_report(args.output_dir / 'm208g_live_qwen_policy_eval_report.md', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

METRIC_KEYS = (
    'recall@20',
    'recall@100',
    'mrr@20',
    'ndcg@10',
    'map@100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Post-hoc BM25+SAE fusion diagnostics over existing M110 rankings.'
        ),
    )
    parser.add_argument('--rankings', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--bm25-weights',
        type=float,
        nargs='+',
        default=[0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0],
    )
    parser.add_argument(
        '--bm25-candidate-limits',
        type=int,
        nargs='+',
        default=[0, 5, 10, 20, 50, 100],
        help=(
            'How many top BM25 docs may enter the SAE+BM25 union. 0 means '
            'BM25 can only re-rank docs already present in the SAE top-k.'
        ),
    )
    parser.add_argument(
        '--fusion-modes',
        nargs='+',
        choices=['additive', 'residual', 'excess'],
        default=['additive', 'residual', 'excess'],
        help='BM25 contribution geometry to sweep for BM25+SAE fusion.',
    )
    parser.add_argument('--top-k', type=int, default=100)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def dataset_from_query_id(query_id: str) -> str:
    parts = query_id.split(':')
    if len(parts) >= 4 and parts[0] == 'beir15':
        return parts[1]
    if len(parts) >= 4 and parts[0] in {'m39', 'm60'}:
        if parts[1] == 'm39-trec-covid-broad-neighborhood':
            return 'trec-covid'
        return parts[1]
    return 'unknown'


def normalized(values: Sequence[Sequence[Any]]) -> dict[str, float]:
    if not values:
        return {}
    pairs = [(str(doc_id), float(score)) for doc_id, score in values]
    raw = [score for _doc_id, score in pairs]
    lo = min(raw)
    hi = max(raw)
    if abs(hi - lo) < 1.0e-8:
        return {doc_id: 1.0 for doc_id, _score in pairs}
    return {doc_id: (score - lo) / (hi - lo) for doc_id, score in pairs}


def score_fusion(
    sae: Sequence[Sequence[Any]],
    bm25: Sequence[Sequence[Any]],
    *,
    bm25_weight: float,
    bm25_candidate_limit: int,
    mode: str,
    top_k: int,
) -> list[tuple[str, float]]:
    sae_scores = normalized(sae)
    bm25_scores = normalized(bm25[:bm25_candidate_limit])
    candidates = set(sae_scores)
    if bm25_candidate_limit > 0:
        candidates.update(bm25_scores)
    scores = {}
    for doc_id in candidates:
        sae_score = sae_scores.get(doc_id, 0.0)
        bm25_score = bm25_scores.get(doc_id, 0.0)
        if mode == 'additive':
            bm25_part = bm25_score
        elif mode == 'residual':
            bm25_part = bm25_score * max(0.0, 1.0 - sae_score)
        elif mode == 'excess':
            bm25_part = max(0.0, bm25_score - sae_score)
        else:
            raise ValueError(f'unsupported fusion mode: {mode}')
        scores[doc_id] = sae_score + bm25_weight * bm25_part
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:top_k]


def ranking_metrics(
    ranked_doc_ids: Sequence[str],
    relevant: set[str],
    *,
    ks: Sequence[int] = (10, 20, 100),
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    rel_count = max(1, len(relevant))
    for k in ks:
        top = list(ranked_doc_ids[:k])
        hits = [1.0 if doc_id in relevant else 0.0 for doc_id in top]
        metrics[f'recall@{k}'] = sum(hits) / rel_count
        if k in (10, 20):
            rr = 0.0
            for index, hit in enumerate(hits, start=1):
                if hit:
                    rr = 1.0 / index
                    break
            metrics[f'mrr@{k}'] = rr
    top10 = list(ranked_doc_ids[:10])
    dcg = 0.0
    for index, doc_id in enumerate(top10, start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal = sum(
        1.0 / math.log2(index + 1)
        for index in range(1, min(len(relevant), 10) + 1)
    )
    metrics['ndcg@10'] = dcg / ideal if ideal > 0.0 else 0.0
    precision_sum = 0.0
    hits_so_far = 0.0
    for index, doc_id in enumerate(ranked_doc_ids[:100], start=1):
        if doc_id in relevant:
            hits_so_far += 1.0
            precision_sum += hits_so_far / index
    metrics['map@100'] = precision_sum / rel_count
    return metrics


def average(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {
        key: sum(row.get(key, 0.0) for row in rows) / len(rows)
        for key in METRIC_KEYS
    }


def append_metric(
    groups: dict[str, dict[str, list[dict[str, float]]]],
    source: str,
    dataset: str,
    metrics: dict[str, float],
) -> None:
    groups['all'][source].append(metrics)
    groups[dataset][source].append(metrics)


def format_float(value: float | None) -> str:
    if value is None:
        return ''
    return f'{value:.4f}'


def source_label(
    *,
    mode: str,
    bm25_weight: float,
    bm25_candidate_limit: int,
) -> str:
    return f'{mode}_w{bm25_weight:g}_bm25top{bm25_candidate_limit}'


def build_markdown(payload: dict[str, Any]) -> str:
    sources = payload['source_order']
    summary = payload['summary']['all']
    lines = [
        '# M150 Post-Hoc Fusion Diagnostic',
        '',
        'This diagnostic re-scores existing C6 full-corpus rankings. It does '
        'not retrain the model or rerun dense/SAE inference.',
        '',
        '## Overall',
        '',
        '| Source | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in sources:
        row = summary.get(source, {})
        lines.append(
            f"| `{source}` | {format_float(row.get('recall@20'))} | "
            f"{format_float(row.get('recall@100'))} | "
            f"{format_float(row.get('mrr@20'))} | "
            f"{format_float(row.get('ndcg@10'))} | "
            f"{format_float(row.get('map@100'))} |"
        )
    lines.extend(['', '## Best Sweeps', ''])
    lines.append('| Metric | Source | Value |')
    lines.append('| --- | --- | ---: |')
    for metric, best in payload['best_by_metric'].items():
        lines.append(
            f"| `{metric}` | `{best['source']}` | "
            f"{format_float(best['value'])} |"
        )
    lines.extend(['', '## By Dataset: Key Sources', ''])
    key_sources = payload['key_sources']
    lines.append(
        '| Dataset | Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |'
    )
    lines.append('| --- | --- | ---: | ---: | ---: | ---: |')
    for dataset in sorted(
        name for name in payload['summary'] if name != 'all'
    ):
        for source in key_sources:
            row = payload['summary'][dataset].get(source, {})
            lines.append(
                f"| `{dataset}` | `{source}` | "
                f"{format_float(row.get('recall@100'))} | "
                f"{format_float(row.get('mrr@20'))} | "
                f"{format_float(row.get('ndcg@10'))} | "
                f"{format_float(row.get('map@100'))} |"
            )
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    groups: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    source_order = [
        'bm25',
        'dense',
        'bm25_dense_score_fusion',
        'sae',
        'bm25_sae_score_fusion',
        'bm25_sae_rrf',
    ]
    sweep_sources: list[str] = []
    query_count = 0
    for row in read_jsonl(args.rankings):
        query_count += 1
        query_id = str(row['query_id'])
        dataset = dataset_from_query_id(query_id)
        relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
        for source in source_order:
            ranking = row.get(source) or []
            metrics = ranking_metrics(
                [str(doc_id) for doc_id, _score in ranking],
                relevant,
            )
            append_metric(groups, source, dataset, metrics)
        for mode in args.fusion_modes:
            for bm25_weight in args.bm25_weights:
                for limit in args.bm25_candidate_limits:
                    source = source_label(
                        mode=mode,
                        bm25_weight=bm25_weight,
                        bm25_candidate_limit=limit,
                    )
                    if source not in sweep_sources:
                        sweep_sources.append(source)
                    ranking = score_fusion(
                        row.get('sae') or [],
                        row.get('bm25') or [],
                        bm25_weight=bm25_weight,
                        bm25_candidate_limit=limit,
                        mode=mode,
                        top_k=args.top_k,
                    )
                    metrics = ranking_metrics(
                        [doc_id for doc_id, _score in ranking],
                        relevant,
                    )
                    append_metric(groups, source, dataset, metrics)
    source_order.extend(sweep_sources)
    summary = {
        dataset: {
            source: average(rows)
            for source, rows in sorted(sources.items())
        }
        for dataset, sources in sorted(groups.items())
    }
    best_by_metric = {}
    for metric in METRIC_KEYS:
        best_source = max(
            source_order,
            key=lambda source: summary['all'].get(source, {}).get(metric, -1.0),
        )
        best_by_metric[metric] = {
            'source': best_source,
            'value': summary['all'][best_source][metric],
        }
    key_sources = [
        'dense',
        'sae',
        'bm25_sae_score_fusion',
        best_by_metric['recall@100']['source'],
        best_by_metric['mrr@20']['source'],
        best_by_metric['map@100']['source'],
    ]
    key_sources = list(dict.fromkeys(key_sources))
    payload = {
        'best_by_metric': best_by_metric,
        'config': {
            'bm25_candidate_limits': args.bm25_candidate_limits,
            'bm25_weights': args.bm25_weights,
            'fusion_modes': args.fusion_modes,
            'rankings': str(args.rankings),
            'top_k': args.top_k,
        },
        'key_sources': key_sources,
        'query_count': query_count,
        'source_order': source_order,
        'summary': summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm150_posthoc_fusion_diagnostic.json', payload)
    (args.output_dir / 'm150_posthoc_fusion_diagnostic.md').write_text(
        build_markdown(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'best_by_metric': best_by_metric,
        'output_dir': str(args.output_dir),
        'query_count': query_count,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

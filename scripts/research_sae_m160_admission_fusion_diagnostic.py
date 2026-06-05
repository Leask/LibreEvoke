#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import heapq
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

DEFAULT_SOURCES = (
    'bm25',
    'dense',
    'bm25_dense_score_fusion',
    'sae',
    'bm25_sae_score_fusion',
    'bm25_sae_policy_fixed_balanced_residual_w0.5_bm25top100',
    'bm25_sae_policy_fixed_recall_excess_w0.3_bm25top100',
    'bm25_sae_policy_fixed_r20_residual_w0.75_bm25top50',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Diagnose BM25 admission headroom and fusion failure modes from '
            'existing official BEIR M110 ranking artifacts.'
        ),
    )
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', default='all-test')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', nargs='*')
    parser.add_argument(
        '--fusion-source',
        default='bm25_sae_score_fusion',
        help='BM25+SAE source to diagnose against SAE-only.',
    )
    parser.add_argument(
        '--sources',
        nargs='*',
        default=list(DEFAULT_SOURCES),
        help='Sources to include in metric tables.',
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--max-examples', type=int, default=200)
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


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def discover_datasets(root: Path, split: str) -> list[str]:
    split_root = root / split
    if not split_root.exists():
        return []
    return sorted(
        path.name
        for path in split_root.iterdir()
        if (path / 'eval' / 'm110_full_corpus_rankings.jsonl').exists()
    )


def ranking_doc_ids(
    ranking: Sequence[Sequence[Any]],
    *,
    top_k: int,
) -> list[str]:
    return [str(doc_id) for doc_id, _score in ranking[:top_k]]


def ranking_rank_map(
    ranking: Sequence[Sequence[Any]],
    *,
    top_k: int,
) -> dict[str, int]:
    return {
        str(doc_id): rank
        for rank, (doc_id, _score) in enumerate(ranking[:top_k], start=1)
    }


def ranking_score_map(
    ranking: Sequence[Sequence[Any]],
    *,
    top_k: int,
) -> dict[str, float]:
    return {
        str(doc_id): float(score)
        for doc_id, score in ranking[:top_k]
    }


def recall(doc_ids: set[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    return len(doc_ids & relevant) / len(relevant)


def ranking_metrics(
    ranked_doc_ids: Sequence[str],
    relevant: set[str],
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    rel_count = max(1, len(relevant))
    for k in (20, 100):
        top = list(ranked_doc_ids[:k])
        hits = [1.0 if doc_id in relevant else 0.0 for doc_id in top]
        metrics[f'recall@{k}'] = sum(hits) / rel_count
        if k == 20:
            rr = 0.0
            for index, hit in enumerate(hits, start=1):
                if hit:
                    rr = 1.0 / index
                    break
            metrics['mrr@20'] = rr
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
    keys = sorted({key for row in rows for key in row})
    return {
        key: sum(row.get(key, 0.0) for row in rows) / len(rows)
        for key in keys
    }


def format_float(value: float | None) -> str:
    if value is None:
        return ''
    return f'{value:.4f}'


def push_example(
    heap: list[tuple[float, int, dict[str, Any]]],
    *,
    score: float,
    sequence: int,
    example: dict[str, Any],
    max_examples: int,
) -> None:
    if max_examples <= 0:
        return
    item = (score, sequence, example)
    if len(heap) < max_examples:
        heapq.heappush(heap, item)
        return
    if score > heap[0][0]:
        heapq.heapreplace(heap, item)


def sorted_examples(
    heap: list[tuple[float, int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    return [
        example
        for _score, _sequence, example in sorted(
            heap,
            key=lambda item: (-item[0], item[1]),
        )
    ]


def doc_details(
    doc_ids: Iterable[str],
    *,
    bm25_rank: dict[str, int],
    bm25_score: dict[str, float],
    sae_rank: dict[str, int],
    fusion_rank: dict[str, int],
) -> list[dict[str, Any]]:
    rows = []
    for doc_id in doc_ids:
        rows.append({
            'doc_id': doc_id,
            'bm25_rank': bm25_rank.get(doc_id),
            'bm25_score': bm25_score.get(doc_id),
            'fusion_rank': fusion_rank.get(doc_id),
            'sae_rank': sae_rank.get(doc_id),
        })
    return sorted(
        rows,
        key=lambda row: (
            row['bm25_rank'] if row['bm25_rank'] is not None else 10**9,
            row['doc_id'],
        ),
    )


def diagnose_dataset(
    rankings_path: Path,
    *,
    dataset: str,
    sources: Sequence[str],
    fusion_source: str,
    top_k: int,
    max_examples: int,
) -> dict[str, Any]:
    source_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    diagnostic_rows: list[dict[str, float]] = []
    counters: dict[str, int] = defaultdict(int)
    bm25_positive_examples: list[tuple[float, int, dict[str, Any]]] = []
    false_positive_examples: list[tuple[float, int, dict[str, Any]]] = []

    query_count = 0
    for row in read_jsonl(rankings_path):
        query_count += 1
        relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
        if not relevant:
            continue
        bm25 = row.get('bm25') or []
        dense = row.get('dense') or []
        sae = row.get('sae') or []
        fusion = row.get(fusion_source) or []

        bm25_ids = ranking_doc_ids(bm25, top_k=top_k)
        dense_ids = ranking_doc_ids(dense, top_k=top_k)
        sae_ids = ranking_doc_ids(sae, top_k=top_k)
        fusion_ids = ranking_doc_ids(fusion, top_k=top_k)

        bm25_set = set(bm25_ids)
        dense_set = set(dense_ids)
        sae_set = set(sae_ids)
        fusion_set = set(fusion_ids)
        union_set = bm25_set | sae_set

        for source in sources:
            ranking = row.get(source) or []
            metrics = ranking_metrics(
                ranking_doc_ids(ranking, top_k=top_k),
                relevant,
            )
            source_rows[source].append(metrics)

        sae_metrics = ranking_metrics(sae_ids, relevant)
        fusion_metrics = ranking_metrics(fusion_ids, relevant)
        bm25_only_relevant = (bm25_set & relevant) - sae_set
        sae_lost_by_fusion = (sae_set & relevant) - fusion_set
        fusion_admitted_from_bm25 = (fusion_set & relevant) - sae_set
        dense_only_relevant = (dense_set & relevant) - union_set
        fusion_top20 = set(fusion_ids[:20])
        bm25_only_nonrel_in_fusion_top20 = (
            fusion_top20 & bm25_set
        ) - sae_set - relevant

        sae_recall = recall(sae_set, relevant)
        fusion_recall = recall(fusion_set, relevant)
        union_recall = recall(union_set, relevant)
        bm25_only_recall = len(bm25_only_relevant) / len(relevant)
        sae_lost_recall = len(sae_lost_by_fusion) / len(relevant)
        fusion_admitted_recall = (
            len(fusion_admitted_from_bm25) / len(relevant)
        )
        dense_only_recall = len(dense_only_relevant) / len(relevant)
        diagnostic_rows.append({
            'bm25_only_relevant_recall': bm25_only_recall,
            'dense_only_vs_bm25_sae_union_recall': dense_only_recall,
            'fusion_admitted_from_bm25_recall': fusion_admitted_recall,
            'fusion_recovered_headroom_recall': max(
                0.0,
                fusion_recall - sae_recall,
            ),
            'fusion_recall_delta_vs_sae': fusion_recall - sae_recall,
            'fusion_sae_lost_recall': sae_lost_recall,
            'fusion_vs_sae_map_delta': (
                fusion_metrics['map@100'] - sae_metrics['map@100']
            ),
            'fusion_vs_sae_mrr_delta': (
                fusion_metrics['mrr@20'] - sae_metrics['mrr@20']
            ),
            'fusion_vs_sae_ndcg_delta': (
                fusion_metrics['ndcg@10'] - sae_metrics['ndcg@10']
            ),
            'sae_ranking_slack_recall': (
                sae_metrics['recall@100'] - sae_metrics['recall@20']
            ),
            'sae_union_bm25_headroom_recall': union_recall - sae_recall,
            'sae_union_bm25_recall': union_recall,
        })

        if bm25_only_relevant:
            counters['queries_with_bm25_only_relevant'] += 1
        if fusion_admitted_from_bm25:
            counters['queries_with_fusion_admitted_bm25_positive'] += 1
        if sae_lost_by_fusion:
            counters['queries_with_sae_positive_lost_by_fusion'] += 1
        if bm25_only_nonrel_in_fusion_top20:
            counters['queries_with_bm25_only_nonrel_in_fusion_top20'] += 1
        if (
            bm25_only_nonrel_in_fusion_top20
            and fusion_metrics['ndcg@10'] < sae_metrics['ndcg@10']
        ):
            counters['queries_with_high_bm25_false_positive_risk'] += 1
        if fusion_metrics['ndcg@10'] < sae_metrics['ndcg@10']:
            counters['queries_where_fusion_ndcg_loses_to_sae'] += 1
        if fusion_metrics['ndcg@10'] > sae_metrics['ndcg@10']:
            counters['queries_where_fusion_ndcg_beats_sae'] += 1

        bm25_rank = ranking_rank_map(bm25, top_k=top_k)
        bm25_score = ranking_score_map(bm25, top_k=top_k)
        sae_rank = ranking_rank_map(sae, top_k=top_k)
        fusion_rank = ranking_rank_map(fusion, top_k=top_k)
        if bm25_only_relevant:
            push_example(
                bm25_positive_examples,
                score=bm25_only_recall,
                sequence=query_count,
                max_examples=max_examples,
                example={
                    'dataset': dataset,
                    'query_id': row.get('query_id'),
                    'query_text': row.get('query_text'),
                    'bm25_only_relevant_recall': bm25_only_recall,
                    'fusion_admitted_from_bm25_recall': (
                        fusion_admitted_recall
                    ),
                    'sae_recall@100': sae_recall,
                    'fusion_recall@100': fusion_recall,
                    'bm25_only_relevant_docs': doc_details(
                        bm25_only_relevant,
                        bm25_rank=bm25_rank,
                        bm25_score=bm25_score,
                        sae_rank=sae_rank,
                        fusion_rank=fusion_rank,
                    ),
                },
            )
        if bm25_only_nonrel_in_fusion_top20:
            harm = max(
                0.0,
                sae_metrics['ndcg@10'] - fusion_metrics['ndcg@10'],
            )
            push_example(
                false_positive_examples,
                score=harm + 0.01 * len(bm25_only_nonrel_in_fusion_top20),
                sequence=query_count,
                max_examples=max_examples,
                example={
                    'dataset': dataset,
                    'query_id': row.get('query_id'),
                    'query_text': row.get('query_text'),
                    'fusion_vs_sae_ndcg_delta': (
                        fusion_metrics['ndcg@10']
                        - sae_metrics['ndcg@10']
                    ),
                    'fusion_vs_sae_mrr_delta': (
                        fusion_metrics['mrr@20']
                        - sae_metrics['mrr@20']
                    ),
                    'bm25_only_nonrel_in_fusion_top20': doc_details(
                        bm25_only_nonrel_in_fusion_top20,
                        bm25_rank=bm25_rank,
                        bm25_score=bm25_score,
                        sae_rank=sae_rank,
                        fusion_rank=fusion_rank,
                    ),
                },
            )

    ratios = {
        key.replace('queries_', 'query_ratio_'): value / query_count
        for key, value in counters.items()
    } if query_count else {}
    return {
        'admission': average(diagnostic_rows),
        'counters': dict(counters),
        'examples': {
            'bm25_only_relevant': sorted_examples(bm25_positive_examples),
            'high_bm25_false_positive_risk': sorted_examples(
                false_positive_examples,
            ),
        },
        'query_count': query_count,
        'ratios': ratios,
        'sources': {
            source: average(rows)
            for source, rows in source_rows.items()
            if rows
        },
    }


def macro_average(
    by_dataset: dict[str, dict[str, Any]],
    section: str,
) -> dict[str, float]:
    rows = [
        payload.get(section, {})
        for payload in by_dataset.values()
        if payload.get(section)
    ]
    return average(rows)


def macro_sources(
    by_dataset: dict[str, dict[str, Any]],
    sources: Sequence[str],
) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for source in sources:
        rows = [
            payload.get('sources', {}).get(source, {})
            for payload in by_dataset.values()
            if payload.get('sources', {}).get(source)
        ]
        if rows:
            output[source] = average(rows)
    return output


def build_report(payload: dict[str, Any]) -> str:
    sources = payload['config']['sources']
    lines = [
        '# M160 Admission/Fusion Diagnostic',
        '',
        'This report diagnoses BM25 admission headroom and fusion failure '
        'modes from existing full-corpus rankings. Non-relevant means '
        'not marked positive by the qrels, so it should be read as a '
        'training signal rather than an absolute relevance judgment.',
        '',
        '## Source Macro Metrics',
        '',
        '| Source | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in sources:
        row = payload['macro']['sources'].get(source, {})
        if row:
            lines.append(
                f"| `{source}` | {format_float(row.get('recall@20'))} | "
                f"{format_float(row.get('recall@100'))} | "
                f"{format_float(row.get('mrr@20'))} | "
                f"{format_float(row.get('ndcg@10'))} | "
                f"{format_float(row.get('map@100'))} |"
            )
    admission = payload['macro']['admission']
    lines.extend([
        '',
        '## Admission/Fusion Macro',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ])
    for key in sorted(admission):
        lines.append(f"| `{key}` | {format_float(admission[key])} |")
    ratios = payload['macro']['ratios']
    lines.extend([
        '',
        '## Query Ratios',
        '',
        '| Ratio | Value |',
        '| --- | ---: |',
    ])
    for key in sorted(ratios):
        lines.append(f"| `{key}` | {format_float(ratios[key])} |")
    lines.extend([
        '',
        '## Per Dataset Admission',
        '',
        '| Dataset | Queries | SAE R@100 | Fusion R@100 | Dense R@100 | '
        'BM25+SAE Union R@100 | Union Headroom | Fusion Recovered | '
        'SAE Lost | BM25-only Positive Queries | FP-risk Queries |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ])
    fusion_source = payload['config']['fusion_source']
    for dataset, data in sorted(payload['by_dataset'].items()):
        sources_row = data['sources']
        admission_row = data['admission']
        ratios_row = data['ratios']
        lines.append(
            f"| `{dataset}` | {data['query_count']} | "
            f"{format_float(sources_row.get('sae', {}).get('recall@100'))} | "
            f"{format_float(sources_row.get(fusion_source, {}).get('recall@100'))} | "
            f"{format_float(sources_row.get('dense', {}).get('recall@100'))} | "
            f"{format_float(admission_row.get('sae_union_bm25_recall'))} | "
            f"{format_float(admission_row.get('sae_union_bm25_headroom_recall'))} | "
            f"{format_float(admission_row.get('fusion_recovered_headroom_recall'))} | "
            f"{format_float(admission_row.get('fusion_sae_lost_recall'))} | "
            f"{format_float(ratios_row.get('query_ratio_with_bm25_only_relevant'))} | "
            f"{format_float(ratios_row.get('query_ratio_with_high_bm25_false_positive_risk'))} |"
        )
    if payload['missing']:
        lines.extend(['', 'Missing requested datasets:', ''])
        lines.extend(f"- `{dataset}`" for dataset in payload['missing'])
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = args.datasets or discover_datasets(args.root, args.split)
    by_dataset: dict[str, dict[str, Any]] = {}
    missing = []
    for dataset in datasets:
        rankings = (
            args.root / args.split / dataset / 'eval'
            / 'm110_full_corpus_rankings.jsonl'
        )
        if not rankings.exists():
            missing.append(dataset)
            continue
        by_dataset[dataset] = diagnose_dataset(
            rankings,
            dataset=dataset,
            sources=args.sources,
            fusion_source=args.fusion_source,
            top_k=args.top_k,
            max_examples=args.max_examples,
        )

    macro = {
        'admission': macro_average(by_dataset, 'admission'),
        'ratios': macro_average(by_dataset, 'ratios'),
        'sources': macro_sources(by_dataset, args.sources),
    }
    payload = {
        'by_dataset': by_dataset,
        'config': {
            'fusion_source': args.fusion_source,
            'root': str(args.root),
            'sources': args.sources,
            'split': args.split,
            'top_k': args.top_k,
        },
        'macro': macro,
        'missing': missing,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output_dir / 'm160_admission_fusion_diagnostic.json',
        payload,
    )
    write_jsonl(
        args.output_dir / 'bm25_only_relevant_examples.jsonl',
        (
            example
            for data in by_dataset.values()
            for example in data['examples']['bm25_only_relevant']
        ),
    )
    write_jsonl(
        args.output_dir / 'high_bm25_false_positive_risk_examples.jsonl',
        (
            example
            for data in by_dataset.values()
            for example in data['examples'][
                'high_bm25_false_positive_risk'
            ]
        ),
    )
    (args.output_dir / 'm160_admission_fusion_diagnostic.md').write_text(
        build_report(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'datasets': sorted(by_dataset),
        'macro': macro,
        'missing': missing,
        'output_dir': str(args.output_dir),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

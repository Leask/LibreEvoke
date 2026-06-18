#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


DEFAULT_SELECTED_SOURCES = {
    'nfcorpus': 'bm25_sparse_dot_score_fusion',
    'scifact': 'bm25_latent_bm25_sqrt_score_fusion',
    'trec-covid': 'bm25_latent_bm25_raw_head_prune_0p01_score_fusion',
}
DEFAULT_BASELINE_SOURCE = 'bm25_sparse_dot_score_fusion'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Compute local-triad qrel noharm proxy for the fixed-b2 '
            'domain-gated latent-BM25 policy.'
        ),
    )
    parser.add_argument(
        '--ranking-root',
        type=Path,
        default=Path(
            '/home/huoju/leask/runs/bm25-latent-plan-experiments-v1/'
            'stage13_lt/b2_recall020_broad_step12000',
        ),
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(
            '/home/huoju/leask/runs/_macro_reports/'
            'fixed_b2_domain_gate_noharm_proxy_20260617',
        ),
    )
    parser.add_argument('--baseline-source', default=DEFAULT_BASELINE_SOURCE)
    parser.add_argument('--top-k', type=int, default=100)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open('r', encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def ranking_ids(row: dict[str, Any], source: str, *, top_k: int) -> list[str]:
    if source not in row:
        raise KeyError(f'missing ranking source {source!r} for query {row.get("query_id")}')
    return [str(doc_id) for doc_id, _score in row[source][:top_k]]


def rank_map(ids: list[str]) -> dict[str, int]:
    return {doc_id: rank for rank, doc_id in enumerate(ids, start=1)}


def first_positive_rank(ids: list[str], relevant: set[str]) -> int | None:
    for rank, doc_id in enumerate(ids, start=1):
        if doc_id in relevant:
            return rank
    return None


def dcg(gains: list[float]) -> float:
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def metrics_for_rows(
    rows: list[dict[str, Any]],
    *,
    source_by_dataset: dict[str, str],
    top_k: int,
) -> dict[str, float]:
    ndcgs: list[float] = []
    aps: list[float] = []
    rrs: list[float] = []
    recalls: list[float] = []
    for row in rows:
        dataset = str(row['dataset'])
        source = source_by_dataset[dataset]
        relevant = {str(doc_id) for doc_id in row.get('relevant', [])}
        if not relevant:
            continue
        ids = ranking_ids(row, source, top_k=top_k)
        hits = [1.0 if doc_id in relevant else 0.0 for doc_id in ids]

        k10 = hits[:10]
        ideal_hits = [1.0] * min(len(relevant), 10)
        ideal_dcg = dcg(ideal_hits)
        ndcgs.append(dcg(k10) / ideal_dcg if ideal_dcg > 0.0 else 0.0)

        hit_count = 0
        precision_sum = 0.0
        rr = 0.0
        for rank, hit in enumerate(hits[:100], start=1):
            if hit:
                hit_count += 1
                precision_sum += hit_count / rank
                if rr == 0.0 and rank <= 20:
                    rr = 1.0 / rank
        aps.append(precision_sum / len(relevant))
        rrs.append(rr)
        recalls.append(hit_count / len(relevant))

    return {
        'ndcg@10': statistics.fmean(ndcgs) if ndcgs else 0.0,
        'map@100': statistics.fmean(aps) if aps else 0.0,
        'mrr@20': statistics.fmean(rrs) if rrs else 0.0,
        'recall@100': statistics.fmean(recalls) if recalls else 0.0,
    }


def already_good(
    rows: list[dict[str, Any]],
    *,
    baseline_source: str,
    candidate_by_dataset: dict[str, str],
    k: int,
) -> dict[str, Any]:
    denominator = 0
    retained = 0
    failures: list[dict[str, Any]] = []
    for row in rows:
        dataset = str(row['dataset'])
        query_id = str(row['query_id'])
        relevant = {str(doc_id) for doc_id in row.get('relevant', [])}
        if not relevant:
            continue
        base_ids = ranking_ids(row, baseline_source, top_k=max(k, 100))
        cand_ids = ranking_ids(row, candidate_by_dataset[dataset], top_k=max(k, 100))
        cand_ranks = rank_map(cand_ids)
        for doc_id in base_ids[:k]:
            if doc_id not in relevant:
                continue
            denominator += 1
            cand_rank = cand_ranks.get(doc_id)
            if cand_rank is not None and cand_rank <= k:
                retained += 1
            else:
                failures.append(
                    {
                        'dataset': dataset,
                        'query_id': query_id,
                        'doc_id': doc_id,
                        'baseline_rank': base_ids.index(doc_id) + 1,
                        'candidate_rank': cand_rank,
                    },
                )
    retention = retained / denominator if denominator else 1.0
    return {
        'denominator': denominator,
        'retained': retained,
        'retention': retention,
        'failure_examples': failures[:25],
    }


def first_positive_noharm(
    rows: list[dict[str, Any]],
    *,
    baseline_source: str,
    candidate_by_dataset: dict[str, str],
    scope_k: int,
) -> dict[str, Any]:
    eligible = 0
    passed = 0
    failures: list[dict[str, Any]] = []
    for row in rows:
        dataset = str(row['dataset'])
        query_id = str(row['query_id'])
        relevant = {str(doc_id) for doc_id in row.get('relevant', [])}
        if not relevant:
            continue
        base_ids = ranking_ids(row, baseline_source, top_k=scope_k)
        base_rank = first_positive_rank(base_ids, relevant)
        if base_rank is None or base_rank > scope_k:
            continue
        cand_ids = ranking_ids(row, candidate_by_dataset[dataset], top_k=scope_k)
        cand_rank = first_positive_rank(cand_ids, relevant)
        eligible += 1
        if cand_rank is not None and cand_rank <= base_rank:
            passed += 1
        else:
            failures.append(
                {
                    'dataset': dataset,
                    'query_id': query_id,
                    'baseline_first_positive_rank': base_rank,
                    'candidate_first_positive_rank': cand_rank,
                },
            )
    return {
        'eligible_queries': eligible,
        'pass_queries': passed,
        'fail_queries': eligible - passed,
        'pass_rate': passed / eligible if eligible else 1.0,
        'failure_examples': failures[:25],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# Fixed-B2 Domain Gate Local Noharm Proxy',
        '',
        'This is a qrel-only local triad proxy. It does not include adjudicated pseudo or CN-T0 gate rows.',
        '',
        '## Policy',
        '',
        f"- `baseline_source`: `{payload['config']['baseline_source']}`",
        f"- `selected_sources`: `{json.dumps(payload['config']['selected_sources'], sort_keys=True)}`",
        '',
        '## Qrel-Row Diagnostic Metrics',
        '',
        'These metrics are computed from the positive-id list embedded in the ranking rows. Use the existing audit summary for official/local-triad quality numbers.',
        '',
        '| Source | NDCG@10 | MAP@100 | MRR@20 | Recall@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name in ['baseline', 'candidate', 'delta']:
        metrics = payload['macro_metrics'][name]
        lines.append(
            '| '
            + name
            + ' | '
            + ' | '.join(f"{metrics[key]:.6f}" for key in ['ndcg@10', 'map@100', 'mrr@20', 'recall@100'])
            + ' |',
        )
    lines.extend(['', '## Noharm Proxy', ''])
    ag = payload['already_good']
    lines.append('| Metric | Value | Denominator | Retained/Passed |')
    lines.append('| --- | ---: | ---: | ---: |')
    for k in ['@10', '@20', '@100']:
        row = ag[k]
        lines.append(
            f"| already_good{k} | {row['retention']:.6f} | {row['denominator']} | {row['retained']} |",
        )
    for k in ['top20', 'top100']:
        row = payload['first_positive'][k]
        lines.append(
            f"| first_positive_{k} | {row['pass_rate']:.6f} | {row['eligible_queries']} | {row['pass_queries']} |",
        )
    lines.extend(['', '## By Dataset', ''])
    for dataset, section in payload['by_dataset'].items():
        lines.append(f'### {dataset}')
        lines.append('')
        lines.append('| Metric | Value | Denominator | Retained/Passed |')
        lines.append('| --- | ---: | ---: | ---: |')
        for k in ['@10', '@20', '@100']:
            row = section['already_good'][k]
            lines.append(
                f"| already_good{k} | {row['retention']:.6f} | {row['denominator']} | {row['retained']} |",
            )
        for k in ['top20', 'top100']:
            row = section['first_positive'][k]
            lines.append(
                f"| first_positive_{k} | {row['pass_rate']:.6f} | {row['eligible_queries']} | {row['pass_queries']} |",
            )
        lines.append('')
    lines.extend(['', '## Failure Examples', ''])
    for name, section in [
        ('already_good@10', payload['already_good']['@10']),
        ('already_good@20', payload['already_good']['@20']),
        ('first_positive_top20', payload['first_positive']['top20']),
    ]:
        examples = section.get('failure_examples') or []
        lines.append(f'### {name}')
        lines.append('')
        if not examples:
            lines.append('- none')
        else:
            for example in examples[:10]:
                lines.append(f"- `{json.dumps(example, sort_keys=True)}`")
        lines.append('')
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    all_rows: list[dict[str, Any]] = []
    rows_by_dataset: dict[str, list[dict[str, Any]]] = {}
    for dataset, source in DEFAULT_SELECTED_SOURCES.items():
        path = args.ranking_root / dataset / 'm160_latent_bm25_rankings.jsonl'
        rows = load_rows(path)
        for row in rows:
            row['dataset'] = dataset
            if args.baseline_source not in row:
                raise KeyError(f'{args.baseline_source} missing from {path}')
            if source not in row:
                raise KeyError(f'{source} missing from {path}')
        rows_by_dataset[dataset] = rows
        all_rows.extend(rows)

    baseline_by_dataset = {
        dataset: args.baseline_source
        for dataset in DEFAULT_SELECTED_SOURCES
    }
    baseline_metrics = metrics_for_rows(
        all_rows,
        source_by_dataset=baseline_by_dataset,
        top_k=args.top_k,
    )
    candidate_metrics = metrics_for_rows(
        all_rows,
        source_by_dataset=DEFAULT_SELECTED_SOURCES,
        top_k=args.top_k,
    )
    delta_metrics = {
        key: candidate_metrics[key] - baseline_metrics[key]
        for key in baseline_metrics
    }
    payload = {
        'version': 1,
        'status': 'local_proxy_ready',
        'limitations': [
            'qrel-only local triad proxy',
            'quality metrics use relevant ids embedded in ranking rows and are diagnostic only',
            'does not evaluate adjudicated strong pseudo retention',
            'does not evaluate CN-T0 promoted stress rows',
            'does not replace official BEIR15/noharm gate',
        ],
        'config': {
            'ranking_root': str(args.ranking_root),
            'baseline_source': args.baseline_source,
            'selected_sources': DEFAULT_SELECTED_SOURCES,
            'top_k': args.top_k,
            'datasets': sorted(rows_by_dataset),
            'query_count_by_dataset': {
                dataset: len(rows)
                for dataset, rows in rows_by_dataset.items()
            },
        },
        'macro_metrics': {
            'baseline': baseline_metrics,
            'candidate': candidate_metrics,
            'delta': delta_metrics,
        },
        'already_good': {
            f'@{k}': already_good(
                all_rows,
                baseline_source=args.baseline_source,
                candidate_by_dataset=DEFAULT_SELECTED_SOURCES,
                k=k,
            )
            for k in [10, 20, 100]
        },
        'first_positive': {
            'top20': first_positive_noharm(
                all_rows,
                baseline_source=args.baseline_source,
                candidate_by_dataset=DEFAULT_SELECTED_SOURCES,
                scope_k=20,
            ),
            'top100': first_positive_noharm(
                all_rows,
                baseline_source=args.baseline_source,
                candidate_by_dataset=DEFAULT_SELECTED_SOURCES,
                scope_k=100,
            ),
        },
        'by_dataset': {
            dataset: {
                'already_good': {
                    f'@{k}': already_good(
                        rows,
                        baseline_source=args.baseline_source,
                        candidate_by_dataset=DEFAULT_SELECTED_SOURCES,
                        k=k,
                    )
                    for k in [10, 20, 100]
                },
                'first_positive': {
                    'top20': first_positive_noharm(
                        rows,
                        baseline_source=args.baseline_source,
                        candidate_by_dataset=DEFAULT_SELECTED_SOURCES,
                        scope_k=20,
                    ),
                    'top100': first_positive_noharm(
                        rows,
                        baseline_source=args.baseline_source,
                        candidate_by_dataset=DEFAULT_SELECTED_SOURCES,
                        scope_k=100,
                    ),
                },
            }
            for dataset, rows in rows_by_dataset.items()
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / 'fixed_b2_domain_gate_noharm_proxy.json'
    md_path = args.output_dir / 'fixed_b2_domain_gate_noharm_proxy.md'
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')
    md_path.write_text(render_markdown(payload), encoding='utf-8')
    print(json_path)
    print(md_path)


if __name__ == '__main__':
    main()

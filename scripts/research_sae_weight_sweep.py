#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

from research_sae_common import (
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    render_summary_markdown,
    write_json,
)
from research_sae_unified_sparse_eval import (
    build_bm25_postings_for_mode,
    build_sae_postings,
    parse_combos,
    run_unified_sparse,
)


def parse_float_list(value: str) -> list[float]:
    return [float(part) for part in value.split(',') if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sweep unified BM25+SAE source weights.',
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--doc-latents', type=Path, required=True)
    parser.add_argument('--query-latents', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--title-weight', type=float, default=2.0)
    parser.add_argument('--body-weight', type=float, default=1.0)
    parser.add_argument('--bm25-weights', default='1.0')
    parser.add_argument(
        '--sae-weights',
        default='0.5,0.75,1.0,1.25,1.5,2.0',
    )
    parser.add_argument('--final-k', type=int, default=100)
    parser.add_argument('--optimize-k', type=int, default=20)
    parser.add_argument('--metric', choices=('mrr', 'recall'), default='mrr')
    parser.add_argument('--combos', default='bm25+sae')
    return parser.parse_args()


def metric_value(metrics: dict, *, metric: str, k: int) -> float:
    return float(metrics[f'{metric}_at_{k}'])


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    doc_latents = load_latent_records(args.doc_latents)
    query_latents = load_latent_records(args.query_latents)
    qrels = qrels_from_queries(queries)
    combos = parse_combos(args.combos)

    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    sae_postings, sae_stats = build_sae_postings(
        doc_latents,
        score_mode=args.score_mode,
    )
    postings = {}
    postings.update(bm25_postings)
    postings.update(sae_postings)

    rows = []
    best = None
    for bm25_weight in parse_float_list(args.bm25_weights):
        for sae_weight in parse_float_list(args.sae_weights):
            rankings = run_unified_sparse(
                documents=documents,
                queries=queries,
                query_latents=query_latents,
                postings=postings,
                combos=combos,
                weights={'bm25': bm25_weight, 'sae': sae_weight},
                final_k=args.final_k,
                bm25_mode=args.bm25_mode,
                title_weight=args.title_weight,
                body_weight=args.body_weight,
            )
            combo_metrics = {
                name: evaluate_rankings(rows, qrels, ks=(20, args.final_k))
                for name, rows in rankings.items()
            }
            primary_name = '+'.join(combos[0])
            primary = combo_metrics[primary_name]
            value = metric_value(
                primary,
                metric=args.metric,
                k=args.optimize_k,
            )
            row = {
                'bm25_weight': bm25_weight,
                'sae_weight': sae_weight,
                'metrics': combo_metrics,
                'objective': value,
            }
            rows.append(row)
            if best is None or value > best['objective']:
                best = row

    report = {
        'config': {
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'title_weight': args.title_weight,
            'body_weight': args.body_weight,
            'final_k': args.final_k,
            'optimize_k': args.optimize_k,
            'metric': args.metric,
            'combos': ['+'.join(combo) for combo in combos],
        },
        'index': {
            'documents': len(documents),
            'bm25': bm25_stats,
            'sae': sae_stats,
            'dimensions': len(postings),
            'postings': bm25_stats['postings'] + sae_stats['postings'],
        },
        'best': best,
        'runs': rows,
    }
    write_json(args.output_dir / 'weight_sweep.json', report)
    render_summary_markdown(
        title='Unified BM25 + SAE Weight Sweep',
        metrics={
            'config': report['config'],
            'index': report['index'],
            'best': report['best'],
        },
        output_path=args.output_dir / 'summary.md',
    )
    print(f'wrote weight sweep -> {args.output_dir}')


if __name__ == '__main__':
    main()

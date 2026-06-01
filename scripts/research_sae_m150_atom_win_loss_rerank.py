#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_common import write_json  # noqa: E402
from research_sae_m110_full_corpus_index_eval import (  # noqa: E402
    clip_sparse_vectors,
    load_embeddings,
    load_queries,
    load_retriever,
    read_jsonl,
    sparse_df_counter,
)
from research_sae_m150_c8_scorer_probe import (  # noqa: E402
    evaluate,
    evaluate_split,
    minmax_map,
    sorted_top,
    sparse_to_dict,
    split_queries,
)
from research_sae_m150_top100_root_cause import (  # noqa: E402
    load_baseline_rankings,
    load_qrels,
    mean,
    minmax_score_fusion,
    sample_indices,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Learn atom utility from qrel win/loss pairs and test whether it '
            'fixes SAE top100 compression.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline-rankings', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--final-k', type=int, default=100)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--max-queries', type=int, default=2000)
    parser.add_argument('--query-sample-seed', type=int, default=1507)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m150_atom_win_loss] {message}', flush=True)


def contribution_by_atom(
    query_atoms: dict[int, float],
    doc_atoms: dict[int, float],
) -> dict[int, float]:
    return {
        atom: query_value * doc_atoms[atom]
        for atom, query_value in query_atoms.items()
        if atom in doc_atoms
    }


def atom_utility_score(
    query_atoms: dict[int, float],
    doc_atoms: dict[int, float],
    atom_utility: dict[int, float],
) -> float:
    return sum(
        contribution * atom_utility.get(atom, 0.0)
        for atom, contribution in contribution_by_atom(
            query_atoms,
            doc_atoms,
        ).items()
    )


def update_atom_stats(
    stats: dict[int, dict[str, float]],
    query_atoms: dict[int, float],
    doc_atoms: dict[int, float],
    *,
    prefix: str,
) -> None:
    for atom, contribution in contribution_by_atom(query_atoms, doc_atoms).items():
        row = stats[atom]
        row[f'{prefix}_count'] += 1.0
        row[f'{prefix}_score'] += max(0.0, contribution)


def build_atom_utility(
    stats: dict[int, dict[str, float]],
) -> dict[int, float]:
    raw = {}
    for atom, row in stats.items():
        pos = row.get('pos_score', 0.0) + 1.0e-4
        neg = row.get('neg_score', 0.0) + 1.0e-4
        count_pos = row.get('pos_count', 0.0) + 1.0
        count_neg = row.get('neg_count', 0.0) + 1.0
        raw[atom] = math.log(pos / neg) + 0.25 * math.log(count_pos / count_neg)
    if not raw:
        return {}
    max_abs = max(abs(value) for value in raw.values()) or 1.0
    return {atom: value / max_abs for atom, value in raw.items()}


def build_report(payload: dict[str, Any]) -> str:
    lines = [
        '# M150 Atom Win/Loss Rerank Probe',
        '',
        'This probe learns atom utility from train-split qrel positives and '
        'top-ranked non-qrel candidates, then evaluates utility-aware reranking '
        'on the held-out query split.',
        '',
        '## Best Eval Policies',
        '',
        '| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name, metrics in payload['best_eval_policies']:
        lines.append(
            f"| `{name}` | {metrics.get('recall@100', 0.0):.4f} | "
            f"{metrics.get('mrr@20', 0.0):.4f} | "
            f"{metrics.get('ndcg@10', 0.0):.4f} | "
            f"{metrics.get('map@100', 0.0):.4f} |",
        )
    lines.extend(['', '## Baselines', ''])
    lines.extend([
        '| Source | Split | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for source, split_rows in payload['baseline_metrics'].items():
        for split, metrics in split_rows.items():
            lines.append(
                f"| `{source}` | `{split}` | "
                f"{metrics.get('recall@100', 0.0):.4f} | "
                f"{metrics.get('mrr@20', 0.0):.4f} | "
                f"{metrics.get('ndcg@10', 0.0):.4f} | "
                f"{metrics.get('map@100', 0.0):.4f} |",
            )
    lines.extend(['', '## Atom Utility Summary', ''])
    lines.extend([
        '| Metric | Value |',
        '| --- | ---: |',
    ])
    for key, value in payload['atom_summary'].items():
        lines.append(f'| `{key}` | {value:.4f} |')
    lines.extend(['', '## Interpretation', ''])
    lines.extend(payload['interpretation'])
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    log(f'loading qrels from {args.corpus_root}')
    qrels = load_qrels(args.corpus_root)
    log('reading documents')
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    log('reading queries')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    log('loading document embeddings')
    doc_ids, _doc_texts, doc_embeddings = load_embeddings(doc_rows)
    log('loading query embeddings')
    query_ids, _query_texts, query_embeddings, relevant = load_queries(
        query_rows,
        qrels,
    )

    embed_doc_set = set(doc_ids)
    valid = [
        index for index, rel in enumerate(relevant)
        if rel & embed_doc_set
    ]
    sampled_valid_offsets = sample_indices(
        [query_ids[index] for index in valid],
        max_queries=args.max_queries,
        seed=args.query_sample_seed,
    )
    valid = [valid[index] for index in sampled_valid_offsets]
    query_ids = [query_ids[index] for index in valid]
    query_embeddings = query_embeddings[valid]
    relevant = [relevant[index] & embed_doc_set for index in valid]
    relevant_by_query = dict(zip(query_ids, relevant))
    split_by_query = split_queries(query_ids)

    from diffsae import SparseDotConfig
    from diffsae.index import SparseInvertedIndex, encode_sparse_vectors

    log(f'loading checkpoint {args.checkpoint}')
    retriever = load_retriever(args.checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)

    log('encoding document sparse vectors')
    doc_vectors = encode_sparse_vectors(
        retriever.query_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.doc_batch_size,
        device=device,
    )
    if args.doc_active_k > 0:
        doc_vectors = clip_sparse_vectors(doc_vectors, active_k=args.doc_active_k)

    allowed_query_atoms = None
    if args.max_df_ratio < 1.0:
        max_df = int(args.max_df_ratio * max(1, len(doc_vectors)))
        doc_df = sparse_df_counter(doc_vectors)
        allowed_query_atoms = {
            atom for atom, count in doc_df.items()
            if count <= max_df
        }

    log('building sparse index')
    sparse_index = SparseInvertedIndex.from_sparse_vectors(
        doc_vectors,
        scoring=scoring,
        doc_ids=doc_ids,
    )
    doc_vector_by_id = dict(zip(doc_ids, doc_vectors))
    doc_atom_cache: dict[str, dict[int, float]] = {}

    log('encoding query sparse vectors')
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.query_batch_size,
        device=device,
    )
    if args.query_active_k > 0:
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=args.query_active_k,
            allowed=allowed_query_atoms,
        )

    baselines = load_baseline_rankings(args.baseline_rankings)
    query_records = []
    atom_stats: dict[int, dict[str, float]] = defaultdict(
        lambda: defaultdict(float),
    )

    log(f'collecting SAE top{args.top_k} win/loss atoms')
    for offset, (query_id, vector) in enumerate(
        zip(query_ids, query_vectors),
        start=1,
    ):
        if offset % 100 == 0:
            log(f'queries={offset}/{len(query_ids)}')
        result = sparse_index.search_with_stats(vector, top_k=args.top_k)
        sae_scored = [(str(row.doc_id), float(row.score)) for row in result.results]
        query_atoms = sparse_to_dict(vector)
        relevant_docs = relevant_by_query[query_id]
        record = {
            'bm25_scored': baselines.get(query_id, {}).get('bm25', []),
            'query_atoms': query_atoms,
            'query_id': query_id,
            'sae_scored': sae_scored,
            'split': split_by_query[query_id],
        }
        query_records.append(record)
        if record['split'] != 'train':
            continue
        positive_docs = [
            doc_id for doc_id, _score in sae_scored
            if doc_id in relevant_docs
        ]
        negative_docs = [
            doc_id for doc_id, _score in sae_scored[:100]
            if doc_id not in relevant_docs
        ][:50]
        for doc_id in positive_docs:
            doc_atoms = doc_atom_cache.get(doc_id)
            if doc_atoms is None:
                doc_atoms = sparse_to_dict(doc_vector_by_id[doc_id])
                doc_atom_cache[doc_id] = doc_atoms
            update_atom_stats(atom_stats, query_atoms, doc_atoms, prefix='pos')
        for doc_id in negative_docs:
            doc_atoms = doc_atom_cache.get(doc_id)
            if doc_atoms is None:
                doc_atoms = sparse_to_dict(doc_vector_by_id[doc_id])
                doc_atom_cache[doc_id] = doc_atoms
            update_atom_stats(atom_stats, query_atoms, doc_atoms, prefix='neg')

    atom_utility = build_atom_utility(atom_stats)
    policies: dict[str, dict[str, list[str]]] = defaultdict(dict)
    utility_values = list(atom_utility.values())

    log('reranking with learned atom utility')
    for record in query_records:
        query_id = record['query_id']
        query_atoms = record['query_atoms']
        sae_scored = record['sae_scored']
        bm25_scored = record['bm25_scored']
        raw_scores = minmax_map(dict(sae_scored))
        utility_scores = {}
        for doc_id, _score in sae_scored:
            doc_atoms = doc_atom_cache.get(doc_id)
            if doc_atoms is None:
                doc_atoms = sparse_to_dict(doc_vector_by_id[doc_id])
                doc_atom_cache[doc_id] = doc_atoms
            utility_scores[doc_id] = atom_utility_score(
                query_atoms,
                doc_atoms,
                atom_utility,
            )
        utility_norm = minmax_map(utility_scores)
        for utility_weight in (0.1, 0.25, 0.5, 0.75, 1.0):
            scores = {
                doc_id: (
                    (1.0 - utility_weight) * raw_scores.get(doc_id, 0.0)
                    + utility_weight * utility_norm.get(doc_id, 0.0)
                )
                for doc_id, _score in sae_scored
            }
            policies[f'utility_only_w{utility_weight:g}'][query_id] = [
                doc_id for doc_id, _score in sorted_top(scores, args.final_k)
            ]
            fused = minmax_score_fusion(
                sorted_top(scores, args.top_k),
                bm25_scored[:100],
                weight_a=1.32,
                weight_b=0.76,
                top_k=args.final_k,
            )
            policies[f'bm25_utility_w{utility_weight:g}'][query_id] = [
                doc_id for doc_id, _score in fused
            ]

    baseline_rankings: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for query_id in query_ids:
        for source in ('bm25', 'dense', 'bm25_sae_score_fusion', 'sae'):
            baseline_rankings[source][query_id] = [
                doc_id
                for doc_id, _score in baselines.get(query_id, {}).get(source, [])
            ]
    baseline_metrics = {}
    for source, rankings in baseline_rankings.items():
        baseline_metrics[source] = {
            'all': evaluate(rankings, relevant_by_query),
            'eval': evaluate_split(
                rankings,
                relevant_by_query,
                split_by_query,
                'eval',
            ),
            'train': evaluate_split(
                rankings,
                relevant_by_query,
                split_by_query,
                'train',
            ),
        }
    policy_metrics = {}
    for name, rankings in policies.items():
        policy_metrics[name] = {
            'all': evaluate(rankings, relevant_by_query),
            'eval': evaluate_split(
                rankings,
                relevant_by_query,
                split_by_query,
                'eval',
            ),
            'train': evaluate_split(
                rankings,
                relevant_by_query,
                split_by_query,
                'train',
            ),
        }
    best_eval_policies = sorted(
        (
            (name, rows['eval'])
            for name, rows in policy_metrics.items()
        ),
        key=lambda item: (
            item[1].get('recall@100', 0.0),
            item[1].get('map@100', 0.0),
        ),
        reverse=True,
    )[:12]
    best = best_eval_policies[0][1] if best_eval_policies else {}
    dense = baseline_metrics.get('dense', {}).get('eval', {})
    interpretation = []
    if best.get('recall@100', 0.0) > dense.get('recall@100', 0.0):
        interpretation.append(
            '- Atom utility reranking beats dense on the eval split. This '
            'would justify moving atom utility into Stage-C training.',
        )
    elif best.get('recall@100', 0.0) > baseline_metrics[
        'bm25_sae_score_fusion'
    ]['eval'].get('recall@100', 0.0) + 0.03:
        interpretation.append(
            '- Atom utility gives a meaningful lift over existing BM25+SAE, '
            'but still does not close the dense gap.',
        )
    else:
        interpretation.append(
            '- Atom utility from simple qrel win/loss counts is not enough. '
            'The remaining issue is likely representation allocation or a '
            'stronger supervised Stage-C objective.',
        )

    atom_summary = {
        'atoms_with_utility': float(len(atom_utility)),
        'positive_utility_mean': mean([v for v in utility_values if v > 0.0]),
        'negative_utility_mean': mean([v for v in utility_values if v < 0.0]),
        'utility_abs_mean': mean([abs(v) for v in utility_values]),
    }
    payload = {
        'atom_summary': atom_summary,
        'baseline_metrics': baseline_metrics,
        'best_eval_policies': best_eval_policies,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'documents': len(doc_ids),
            'queries': len(query_ids),
        },
        'elapsed_seconds': time.perf_counter() - started,
        'interpretation': interpretation,
        'policy_metrics': policy_metrics,
    }
    write_json(args.output_dir / 'm150_atom_win_loss_rerank.json', payload)
    (args.output_dir / 'm150_atom_win_loss_rerank.md').write_text(
        build_report(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'best_eval_policies': best_eval_policies[:5],
        'output_dir': str(args.output_dir),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

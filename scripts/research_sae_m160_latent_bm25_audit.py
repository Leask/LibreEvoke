#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Iterable, Sequence

import torch

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    build_sparse_index,
    clip_sparse_vectors,
    evaluate_rankings,
    load_embeddings,
    load_queries,
    load_retriever,
    minmax_bm25_sae_fusion,
    read_jsonl,
    search_sparse_index,
    sparse_df_counter,
)


DEFAULT_CORPUS_ROOT = Path('/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus')
DEFAULT_OUTPUT_DIR = Path('/home/huoju/leask/runs/ii42-m160a-latent-bm25-audit-v1')
DEFAULT_BASELINE_EVAL = Path(
    '/home/huoju/leask/runs/ii42-m160a-next-fixed-eval-v1'
    '/b2-recall020-broad-step12000/rep01/m110_full_corpus_index_eval.json',
)
DEFAULT_BASELINE_RANKINGS = Path(
    '/home/huoju/leask/runs/ii42-m160a-next-fixed-eval-v1'
    '/b2-recall020-broad-step12000/rep01/m110_full_corpus_rankings.jsonl',
)
DEFAULT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2'
    '-recall020-broad-step12000-v1/bm25sae_stageb_best.pt',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Audit M160 sparse atoms with sparse dot, atom-IDF dot, '
            'latent-BM25, and head-atom pruning variants.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--baseline-eval-json', type=Path, default=DEFAULT_BASELINE_EVAL)
    parser.add_argument('--baseline-rankings', type=Path, default=DEFAULT_BASELINE_RANKINGS)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--sparse-search-batch-size', type=int, default=256)
    parser.add_argument(
        '--sparse-index-backend',
        choices=['auto', 'python', 'production'],
        default='auto',
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--score-scale', type=float, default=20.0)
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument(
        '--bm25-length-mode',
        choices=['l0', 'sum'],
        default='sum',
        help='Document length used by latent-BM25.',
    )
    parser.add_argument(
        '--bm25-activation-transforms',
        nargs='+',
        choices=['raw', 'sqrt', 'log1p'],
        default=['raw'],
    )
    parser.add_argument(
        '--head-prune-fracs',
        nargs='+',
        type=float,
        default=[0.001, 0.01],
        help='Fractions of live atom ids to remove by highest document DF.',
    )
    parser.add_argument('--score-fusion-latent-weight', type=float, default=1.0)
    parser.add_argument('--score-fusion-bm25-weight', type=float, default=0.45)
    parser.add_argument(
        '--fusion-mode',
        choices=['additive', 'residual', 'excess'],
        default='additive',
    )
    parser.add_argument('--write-rankings', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m160_latent_bm25_audit] {message}', flush=True)


def load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def load_bm25_rankings(
    path: Path | None,
    *,
    query_ids: Sequence[str],
) -> list[list[tuple[str, float]]] | None:
    if path is None or not path.exists():
        return None
    by_query: dict[str, list[tuple[str, float]]] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            by_query[str(row['query_id'])] = [
                (str(doc_id), float(score))
                for doc_id, score in row.get('bm25', [])
            ]
    missing = [query_id for query_id in query_ids if query_id not in by_query]
    if missing:
        raise ValueError(
            f'baseline rankings missing {len(missing)} query ids; '
            f'first={missing[0]}',
        )
    return [by_query[query_id] for query_id in query_ids]


def feature_count_from_checkpoint(checkpoint: Path) -> int | None:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    value = config.get('n_features')
    if value is not None:
        return int(value)
    model_state = payload.get('model') or {}
    weight = model_state.get('query_sae.encoder.weight')
    if weight is not None:
        return int(weight.shape[0])
    return None


def feature_count_from_vectors(vectors: Sequence[Any]) -> int:
    max_feature = -1
    for vector in vectors:
        if vector.indices.numel():
            max_feature = max(max_feature, int(vector.indices.max().item()))
    return max_feature + 1


def df_counter_with_allowed(
    vectors: Sequence[Any],
    allowed: set[int] | None = None,
) -> Counter[int]:
    counts: Counter[int] = Counter()
    for vector in vectors:
        indices = [int(index) for index in vector.indices.tolist()]
        if allowed is not None:
            indices = [index for index in indices if index in allowed]
        counts.update(indices)
    return counts


def idf_tensor(
    *,
    df: Counter[int],
    doc_count: int,
    feature_count: int,
) -> torch.Tensor:
    values = torch.zeros(feature_count, dtype=torch.float32)
    for atom, count in df.items():
        if 0 <= atom < feature_count:
            values[atom] = math.log(
                1.0 + (doc_count - count + 0.5) / (count + 0.5),
            )
    return values


def activation_values(values: torch.Tensor, transform: str) -> torch.Tensor:
    clamped = values.float().clamp_min(0.0)
    if transform == 'raw':
        return clamped
    if transform == 'sqrt':
        return clamped.sqrt()
    if transform == 'log1p':
        return torch.log1p(clamped)
    raise ValueError(f'unsupported activation transform: {transform}')


def filtered_indices_values(
    vector: Any,
    *,
    allowed: set[int] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = vector.indices.detach().cpu().to(torch.long)
    values = vector.values.detach().cpu().to(torch.float32)
    if allowed is None:
        return indices, values
    if indices.numel() == 0:
        return indices, values
    mask = torch.tensor(
        [int(index) in allowed for index in indices.tolist()],
        dtype=torch.bool,
    )
    return indices[mask], values[mask]


def transform_doc_vectors(
    vectors: Sequence[Any],
    *,
    idf: torch.Tensor | None,
    kind: str,
    allowed: set[int] | None = None,
    activation_transform: str = 'raw',
    bm25_doc_lengths: Sequence[float] | None = None,
    bm25_avgdl: float = 1.0,
    bm25_k1: float = 1.2,
    bm25_b: float = 0.75,
) -> list[Any]:
    from diffsae.index import SparseVector

    out: list[Any] = []
    for offset, vector in enumerate(vectors):
        indices, values = filtered_indices_values(vector, allowed=allowed)
        if indices.numel() == 0:
            out.append(SparseVector(indices=indices, values=values))
            continue
        if kind == 'sparse_dot':
            new_values = values
        elif kind == 'idf_dot':
            if idf is None:
                raise ValueError('idf tensor is required for idf_dot')
            new_values = values * idf[indices]
        elif kind == 'latent_bm25':
            if idf is None or bm25_doc_lengths is None:
                raise ValueError('idf and doc lengths are required for BM25')
            tf = activation_values(values, activation_transform)
            dl = float(bm25_doc_lengths[offset])
            norm = bm25_k1 * (1.0 - bm25_b + bm25_b * dl / max(bm25_avgdl, 1.0e-8))
            saturated = (tf * (bm25_k1 + 1.0)) / (tf + norm).clamp_min(1.0e-8)
            new_values = saturated * idf[indices]
        else:
            raise ValueError(f'unsupported variant kind: {kind}')
        out.append(
            SparseVector(
                indices=indices.contiguous(),
                values=new_values.to(torch.float32).contiguous(),
            ),
        )
    return out


def filter_query_vectors(
    vectors: Sequence[Any],
    *,
    allowed: set[int] | None,
) -> list[Any]:
    if allowed is None:
        return list(vectors)
    return clip_sparse_vectors(vectors, active_k=0, allowed=allowed)


def bm25_lengths(
    vectors: Sequence[Any],
    *,
    allowed: set[int] | None,
    activation_transform: str,
    mode: str,
) -> list[float]:
    lengths: list[float] = []
    for vector in vectors:
        _indices, values = filtered_indices_values(vector, allowed=allowed)
        if mode == 'l0':
            lengths.append(float(values.numel()))
        elif mode == 'sum':
            lengths.append(float(activation_values(values, activation_transform).sum().item()))
        else:
            raise ValueError(f'unsupported BM25 length mode: {mode}')
    return lengths


def high_df_allowed(
    *,
    df: Counter[int],
    feature_count: int,
    prune_frac: float,
) -> tuple[set[int], list[tuple[int, int]]]:
    live_atoms = sorted(df)
    prune_count = max(1, int(math.ceil(len(live_atoms) * prune_frac)))
    head_atoms = sorted(
        df.items(),
        key=lambda item: (-int(item[1]), int(item[0])),
    )[:prune_count]
    removed = {atom for atom, _count in head_atoms}
    allowed = set(range(feature_count)) - removed
    return allowed, [(int(atom), int(count)) for atom, count in head_atoms]


def gini(values: Sequence[int]) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(float(value) for value in values)
    total = sum(sorted_values)
    if total <= 0.0:
        return 0.0
    weighted = sum((index + 1) * value for index, value in enumerate(sorted_values))
    n = len(sorted_values)
    return (2.0 * weighted) / (n * total) - (n + 1.0) / n


def df_summary(df: Counter[int], *, doc_count: int) -> dict[str, Any]:
    counts = list(df.values())
    top1_count = max(1, int(math.ceil(len(counts) * 0.01))) if counts else 0
    top_counts = sorted(counts, reverse=True)[:top1_count]
    total_postings = sum(counts)
    return {
        'doc_count': doc_count,
        'live_atoms': len(df),
        'total_postings': total_postings,
        'df_gini': gini(counts),
        'top_1pct_postings_share': (
            sum(top_counts) / total_postings if total_postings else 0.0
        ),
        'max_df': max(counts) if counts else 0,
        'max_df_ratio': (max(counts) / doc_count) if counts else 0.0,
    }


def average_stats(stats: Sequence[dict[str, float]]) -> dict[str, float]:
    if not stats:
        return {}
    keys = sorted(stats[0])
    return {
        key: sum(float(row.get(key, 0.0)) for row in stats) / len(stats)
        for key in keys
    }


def run_variant(
    *,
    name: str,
    kind: str,
    doc_vectors: Sequence[Any],
    query_vectors: Sequence[Any],
    doc_ids: Sequence[str],
    relevant: Sequence[set[str]],
    args: argparse.Namespace,
    idf: torch.Tensor | None = None,
    doc_allowed: set[int] | None = None,
    query_allowed: set[int] | None = None,
    activation_transform: str = 'raw',
) -> dict[str, Any]:
    started = time.perf_counter()
    log(f'variant {name}: preparing vectors')
    bm25_doc_lengths = None
    bm25_avgdl = 1.0
    if kind == 'latent_bm25':
        bm25_doc_lengths = bm25_lengths(
            doc_vectors,
            allowed=doc_allowed,
            activation_transform=activation_transform,
            mode=args.bm25_length_mode,
        )
        bm25_avgdl = sum(bm25_doc_lengths) / max(1, len(bm25_doc_lengths))
    transformed_docs = transform_doc_vectors(
        doc_vectors,
        idf=idf,
        kind=kind,
        allowed=doc_allowed,
        activation_transform=activation_transform,
        bm25_doc_lengths=bm25_doc_lengths,
        bm25_avgdl=bm25_avgdl,
        bm25_k1=args.bm25_k1,
        bm25_b=args.bm25_b,
    )
    transformed_queries = filter_query_vectors(query_vectors, allowed=query_allowed)
    scoring = __import__('diffsae').SparseDotConfig(
        normalize=False,
        score_scale=args.score_scale,
    )
    log(f'variant {name}: building index')
    sparse_index, backend_name = build_sparse_index(
        backend=args.sparse_index_backend,
        vectors=transformed_docs,
        scoring=scoring,
        doc_ids=doc_ids,
    )
    log(f'variant {name}: searching backend={backend_name}')
    rankings, stats = search_sparse_index(
        sparse_index=sparse_index,
        backend_name=backend_name,
        query_vectors=transformed_queries,
        top_k=args.top_k,
        batch_size=args.sparse_search_batch_size,
    )
    metrics = evaluate_rankings(rankings, relevant)
    elapsed = time.perf_counter() - started
    del sparse_index
    del transformed_docs
    gc.collect()
    return {
        'name': name,
        'kind': kind,
        'activation_transform': activation_transform,
        'backend': backend_name,
        'elapsed_seconds': elapsed,
        'metrics': metrics,
        'rankings': rankings,
        'stats': average_stats(stats),
    }


def metric_row(metrics: dict[str, float]) -> dict[str, float]:
    return {
        'recall@100': float(metrics.get('recall@100', 0.0)),
        'mrr@20': float(metrics.get('mrr@20', 0.0)),
        'ndcg@10': float(metrics.get('ndcg@10', 0.0)),
        'map@100': float(metrics.get('map@100', 0.0)),
    }


def deltas(
    metrics: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(metrics.get(key, 0.0)) - float(baseline.get(key, 0.0))
        for key in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    baseline_metrics = payload.get('baseline_metrics') or {}
    rows: list[tuple[str, dict[str, float], str]] = []
    for name in [
        'bm25',
        'dense',
        'bm25_dense_score_fusion',
        'sae',
        'bm25_sae_score_fusion',
    ]:
        if name in baseline_metrics:
            rows.append((f'baseline:{name}', baseline_metrics[name], 'baseline'))
    for name, result in payload['variants'].items():
        rows.append((name, result['metrics'], 'audit'))
        fused_name = f'bm25_{name}_score_fusion'
        fused = payload.get('fusion_metrics', {}).get(fused_name)
        if fused:
            rows.append((fused_name, fused, 'audit_fusion'))

    lines = [
        '# M160 Latent BM25 Audit',
        '',
        f"- `checkpoint`: `{payload['config']['checkpoint']}`",
        f"- `corpus_root`: `{payload['config']['corpus_root']}`",
        f"- `doc_active_k`: `{payload['config']['doc_active_k']}`",
        f"- `query_active_k`: `{payload['config']['query_active_k']}`",
        f"- `max_df_ratio`: `{payload['config']['max_df_ratio']}`",
        '',
        '## Quality',
        '',
        '| Source | Kind | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Delta NDCG vs SAE | Delta MAP vs SAE |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    sae_baseline = baseline_metrics.get('sae', {})
    for name, metrics, kind in rows:
        row = metric_row(metrics)
        delta = deltas(row, sae_baseline) if sae_baseline else {}
        lines.append(
            f"| `{name}` | {kind} | "
            f"{row['recall@100']:.6f} | {row['mrr@20']:.6f} | "
            f"{row['ndcg@10']:.6f} | {row['map@100']:.6f} | "
            f"{delta.get('ndcg@10', 0.0):+.6f} | "
            f"{delta.get('map@100', 0.0):+.6f} |"
        )

    lines.extend(
        [
            '',
            '## Atom DF',
            '',
            '```json',
            json.dumps(payload['atom_df_summary'], indent=2, sort_keys=True),
            '```',
        ],
    )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    log(f'using device={device}')

    log(f'loading qrels from {args.corpus_root}')
    qrels = json.loads((args.corpus_root / 'quality_qrels.json').read_text())
    log('reading document rows')
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    log('reading query rows')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    log('loading document embeddings')
    doc_ids, _doc_texts, doc_embeddings = load_embeddings(doc_rows)
    log('loading query embeddings')
    query_ids, _query_texts, query_embeddings, relevant = load_queries(query_rows, qrels)
    embed_doc_set = set(doc_ids)
    valid = [index for index, rel in enumerate(relevant) if rel & embed_doc_set]
    query_ids = [query_ids[index] for index in valid]
    query_embeddings = query_embeddings[valid]
    relevant = [relevant[index] & embed_doc_set for index in valid]

    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    log(f'loading checkpoint {args.checkpoint}')
    retriever = load_retriever(args.checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=args.score_scale)
    feature_count = feature_count_from_checkpoint(args.checkpoint)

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
        log(f'clipping document sparse vectors k={args.doc_active_k}')
        doc_vectors = clip_sparse_vectors(doc_vectors, active_k=args.doc_active_k)
    if feature_count is None:
        feature_count = feature_count_from_vectors(doc_vectors)

    log('building atom DF')
    doc_df = sparse_df_counter(doc_vectors)
    idf = idf_tensor(
        df=doc_df,
        doc_count=len(doc_vectors),
        feature_count=feature_count,
    )
    allowed_query_atoms = None
    if args.max_df_ratio < 1.0:
        max_df = int(args.max_df_ratio * max(1, len(doc_vectors)))
        allowed_query_atoms = {
            atom for atom, count in doc_df.items()
            if count <= max_df
        }
        log(
            'query DF allow-list '
            f'max_df_ratio={args.max_df_ratio:g} atoms={len(allowed_query_atoms)}',
        )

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
        log(f'clipping query sparse vectors k={args.query_active_k}')
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=args.query_active_k,
            allowed=allowed_query_atoms,
        )
    elif allowed_query_atoms is not None:
        log('filtering query sparse vectors by DF allow-list')
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=0,
            allowed=allowed_query_atoms,
        )

    baseline_payload = load_json(args.baseline_eval_json) or {}
    baseline_metrics = baseline_payload.get('metrics') or {}
    bm25_rankings = load_bm25_rankings(
        args.baseline_rankings,
        query_ids=query_ids,
    )

    variant_specs: list[dict[str, Any]] = [
        {
            'name': 'sparse_dot',
            'kind': 'sparse_dot',
            'idf': None,
            'doc_allowed': None,
            'query_allowed': None,
            'activation_transform': 'raw',
        },
        {
            'name': 'atom_idf_dot',
            'kind': 'idf_dot',
            'idf': idf,
            'doc_allowed': None,
            'query_allowed': None,
            'activation_transform': 'raw',
        },
    ]
    for transform in args.bm25_activation_transforms:
        variant_specs.append(
            {
                'name': f'latent_bm25_{transform}',
                'kind': 'latent_bm25',
                'idf': idf,
                'doc_allowed': None,
                'query_allowed': None,
                'activation_transform': transform,
            },
        )
    head_prune_details: dict[str, Any] = {}
    for frac in args.head_prune_fracs:
        allowed, head_atoms = high_df_allowed(
            df=doc_df,
            feature_count=feature_count,
            prune_frac=frac,
        )
        label = f'{frac:g}'.replace('.', 'p')
        name = f'latent_bm25_raw_head_prune_{label}'
        head_prune_details[name] = {
            'prune_frac': frac,
            'removed_atom_count': len(head_atoms),
            'removed_atoms_top20': head_atoms[:20],
        }
        variant_specs.append(
            {
                'name': name,
                'kind': 'latent_bm25',
                'idf': idf,
                'doc_allowed': allowed,
                'query_allowed': allowed,
                'activation_transform': 'raw',
            },
        )

    variants: dict[str, Any] = {}
    fusion_metrics: dict[str, dict[str, float]] = {}
    rankings_for_output: dict[str, Any] = {}
    for spec in variant_specs:
        result = run_variant(
            name=spec['name'],
            kind=spec['kind'],
            doc_vectors=doc_vectors,
            query_vectors=query_vectors,
            doc_ids=doc_ids,
            relevant=relevant,
            args=args,
            idf=spec['idf'],
            doc_allowed=spec['doc_allowed'],
            query_allowed=spec['query_allowed'],
            activation_transform=spec['activation_transform'],
        )
        rankings = result.pop('rankings')
        variants[spec['name']] = result
        if bm25_rankings is not None:
            fused_rankings = [
                minmax_bm25_sae_fusion(
                    latent_ranking,
                    bm25_ranking,
                    weight_sae=args.score_fusion_latent_weight,
                    weight_bm25=args.score_fusion_bm25_weight,
                    mode=args.fusion_mode,
                    top_k=args.top_k,
                )
                for bm25_ranking, latent_ranking in zip(bm25_rankings, rankings)
            ]
            fusion_metrics[f'bm25_{spec["name"]}_score_fusion'] = evaluate_rankings(
                fused_rankings,
                relevant,
            )
            if args.write_rankings:
                rankings_for_output[f'bm25_{spec["name"]}_score_fusion'] = fused_rankings
        if args.write_rankings:
            rankings_for_output[spec['name']] = rankings

    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'documents_with_embeddings': len(doc_ids),
            'queries_with_embedding_and_relevance': len(query_ids),
            'top_k': args.top_k,
            'feature_count': feature_count,
        },
        'atom_df_summary': df_summary(doc_df, doc_count=len(doc_vectors)),
        'head_prune_details': head_prune_details,
        'baseline_metrics': baseline_metrics,
        'variants': variants,
        'fusion_metrics': fusion_metrics,
        'deltas_vs_sae': {
            name: deltas(result['metrics'], baseline_metrics.get('sae', {}))
            for name, result in variants.items()
            if baseline_metrics.get('sae')
        },
        'deltas_vs_bm25_sae_score_fusion': {
            name: deltas(
                result['metrics'],
                baseline_metrics.get('bm25_sae_score_fusion', {}),
            )
            for name, result in variants.items()
            if baseline_metrics.get('bm25_sae_score_fusion')
        },
    }
    write_json(args.output_dir / 'm160_latent_bm25_audit.json', payload)
    render_markdown(payload, args.output_dir / 'm160_latent_bm25_audit.md')
    if args.write_rankings:
        path = args.output_dir / 'm160_latent_bm25_rankings.jsonl'
        log(f'writing rankings {path}')
        with path.open('w', encoding='utf-8') as handle:
            for index, query_id in enumerate(query_ids):
                row = {'query_id': query_id, 'relevant': sorted(relevant[index])}
                for name, rankings in rankings_for_output.items():
                    row[name] = rankings[index]
                handle.write(json.dumps(row, sort_keys=True) + '\n')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

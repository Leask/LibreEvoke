#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    clip_sparse_vectors,
    load_embeddings,
    load_queries,
    load_retriever,
    read_jsonl,
    resolve_torch_device,
    sparse_df_counter,
)
from research_sae_m311_full_corpus_latent_bm25_eval import (
    build_latent_bm25_index,
    search_latent_bm25,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Audit RLT SAE checkpoint geometry and latent-BM25 usage on one '
            'or more full-corpus eval roots.'
        ),
    )
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument(
        '--corpus-root',
        type=Path,
        action='append',
        required=True,
        help='Dataset root containing documents.jsonl, queries.jsonl, qrels.',
    )
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, default=None)
    parser.add_argument('--baseline-checkpoint', type=Path, default=None)
    parser.add_argument('--checkpoint-id', default='')
    parser.add_argument('--lineage', default='Stage-A geometry audit')
    parser.add_argument('--experiment-stage', default='Q1-A')
    parser.add_argument('--stage-b-steps', type=int, default=0)
    parser.add_argument('--effective-supervised-rows', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--query-active-k', type=int, default=32)
    parser.add_argument('--doc-active-k', type=int, default=64)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--latent-bm25-k1', type=float, default=1.2)
    parser.add_argument('--latent-bm25-b', type=float, default=0.75)
    parser.add_argument('--latent-bm25-idf-gamma', type=float, default=1.0)
    parser.add_argument(
        '--latent-bm25-tf-transform',
        choices=['raw', 'sqrt', 'log1p', 'binary'],
        default='sqrt',
    )
    parser.add_argument(
        '--latent-bm25-query-transform',
        choices=['raw', 'sqrt', 'log1p', 'binary'],
        default='sqrt',
    )
    parser.add_argument(
        '--latent-bm25-length-mode',
        choices=['sum', 'l0'],
        default='sum',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m313_geometry_audit] {message}', flush=True)


def checkpoint_feature_count(checkpoint: Path) -> int:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    if config.get('n_features') is not None:
        return int(config['n_features'])
    d_model = config.get('d_model') or config.get('input_dim')
    model_state = payload.get('model') or {}
    for key in (
        'query_sae.encoder.weight',
        'query_sae.decoder.weight',
        'doc_sae.encoder.weight',
        'doc_sae.decoder.weight',
    ):
        weight = model_state.get(key)
        if weight is not None:
            if d_model is not None:
                shape = [int(dim) for dim in weight.shape]
                candidates = [dim for dim in shape if dim != int(d_model)]
                if candidates:
                    return max(candidates)
            return int(weight.shape[0])
    raise ValueError(f'could not infer n_features from {checkpoint}')


def stable_dataset_key(path: Path, used: set[str]) -> str:
    base = path.name or str(path)
    key = base
    suffix = 2
    while key in used:
        key = f'{base}_{suffix}'
        suffix += 1
    used.add(key)
    return key


def vector_atoms(vector: Any) -> set[int]:
    return {int(index) for index in vector.indices.tolist()}


def vector_abs_mass(vector: Any) -> float:
    if vector.values.numel() == 0:
        return 0.0
    return float(vector.values.abs().sum().item())


def sparse_to_dict(vector: Any) -> dict[int, float]:
    return {
        int(index): float(value)
        for index, value in zip(vector.indices.tolist(), vector.values.tolist())
    }


def live_atoms(vectors: Sequence[Any]) -> set[int]:
    atoms: set[int] = set()
    for vector in vectors:
        atoms.update(vector_atoms(vector))
    return atoms


def activation_mass_by_atom(vectors: Sequence[Any]) -> Counter[int]:
    masses: Counter[int] = Counter()
    for vector in vectors:
        for atom, value in zip(vector.indices.tolist(), vector.values.tolist()):
            masses[int(atom)] += abs(float(value))
    return masses


def normalized_entropy(masses: Counter[int], *, feature_count: int) -> float:
    total = float(sum(masses.values()))
    if total <= 0.0 or feature_count <= 1:
        return 0.0
    entropy = 0.0
    for value in masses.values():
        prob = float(value) / total
        if prob > 0.0:
            entropy -= prob * math.log(prob)
    return float(entropy / math.log(feature_count))


def gini(values: Sequence[int]) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(float(value) for value in values)
    total = sum(sorted_values)
    if total <= 0.0:
        return 0.0
    weighted = sum(
        (index + 1) * value
        for index, value in enumerate(sorted_values)
    )
    n = len(sorted_values)
    return float((2.0 * weighted) / (n * total) - (n + 1.0) / n)


def percentile(values: Sequence[int], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def top_fraction_share(values: Sequence[int], fraction: float) -> float:
    total = sum(values)
    if total <= 0:
        return 0.0
    keep = max(1, int(math.ceil(len(values) * fraction)))
    return float(sum(sorted(values, reverse=True)[:keep]) / total)


def df_values_all_atoms(doc_df: Counter[int], *, feature_count: int) -> list[int]:
    return [
        int(doc_df.get(index, 0))
        for index in range(feature_count)
    ]


def ranking_recall(
    rankings: Sequence[Sequence[tuple[str, float]]],
    relevant: Sequence[set[str]],
    *,
    k: int,
) -> float:
    if not rankings:
        return 0.0
    rows = []
    for ranking, rel in zip(rankings, relevant):
        top = {doc_id for doc_id, _score in ranking[:k]}
        rows.append(len(top & rel) / max(1, len(rel)))
    return float(sum(rows) / len(rows)) if rows else 0.0


def first_positive_at(
    rankings: Sequence[Sequence[tuple[str, float]]],
    relevant: Sequence[set[str]],
    *,
    k: int,
) -> float:
    if not rankings:
        return 0.0
    hits = [
        1.0 if any(doc_id in rel for doc_id, _score in ranking[:k]) else 0.0
        for ranking, rel in zip(rankings, relevant)
    ]
    return float(sum(hits) / len(hits)) if hits else 0.0


def shared_score(query_vector: Any, doc_vector: Any) -> float:
    query = sparse_to_dict(query_vector)
    doc = sparse_to_dict(doc_vector)
    if len(query) > len(doc):
        query, doc = doc, query
    return float(
        sum(float(value) * float(doc[atom]) for atom, value in query.items() if atom in doc)
    )


def shared_atom_margin(
    *,
    rankings: Sequence[Sequence[tuple[str, float]]],
    relevant: Sequence[set[str]],
    query_vectors: Sequence[Any],
    doc_vectors_by_id: dict[str, Any],
) -> tuple[float | None, int]:
    margins: list[float] = []
    for ranking, rel, query_vector in zip(rankings, relevant, query_vectors):
        positive_scores: list[float] = []
        negative_scores: list[float] = []
        for doc_id in rel:
            doc_vector = doc_vectors_by_id.get(doc_id)
            if doc_vector is None:
                continue
            positive_scores.append(shared_score(query_vector, doc_vector))
        for doc_id, _score in ranking:
            if doc_id in rel:
                continue
            doc_vector = doc_vectors_by_id.get(doc_id)
            if doc_vector is None:
                continue
            negative_scores.append(shared_score(query_vector, doc_vector))
        if not positive_scores or not negative_scores:
            continue
        margins.append(max(positive_scores) - max(negative_scores))
    if not margins:
        return None, 0
    return float(sum(margins) / len(margins)), len(margins)


def query_high_df_mass(
    *,
    query_vectors: Sequence[Any],
    doc_df: Counter[int],
    max_df_threshold: int,
) -> float:
    numerator = 0.0
    denominator = 0.0
    for vector in query_vectors:
        row_mass = vector_abs_mass(vector)
        denominator += row_mass
        for atom, value in zip(vector.indices.tolist(), vector.values.tolist()):
            if int(doc_df.get(int(atom), 0)) > max_df_threshold:
                numerator += abs(float(value))
    return float(numerator / denominator) if denominator > 0.0 else 0.0


def baseline_live_atoms(
    *,
    checkpoint: Path,
    doc_embeddings: torch.Tensor,
    query_embeddings: torch.Tensor,
    doc_active_k: int,
    query_active_k: int,
    doc_batch_size: int,
    query_batch_size: int,
    device: torch.device,
) -> set[int]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    retriever = load_retriever(checkpoint, device=device)
    scoring = SparseDotConfig(normalize=False, score_scale=1.0)
    doc_vectors = encode_sparse_vectors(
        retriever.doc_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=doc_batch_size,
        device=device,
    )
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=query_batch_size,
        device=device,
    )
    doc_vectors = clip_sparse_vectors(doc_vectors, active_k=doc_active_k)
    query_vectors = clip_sparse_vectors(query_vectors, active_k=query_active_k)
    return live_atoms(doc_vectors) | live_atoms(query_vectors)


def load_dataset(corpus_root: Path) -> dict[str, Any]:
    qrels = json.loads((corpus_root / 'quality_qrels.json').read_text())
    doc_rows = read_jsonl(corpus_root / 'documents.jsonl')
    query_rows = read_jsonl(corpus_root / 'queries.jsonl')
    doc_ids, doc_texts, doc_embeddings = load_embeddings(doc_rows)
    query_ids, query_texts, query_embeddings, relevant = load_queries(
        query_rows,
        qrels,
    )
    embed_doc_set = set(doc_ids)
    full_relevant_queries = [
        index for index, rel in enumerate(relevant)
        if rel & embed_doc_set
    ]
    query_ids = [query_ids[index] for index in full_relevant_queries]
    query_texts = [query_texts[index] for index in full_relevant_queries]
    query_embeddings = query_embeddings[full_relevant_queries]
    relevant = [
        relevant[index] & embed_doc_set
        for index in full_relevant_queries
    ]
    return {
        'doc_ids': doc_ids,
        'doc_texts': doc_texts,
        'doc_embeddings': doc_embeddings,
        'query_ids': query_ids,
        'query_texts': query_texts,
        'query_embeddings': query_embeddings,
        'relevant': relevant,
    }


def run_dataset(
    *,
    corpus_root: Path,
    checkpoint: Path,
    baseline_checkpoint: Path | None,
    feature_count: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    started = time.perf_counter()
    log(f'loading dataset {corpus_root}')
    dataset = load_dataset(corpus_root)
    doc_ids = dataset['doc_ids']
    doc_embeddings = dataset['doc_embeddings']
    query_embeddings = dataset['query_embeddings']
    relevant = dataset['relevant']

    log(f'loading checkpoint {checkpoint}')
    retriever = load_retriever(checkpoint, device=device)
    scoring = SparseDotConfig(normalize=False, score_scale=1.0)

    log('encoding document vectors')
    doc_vectors = encode_sparse_vectors(
        retriever.doc_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.doc_batch_size,
        device=device,
    )
    doc_vectors = clip_sparse_vectors(doc_vectors, active_k=args.doc_active_k)
    doc_live = live_atoms(doc_vectors)
    doc_df = sparse_df_counter(doc_vectors)
    df_counts = list(doc_df.values())
    df_counts_all = df_values_all_atoms(doc_df, feature_count=feature_count)
    postings = sum(df_counts)
    max_df_threshold = int(args.max_df_ratio * max(1, len(doc_vectors)))
    allowed_query_atoms = {
        atom for atom, count in doc_df.items()
        if count <= max_df_threshold
    }

    log('building latent-BM25 index')
    latent_index = build_latent_bm25_index(
        doc_vectors,
        doc_ids=doc_ids,
        tf_transform=args.latent_bm25_tf_transform,
        length_mode=args.latent_bm25_length_mode,
        k1=args.latent_bm25_k1,
        b=args.latent_bm25_b,
        idf_gamma=args.latent_bm25_idf_gamma,
    )

    log('encoding query vectors')
    query_vectors_raw = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.query_batch_size,
        device=device,
    )
    query_vectors_q32 = clip_sparse_vectors(
        query_vectors_raw,
        active_k=args.query_active_k,
    )
    query_vectors_search = clip_sparse_vectors(
        query_vectors_raw,
        active_k=args.query_active_k,
        allowed=allowed_query_atoms,
    )
    query_live = live_atoms(query_vectors_q32)
    combined_live = doc_live | query_live

    log('searching latent-BM25 index')
    latent_rankings, latent_stats = search_latent_bm25(
        latent_index,
        query_vectors_search,
        top_k=args.top_k,
        query_transform=args.latent_bm25_query_transform,
    )

    baseline_atoms: set[int] | None = None
    if baseline_checkpoint is not None:
        log(f'encoding baseline live atoms {baseline_checkpoint}')
        baseline_atoms = baseline_live_atoms(
            checkpoint=baseline_checkpoint,
            doc_embeddings=doc_embeddings,
            query_embeddings=query_embeddings,
            doc_active_k=args.doc_active_k,
            query_active_k=args.query_active_k,
            doc_batch_size=args.doc_batch_size,
            query_batch_size=args.query_batch_size,
            device=device,
        )

    margin, margin_eligible = shared_atom_margin(
        rankings=latent_rankings,
        relevant=relevant,
        query_vectors=query_vectors_search,
        doc_vectors_by_id=dict(zip(doc_ids, doc_vectors)),
    )
    stats_postings = [
        float(row.get('postings_touched', 0.0))
        for row in latent_stats
    ]
    activation_entropy = normalized_entropy(
        activation_mass_by_atom(doc_vectors) + activation_mass_by_atom(query_vectors_q32),
        feature_count=feature_count,
    )
    revived_atom_ratio = None
    revived_atom_count = None
    revived_atom_share_of_current_live = None
    if baseline_atoms is not None:
        revived_atom_count = len(combined_live - baseline_atoms)
        baseline_dead_count = max(0, feature_count - len(baseline_atoms))
        revived_atom_ratio = revived_atom_count / max(1, baseline_dead_count)
        revived_atom_share_of_current_live = revived_atom_count / max(1, len(combined_live))

    metrics = {
        'dataset': corpus_root.name,
        'corpus_root': str(corpus_root),
        'documents': len(doc_ids),
        'queries': len(dataset['query_ids']),
        'eligible_queries': len(relevant),
        'feature_count': feature_count,
        'query_active_k': args.query_active_k,
        'doc_active_k': args.doc_active_k,
        'top_k': args.top_k,
        'max_df_ratio': args.max_df_ratio,
        'max_df_threshold': max_df_threshold,
        'postings': postings,
        'dead_atom_ratio_q32': 1.0 - (len(query_live) / max(1, feature_count)),
        'dead_atom_ratio_d64': 1.0 - (len(doc_live) / max(1, feature_count)),
        'live_atom_count': len(combined_live),
        'query_live_atom_count_q32': len(query_live),
        'doc_live_atom_count_d64': len(doc_live),
        'revived_atom_ratio': revived_atom_ratio,
        'revived_atom_count': revived_atom_count,
        'revived_atom_share_of_current_live': revived_atom_share_of_current_live,
        'activation_entropy': activation_entropy,
        'top1pct_postings_share': top_fraction_share(df_counts_all, 0.01),
        'top1pct_live_postings_share': top_fraction_share(df_counts, 0.01),
        'doc_df_gini': gini(df_counts_all),
        'doc_df_gini_live': gini(df_counts),
        'query_high_df_mass': query_high_df_mass(
            query_vectors=query_vectors_q32,
            doc_df=doc_df,
            max_df_threshold=max_df_threshold,
        ),
        'mean_df': float(sum(df_counts_all) / len(df_counts_all)) if df_counts_all else 0.0,
        'p50_df': percentile(df_counts_all, 0.50),
        'p90_df': percentile(df_counts_all, 0.90),
        'mean_live_df': float(sum(df_counts) / len(df_counts)) if df_counts else 0.0,
        'p50_live_df': percentile(df_counts, 0.50),
        'p90_live_df': percentile(df_counts, 0.90),
        'max_df': max(df_counts) if df_counts else 0,
        'atoms_crossing_max_df_threshold': sum(
            1 for value in df_counts if value > max_df_threshold
        ),
        'positive_negative_shared_atom_margin': margin,
        'positive_negative_shared_atom_margin_eligible_queries': margin_eligible,
        'latent_only_recall_100': ranking_recall(
            latent_rankings,
            relevant,
            k=100,
        ),
        'latent_only_recall_1000': ranking_recall(
            latent_rankings,
            relevant,
            k=1000,
        ),
        'first_positive_top20': first_positive_at(
            latent_rankings,
            relevant,
            k=20,
        ),
        'first_positive_top100': first_positive_at(
            latent_rankings,
            relevant,
            k=100,
        ),
        'postings_touched': (
            float(sum(stats_postings) / len(stats_postings))
            if stats_postings else 0.0
        ),
        'postings_touched_total': float(sum(stats_postings)),
        'accumulator_entries': (
            float(
                sum(float(row.get('accumulator_entries', 0.0)) for row in latent_stats)
                / len(latent_stats),
            )
            if latent_stats else 0.0
        ),
        'elapsed_seconds': time.perf_counter() - started,
    }
    return metrics


def macro_average(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {'dataset_count': len(rows)}
    keys = sorted({key for row in rows for key in row})
    for key in keys:
        values = [
            row[key] for row in rows
            if isinstance(row.get(key), (int, float)) and not isinstance(row.get(key), bool)
        ]
        if values:
            output[key] = float(sum(float(value) for value in values) / len(values))
        elif any(key in row and row[key] is None for row in rows):
            output[key] = None
    return output


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    return value


def render_markdown(payload: dict[str, Any]) -> str:
    fields = [
        'dead_atom_ratio_q32',
        'dead_atom_ratio_d64',
        'live_atom_count',
        'revived_atom_ratio',
        'activation_entropy',
        'top1pct_postings_share',
        'doc_df_gini',
        'query_high_df_mass',
        'latent_only_recall_100',
        'latent_only_recall_1000',
        'first_positive_top20',
        'first_positive_top100',
        'postings_touched',
    ]

    def fmt(value: Any) -> str:
        if value is None:
            return 'null'
        if isinstance(value, float):
            return f'{value:.6g}'
        return str(value)

    lines = [
        '# M313 RLT Geometry Audit',
        '',
        '## Macro',
        '',
        '| metric | value |',
        '| --- | ---: |',
    ]
    for field in fields:
        lines.append(f'| {field} | {fmt(payload["macro"].get(field))} |')
    lines.extend(['', '## Per Dataset', ''])
    header = ['dataset', *fields]
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('| ' + ' | '.join(['---', *(['---:'] * len(fields))]) + ' |')
    for key, row in payload['per_dataset'].items():
        values = [key, *[fmt(row.get(field)) for field in fields]]
        lines.append('| ' + ' | '.join(values) + ' |')
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    device = resolve_torch_device(args.device)
    feature_count = checkpoint_feature_count(args.checkpoint)

    used_keys: set[str] = set()
    per_dataset: dict[str, Any] = {}
    for corpus_root in args.corpus_root:
        key = stable_dataset_key(corpus_root, used_keys)
        per_dataset[key] = run_dataset(
            corpus_root=corpus_root,
            checkpoint=args.checkpoint,
            baseline_checkpoint=args.baseline_checkpoint,
            feature_count=feature_count,
            args=args,
            device=device,
        )

    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'config': jsonable(vars(args)),
        'field_definitions': {
            'dead_atom_ratio_q32': '1 - unique query atoms after Q32 / n_features.',
            'dead_atom_ratio_d64': '1 - unique document atoms after D64 / n_features.',
            'live_atom_count': 'Unique atoms active in Q32 queries or D64 documents.',
            'revived_atom_ratio': 'Current live atoms absent from baseline live atoms / baseline dead atoms.',
            'revived_atom_share_of_current_live': 'Current live atoms absent from baseline live atoms / current live atoms.',
            'activation_entropy': 'Entropy of absolute activation mass over live atoms, normalized by log(n_features).',
            'top1pct_postings_share': 'Share of doc postings owned by the top 1% atoms over the full n_features space.',
            'top1pct_live_postings_share': 'Share of doc postings owned by the top 1% live document atoms.',
            'doc_df_gini': 'Gini coefficient of D64 document atom document frequencies over all n_features atoms.',
            'doc_df_gini_live': 'Gini coefficient of D64 document atom document frequencies over live atoms only.',
            'query_high_df_mass': 'Share of Q32 query activation mass on atoms whose D64 DF exceeds max_df_threshold.',
            'positive_negative_shared_atom_margin': 'Mean over eligible queries of best positive shared activation score minus top negative shared activation score in latent-only ranking.',
            'postings_touched': 'Mean latent-BM25 postings touched per query.',
        },
        'manifest': {
            'candidate_k': None,
            'checkpoint_id': str(args.checkpoint_id),
            'effective_stage_b_steps': int(args.stage_b_steps),
            'effective_supervised_rows': int(args.effective_supervised_rows),
            'init_checkpoint': str(args.baseline_checkpoint)
            if args.baseline_checkpoint is not None
            else None,
            'lineage': str(args.lineage),
            'scorer_profile': 'latent_only_geometry_audit',
            'stage': str(args.experiment_stage),
            'stage_b_steps': int(args.stage_b_steps),
        },
        'per_dataset': per_dataset,
        'macro': macro_average(list(per_dataset.values())),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_json, payload)
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(render_markdown(payload), encoding='utf-8')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
